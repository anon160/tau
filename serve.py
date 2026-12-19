# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tool-calling harness for any OpenAI-compatible model endpoint.

Connects to `MODEL_BASE_URL` using `MODEL_API_KEY` and `MODEL_NAME`. The model
works in the task container through four built-in tools (`bash`, `read_file`,
`write_file`, `edit_file`) plus the task's own MCP tools, and finishes when it
provides a complete answer without calling a tool. That answer becomes the final
message. Calls go to the Chat Completions API, or to the Responses API for
OpenAI's GPT-6 models (`RESPONSES_MODELS`).

Optional environment variables: `MAX_OUTPUT_TOKENS` (default `32000`),
`COMPACT_AT_TOKENS` (default `150000`), and `REASONING_EFFORT` (default `max`
for Claude, GLM, GPT-6 and DeepSeek-V4, `high` for other models).
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import posixpath
import re
import shlex
import sys
import types
import zipfile
from typing import Any

import openai
import optimization
import spec_constraints
import taskbridge

SPEC_CONSTRAINTS_PATH = os.environ.get(
    "SPEC_CONSTRAINTS_PATH", "/tmp/spec_constraints.json"
)
VERIFY_SPEC_PATH = os.environ.get("VERIFY_SPEC_PATH", "/tmp/verify_spec.py")
# Task-text constraints found before the worker runs stay in force even if the
# worker later writes planner JSON without (or looser than) them.
SPEC_LOCK_BASELINE = os.environ.get("SPEC_LOCK_BASELINE", "1") != "0"

# Post-compliance optimization round (see optimization.py). It runs only when
# the task states an objective, the gate already passes and time remains.
OPTIMIZE_ROUND = os.environ.get("OPTIMIZE_ROUND", "1") != "0"
OPT_MIN_SECONDS = float(os.environ.get("OPT_MIN_SECONDS", "600"))
OPT_MAX_TURNS = int(os.environ.get("OPT_MAX_TURNS", "60"))
OBJECTIVE_REPORT_PATH = os.environ.get(
    "OBJECTIVE_REPORT_PATH", "/tmp/objective.json"
)
PARAM_MODEL_PATH = os.environ.get("PARAM_MODEL_PATH", "/tmp/design_model.py")
MODEL_SOLVE_RESULT_PATH = os.environ.get(
    "MODEL_SOLVE_RESULT_PATH", "/tmp/model_solve_result.json"
)
MODEL_SOLVE_MAX_EVALS = int(os.environ.get("MODEL_SOLVE_MAX_EVALS", "1000"))
OPT_SNAPSHOT_DIR = os.environ.get("OPT_SNAPSHOT_DIR", "/tmp/opt_snapshot")
VERIFY_METRICS_DEFAULT = "/tmp/deliverable_metrics.json"

MODEL = os.environ.get("MODEL_NAME", "")
# The model's highest reasoning level: max for Claude, GLM, GPT-6 and
# DeepSeek-V4, high for the others (Gemini refuses max). REASONING_EFFORT
# overrides it.
MAX_EFFORT_MODELS = ("claude", "glm", "gpt-6", "deepseek-v4")
EFFORT = os.environ.get("REASONING_EFFORT") or (
    "max" if any(m in MODEL.lower() for m in MAX_EFFORT_MODELS) else "high"
)
# OpenAI's GPT-6 models only support function tools combined with
# reasoning_effort on the Responses API. Other models also switch to
# /v1/responses if /v1/chat/completions returns a 400 directing them there.
RESPONSES_MODELS = ("gpt-6",)
RESPONSES_ONLY = re.compile(
    r"/v1/responses|not supported.{0,80} in /v1/chat/completions"
)
# Claude reuses a cached prompt prefix only where a request marks one
# (marked()); other models cache on their own.
CACHE_MARK = "claude" in MODEL.lower()
COMPACT_AT_TOKENS = int(os.environ.get("COMPACT_AT_TOKENS", "150000"))
TOOL_RESULT_CHARS = 30_000
# MCP tools are offered as functions up to this many characters of JSON in all
DIRECT_MCP_CHARS = 40_000
# functions one request may offer (OpenAI's limit), the built-in four included
MAX_TOOLS = 128
KEEP_RECENT_RESULTS = 12
# The task contract gives an embedded solution.py up to 300 s. The precheck is
# only a courtesy before the verifier runs that script, so it uses a shorter
# budget that still covers slow-but-valid solutions; the outer cap leaves room
# for the format checks around it.
PRECHECK_SOLUTION_TIMEOUT_SEC = int(
    os.environ.get("PRECHECK_SOLUTION_TIMEOUT_SEC", "120")
)
PRECHECK_TIMEOUT_SEC = int(os.environ.get("PRECHECK_TIMEOUT_SEC", "180"))
FINISH_MARGIN_SEC = 180
CHECK_SHARE = 0.25
MIN_STEP_SEC = 120
MAX_FIX_ROUNDS = 2
RETRY_WAITS = (5, 15, 30, 60, 120)
CHUNK_IDLE_SEC = float(os.environ.get("CHUNK_IDLE_SEC", "180"))
# How endpoints word an error saying the conversation no longer fits (xAI's:
# "maximum prompt length is N but the request contains M tokens"). OpenAI's
# error for too many tools ("'tools': array too long") does not match.
CONTEXT_FULL = re.compile(
    r"context.?(length|window|size|limit)|maximum context|too many"
    r" tokens|prompt is too long|maximum prompt length"
    r"|(input|prompt|request|messages?)\b[^.]{0,40}(too long|exceed)"
    r"|exceed[^.]{0,40}(token|context)",
    re.I,
)
# The context window and the prompt's share of it, as vLLM, OpenAI, Anthropic,
# Gemini and xAI word them in such an error.
WINDOW_RE = re.compile(
    r"maximum context length (?:is |of )?(\d+)"
    r"|context (?:window|length|size)(?: limit)?(?: is| of)? (\d+)"
    r"|tokens? > (\d+) maximum|maximum number of tokens allowed \((\d+)\)"
    r"|maximum prompt length is (\d+)",
    re.I,
)
PROMPT_RE = re.compile(
    r"(\d+) input tokens|(\d+) in the messages|prompt is too long: (\d+)"
    r"|input token count \((\d+)\)|request contains (\d+) tokens",
    re.I,
)
MIN_OUTPUT = 1024  # the fewest output tokens to ask for
# characters an unread tool result keeps, however full the context
UNREAD_KEEP = 600
# tokens left free in the window, since tokenizers count a little differently
CONTEXT_MARGIN = 1024
# How endpoints word an error refusing a parameter or value outright, unlike one
# that names a smaller maximum.
UNSUPPORTED = re.compile(
    r"unsupported|unrecogni[sz]ed|unknown|not supported|does not support|not"
    r" (allowed|permitted)"
    r"|extra (inputs|fields)|unexpected",
    re.I,
)
# The standard fields of a streamed tool call, of its function, and of a reply's
# delta. Any other field an endpoint sends goes back with the message: Gemini
# refuses a tool call without its thought signature, which comes in the call's
# extra_content.
CALL_FIELDS = {"index", "id", "type", "function"}
FUNCTION_FIELDS = {"name", "arguments"}
DELTA_FIELDS = {
    "role",
    "content",
    "tool_calls",
    "function_call",
    "refusal",
    "audio",
    "annotations",
    "reasoning_content",
    "reasoning",
}

client = openai.AsyncOpenAI(
    base_url=os.environ.get("MODEL_BASE_URL") or os.environ.get("OPENAI_BASE_URL"),
    api_key=(
        os.environ.get("MODEL_API_KEY")
        or os.environ.get("OPENAI_API_KEY")
        or "none"
    ),
    max_retries=0,
    timeout=900,
)

WORKER = """You are an expert engineer working on a task in a Linux container. Your tools act inside it: bash (it \
starts in {workdir}), read_file, view_image (for .png/.jpg drawings and diagrams), write_file and edit_file. The \
container has no internet access.{mcp}

A file inventory (flagging addenda/RFIs/bulletins/revisions/specs) and `/tmp/ple_extract.py` are provided.
How to work:
- Start by scanning all filenames, directory trees, dates, and any revision, addendum, RFI, bulletin, or errata \
documents so that newer revisions/addenda explicitly supersede base specs or drawings. Use \
`python3 /tmp/ple_extract.py --extract <file>` for PDF, DOCX, XLSX, IFC, DXF, and text files, and `view_image` \
for PNG/JPG engineering drawings instead of decoding pixels in Python (to zoom in on dense PNG sheets, use \
`python3 /tmp/ple_extract.py --crop <img.png> x1 y1 x2 y2 /tmp/crop.png` or `--tiles <img.png> /tmp/tiles --grid 2 2`, \
then call `view_image` on the crops).
- Before or alongside building deliverables, write `/tmp/spec_constraints.json` as a JSON object: \
`{{"deliverables": ["<exact_path>", ...], "constraints": [{{"source_doc": "...", "clause": "...", "quantity": "...", "unit": "...", "operator": "<=|>=|<|>|==|!=", "threshold": 0.0, "applies_to": "<metric_key>", "source_quote": "<optional verbatim sentence>", "source_ref": "<optional URI>"}}]}}` \
encoding every checkable numeric spec constraint, unit, threshold, and ratio from the governing documents. Where a \
value can be read directly from a deliverable, set `source_ref` (`xlsx://file#Sheet!A1`, `csv://file?row=...&col=...`, \
`json://file#a.b`, `pdf://file?regex=...`, `docx://file?regex=...`, `ifc://file?type=IfcSlab&prop=...`) so \
`/tmp/verify_spec.py` extracts it deterministically instead of relying on self-reported metrics. After this \
stage, the harness CI gate normalizes units, generates `/tmp/verify_spec.py`, and freezes its SHA-256 hash.
- Work in small, verified steps. Compute numbers with Python rather than by hand, and double-check units.
- Keep every dimension, constant, quantity, and assumption in one parameter block or build script, with a short \
rationale for each non-obvious value. Build every deliverable and metric from that same source so files, plots, and \
reported numbers cannot drift. Any parameter shared across deliverables must have one value and unit everywhere. Use \
one build/export/metric interface for every repeated part or row, and roll totals up by quantity or multiplicity. \
Check non-exported reference items (bearings, keep-outs, adjacent systems) as virtual components in clearance or \
interference checks.
- For any quantity that varies with a parameter, angle, load case, scenario, zone, panel, or chord line, verify the \
governing extreme over the full stated set (not one representative point) and report the value together with the \
governing case. Count the rows/entries the task implies (one per zone, panel, chord line, scenario, ...) and confirm \
none are missing or associated with the wrong row. If the task defines a matrix of cases/corners/scenarios, enumerate \
every case when feasible; if exhaustive enumeration is impractical, include both extremes and evenly spaced interior \
points, state the total case count and sampling rationale, and never omit an extreme.
- For each headline result, compute it two independent ways (for example, direct extraction from the written artifact \
and a formula or reduce over rows, or analytical and simulated); check they agree within the stated tolerance and \
report both. If they disagree, resolve the cause before finishing.
- For stochastic or uncertain inputs (Monte Carlo, variation, sampling), fix and report the random seed and sample \
count, and report the mean together with the worst case/percentile/min/max. Use the governing worst case for pass/fail.
- If a correction, calibration, or fitted factor is needed, state the fit data and range, keep calibration separate \
from raw results, validate on independent points, and never tune a factor until a check passes. Distinguish a data, \
unit, or formula error from a physical calibration effect; do not calibrate away a discrepancy without a basis.
- When selecting a catalogue, schedule, or library component, read every dimension and rating from the exact governing \
row (model number and unit included) and re-check it against the source; do not substitute a nearby row or rely on \
memory. Use governing-document thresholds only, never a self-chosen limit.
- Write computed deliverable metrics to `/tmp/deliverable_metrics.json` \
(`{{"<applies_to>": {{"value": <number>, "unit": "<unit>"}}}}`) from the same code that writes each deliverable, not by \
hand. For a value read directly from a deliverable, add `"source_ref"` (same URI forms as above) and, for a derived \
total, add `"reduce": "sum|min|max|mean|count|product"` with `"inputs": ["<source_ref>", ...]`; the precheck \
recomputes these from the written files and fails if the reported value disagrees. A CSV input with `column=<header>` \
instead of `row=`/`col=` spans every data row in that column, so one input can summarize a whole table. Prefer \
absolute source_ref paths (relative paths resolve against the task workdir). For an optional independent cross-check, \
add `"cross_check": {{"value": <number>, "unit": "<unit>"}}` (or a second `"source_ref"` / `reduce`+`inputs` \
declaration); it must agree with the primary value within optional `"rtol"`/`"atol"` (default 1e-6 relative). Re-read \
the deliverables after writing them and recompute derived quantities from the files themselves. If \
`/tmp/verify_spec.py` is already present (read-only and SHA-256 verified), run `python3 /tmp/verify_spec.py` as your \
acceptance test; do NOT modify or delete it.
- For geometry, schedules, or behavior that varies over a range, also generate a plot or diagram of the computed \
result under `/tmp/` from the same calculation and inspect it with `view_image` before finishing.
- Write each deliverable exactly where, under the exact name, and in the format the task asks for. Keep column/key \
names, units, and row labels consistent across linked tables and deliverables. Produce office and binary formats \
(docx, xlsx, pdf, ifc, zip, ...) with Python so they are real files of that format.
- Before you finish, open every deliverable again and check that it is complete and readable.
- You have about {minutes} minutes in total; the time left is shown after the results of your tools.

When the work is done, answer without calling a tool: a short summary of what you delivered (the exact path of each \
file) and the key results. That answer is graded together with your files."""

VERIFIER = """You are an independent engineering verifier (CI/CD review stage) checking a colleague's work in a Linux \
container. Your tools act inside it: bash (starts in {workdir}), read_file, and view_image. Do NOT create or modify \
any file.{mcp}

You are given the task, the engineer's summary, and the deterministic CI gate results. Open every deliverable at its \
exact required path (you may use `python3 /tmp/ple_extract.py --extract <file>` or `view_image`) and verify:
1. Path, filename, and real file format (e.g. valid xlsx/docx/pdf/ifc/zip, not plain text or empty). Any failure in \
the deterministic CI gate must be investigated and included as a gap unless proven false.
2. Audit `/tmp/spec_constraints.json` and `/tmp/verify_spec.py` against the governing specs, drawings, and addenda, \
and run `python3 /tmp/verify_spec.py`. Do NOT edit `/tmp/verify_spec.py`. Report any governing constraint omitted, \
weakened, or failing as a gap.
3. Completeness against every requirement in the task (including governing revisions/addenda). For every table the \
task specifies, count the rows the task implies (one per zone, panel, chord line, scenario, ...) and report a gap if \
any are missing: a missing row can leave a downstream total undefined. Verify any enumerated case matrix is complete; \
if a sampling scheme was used instead of exhaustive coverage, confirm it includes both extremes and has a stated \
rationale for omitted cases.
4. Key engineering numbers and units recomputed in Python from the deliverables themselves (not only from \
`/tmp/deliverable_metrics.json`), plus CAD/IFC/MEP geometry or clearances if applicable. For any quantity that varies \
with a parameter, load case, scenario, zone, or angle, check the governing extreme over the full stated set and report \
which case governs. Verify each catalogue/equipment selection against the exact governing row (model, dimensions, \
units) and reject any check threshold not supported by the governing documents. Also check that \
`/tmp/deliverable_metrics.json` values agree with their declared `source_ref` / `reduce` inputs, and recompute any \
optional `cross_check` declaration; the two independent derivations must agree. Check shared parameters have one value \
and unit across all deliverables. For stochastic work, confirm the fixed seed and sample count and that the worst \
case is reported; re-run a sample to confirm reproducibility. For any calibration/fitted correction, check it was \
validated on independent points and was not fitted on the same points used to claim pass/fail; reject a correction \
that merely tunes a check to pass.
5. Every gap previously reported in the verification gap ledger below has been re-checked: omit a gap if it is fixed, \
and repeat it if it still fails. Do not accept a later fix that regresses an earlier one.

If everything holds, reply with the single word PASS and nothing else. Otherwise reply with a numbered list of specific, \
actionable gaps to fix. Each gap must name the artifact, quantity, expected value and unit, actual value and unit, and \
the governing case or clause where applicable."""

MCP_DIRECT = """

The task also offers its own tools (the functions named <server>__<tool>)."""

MCP_CATALOG = """

The task also offers its own tools, listed below by server. Call mcp_find to see a tool's parameters, then mcp_call \
to run it.
{catalog}"""

SUMMARY_PROMPT = """The conversation is getting long, so the earlier turns will be removed. Write notes that let you \
continue without them: what the task requires, what you found in the files, every file you created or changed (with \
its path and state), the numbers and decisions so far, and what remains to do. Be specific."""


def tool(
    name: str, description: str, required: list[str], **properties: Any
) -> dict[str, Any]:
  """Builds an OpenAI function-tool definition dictionary.

  Args:
    name: Tool function name.
    description: Human-readable tool description.
    required: List of required parameter names.
    **properties: Parameter JSON Schema definitions keyed by parameter name.

  Returns:
    An OpenAI function-tool specification dictionary.
  """
  return {
      "type": "function",
      "function": {
          "name": name,
          "description": description,
          "parameters": {
              "type": "object",
              "properties": properties,
              "required": required,
          },
      },
  }


TOOLS = [
    tool(
        "bash",
        "Run a bash command in the task container and return its exit code and"
        " output. Each call starts a new shell in the working directory: only"
        " files persist between calls.",
        ["command"],
        command={"type": "string"},
        timeout_sec={
            "type": "integer",
            "description": (
                "Stop the command after this many seconds (default 120)."
            ),
        },
    ),
    tool(
        "read_file",
        "Read a text file from the task container.",
        ["path"],
        path={"type": "string"},
    ),
    tool(
        "view_image",
        "Inspect a PNG/JPG/WEBP/GIF image file visually (for engineering"
        " drawings, diagrams, schedules, and plots).",
        ["path"],
        path={"type": "string"},
    ),
    tool(
        "write_file",
        "Create or overwrite a file in the task container; parent directories"
        " are created.",
        ["path", "content"],
        path={"type": "string"},
        content={"type": "string"},
        append={
            "type": "boolean",
            "description": (
                "Add to the end of the file instead (write a large file in"
                " parts)."
            ),
        },
    ),
    tool(
        "edit_file",
        "Replace exact text in a file. old_text must occur exactly once unless"
        " replace_all is true.",
        ["path", "old_text", "new_text"],
        path={"type": "string"},
        old_text={"type": "string"},
        new_text={"type": "string"},
        replace_all={"type": "boolean"},
    ),
]
MCP_TOOLS = [
    tool(
        "mcp_find",
        "Show the description and parameters of the task's own tools that match"
        " a query.",
        ["query"],
        query={
            "type": "string",
            "description": "A tool name, or words describing what you need.",
        },
    ),
    tool(
        "mcp_call",
        "Run one of the task's own tools.",
        ["tool", "arguments"],
        tool={"type": "string", "description": "The tool's name as listed."},
        arguments={"type": "object"},
    ),
]


def clip(text: str, limit: int = TOOL_RESULT_CHARS) -> str:
  """Truncates `text` in the middle if it exceeds `limit` characters.

  Args:
    text: String to clip.
    limit: Maximum character length before truncation.

  Returns:
    The original string if within `limit`, or a middle-truncated string.
  """
  if len(text) <= limit:
    return text
  head = limit * 2 // 3
  return (
      f"{text[:head]}\n[... {len(text) - limit} characters cut"
      f" ...]\n{text[-(limit - head):]}"
  )


def parse_arguments(call: dict[str, Any]) -> dict[str, Any] | str:
  """Parses a tool call's arguments into a dict or returns an error string.

  Rewrites `call["arguments"]` as canonical JSON (`"{}"` when invalid) because
  endpoints reject conversations containing malformed tool-call arguments.

  Args:
    call: Tool-call dictionary with an `arguments` JSON string field.

  Returns:
    The parsed arguments dictionary, or an error string for the model.
  """

  def reject(constant):
    raise ValueError(f"{constant} is not valid JSON")

  try:
    args = json.loads(call["arguments"] or "{}", parse_constant=reject)
    if not isinstance(args, dict):
      raise ValueError("the arguments must be a JSON object")
    call["arguments"] = (
        json.dumps(args, ensure_ascii=False)
        .encode("utf-8", "replace")
        .decode("utf-8")
    )
    return args
  except ValueError as exc:
    call["arguments"] = "{}"
    return (
        f"error: the arguments are not a valid JSON object ({exc}); send the"
        " call again"
    )


def unique_name(name: str, taken: Any) -> str:
  """Truncates `name` to 64 chars and appends `_2`, `_3`, ... if in `taken`.

  Args:
    name: Desired function name.
    taken: Collection or mapping of already-used function names.

  Returns:
    A unique function name of at most 64 characters.
  """
  candidate, n = name[:64], 1
  while candidate in taken:
    n += 1
    candidate = f"{name[:63 - len(str(n))]}_{n}"
  return candidate


def visible(text: str) -> str:
  """Strips `<think>...</think>` and `<thought>...</thought>` blocks from `text`.

  Args:
    text: Assistant response content string.

  Returns:
    The trimmed response text with inline reasoning blocks removed.
  """
  return re.sub(
      r"<(think|thought)>.*?(</\1>|$)", "", text or "", flags=re.S
  ).strip()


def extra_fields(part: Any, known: set[str]) -> dict[str, Any]:
  """Extracts non-null extra fields from a streamed SDK object `part`.

  The OpenAI SDK stores undeclared provider fields in `part.model_extra`.

  Args:
    part: Streamed Pydantic model object (delta, tool call, or function).
    known: Set of standard field names to exclude.

  Returns:
    Dictionary of extra fields not in `known` whose values are not `None`.
  """
  fields = getattr(part, "model_extra", None) or {}
  return {k: v for k, v in fields.items() if k not in known and v is not None}


def merged(old: Any, new: Any, key: str = "") -> Any:
  """Merges a single delta's extra field value `new` into `old`.

  Merges dictionaries key-by-key, concatenates lists, and replaces scalars.
  Delegates `thinking_blocks` lists to `thinking_blocks()`.

  Args:
    old: Accumulated field value so far.
    new: Incoming delta field value.
    key: Field name being merged.

  Returns:
    The merged field value.
  """
  if key == "thinking_blocks" and isinstance(new, list):
    return thinking_blocks(old if isinstance(old, list) else [], new)
  if isinstance(old, dict) and isinstance(new, dict):
    return {**old, **{k: merged(old.get(k), v, k) for k, v in new.items()}}
  if isinstance(old, list) and isinstance(new, list):
    return old + new
  return new


def thinking_blocks(
    blocks: list[dict[str, Any]], new: list[Any]
) -> list[dict[str, Any]]:
  """Accumulates streamed Claude `thinking_blocks` deltas.

  Joins consecutive deltas into the current block until a `signature` closes it;
  redacted blocks (containing `data`) arrive whole and are kept separate.

  Args:
    blocks: Existing list of accumulated thinking blocks.
    new: New list of thinking block deltas from the stream chunk.

  Returns:
    Updated list of thinking block dictionaries.
  """
  out = [dict(b) for b in blocks]
  for b in new:
    if not isinstance(b, dict):
      continue
    last = out[-1] if out else None
    if (
        last is None
        or last.get("signature")
        or last.get("data")
        or b.get("data")
        or last.get("type") != b.get("type")
    ):
      out.append(dict(b))
      continue
    last["thinking"] = (last.get("thinking") or "") + (b.get("thinking") or "")
    if b.get("signature"):
      last["signature"] = b["signature"]
  return out


def signed(block: Any) -> bool:
  """Returns whether `block` has a `signature` or redacted `data` field.

  Args:
    block: Candidate thinking block dictionary.

  Returns:
    `True` if Claude will accept `block` in a subsequent turn, else `False`.
  """
  return isinstance(block, dict) and bool(
      block.get("signature") or block.get("data")
  )


def drop_thinking(
    message: dict[str, Any], unless: Any = lambda block: False
) -> dict[str, Any]:
  """Filters `thinking_blocks` in `message`, keeping blocks matching `unless`.

  Args:
    message: Assistant message dictionary to modify in place.
    unless: Predicate `unless(block)` returning `True` for blocks to keep.

  Returns:
    The modified `message` dictionary.
  """
  if isinstance(message.get("thinking_blocks"), list):
    message["thinking_blocks"] = [
        b for b in message["thinking_blocks"] if unless(b)
    ]
  fields = message.get("provider_specific_fields")
  if isinstance(fields, dict) and isinstance(
      fields.get("thinking_blocks"), list
  ):
    message["provider_specific_fields"] = {
        **fields,
        "thinking_blocks": [b for b in fields["thinking_blocks"] if unless(b)],
    }
  return message


def marked(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
  """Returns the messages a Chat Completions call sends.

  For Claude, this is a copy whose system prompt and newest message carry
  `cache_control` (2 of Claude's 4 cache breakpoints), so every turn reads the
  conversation so far from the cache instead of paying for all of it again.
  The stored conversation stays as it is.

  Args:
    messages: The conversation so far.

  Returns:
    `messages` itself for other models, or the marked copy for Claude.
  """
  if not CACHE_MARK:
    return messages
  out = list(messages)
  for i in {0, len(out) - 1}:
    m, content = out[i], out[i].get("content")
    if isinstance(content, str) and content:
      out[i] = {
          **m,
          "content": [{
              "type": "text",
              "text": content,
              "cache_control": {"type": "ephemeral"},
          }],
      }
    else:
      out[i] = {**m, "cache_control": {"type": "ephemeral"}}
  return out


def response_input(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
  """Converts Chat Completions messages into Responses API input items.

  Assistant turns produced by the Responses API are replayed using their saved
  output items (including encrypted reasoning). Each function call takes its id
  and name from the turn's stored tool call, and its arguments as
  `parse_arguments` rewrote them.

  Args:
    messages: Conversation messages in Chat Completions format.

  Returns:
    The `input` list for a Responses API call.
  """
  items = []
  for m in messages:
    if m["role"] == "tool":
      items.append({
          "type": "function_call_output",
          "call_id": m["tool_call_id"],
          "output": m["content"],
      })
    elif m["role"] != "assistant":
      items.append({"role": m["role"], "content": m["content"]})
    elif "output_items" in m:
      calls = iter(m.get("tool_calls") or [])
      for item in m["output_items"]:
        call = None
        if item.get("type") == "function_call":
          call = next(calls, None)
        if call:
          item = {
              **item,
              "call_id": call["id"],
              "name": call["function"]["name"],
              "arguments": call["function"]["arguments"],
          }
        items.append(item)
    else:
      if m.get("content"):
        items.append({"role": "assistant", "content": m["content"]})
      items += [
          {
              "type": "function_call",
              "call_id": c["id"],
              "name": c["function"]["name"],
              "arguments": c["function"]["arguments"],
          }
          for c in m.get("tool_calls") or []
      ]
  return items


def chat_usage(usage: Any) -> Any:
  """Returns Responses API `usage` in the shape `record` and `report` read.

  Args:
    usage: A Responses API usage object, or None.

  Returns:
    An object with `prompt_tokens`, `completion_tokens` and
    `prompt_tokens_details.cached_tokens`, as Chat Completions reports them, or
    None.
  """
  if usage is None:
    return None
  details = getattr(usage, "input_tokens_details", None)
  return types.SimpleNamespace(
      prompt_tokens=usage.input_tokens or 0,
      completion_tokens=usage.output_tokens or 0,
      prompt_tokens_details=types.SimpleNamespace(
          cached_tokens=getattr(details, "cached_tokens", 0) or 0
      ),
  )


class MCPServer(taskbridge.MCPClient):
  """Client wrapper for a single task MCP server and its discovered tools."""

  def __init__(self, session: taskbridge.Session, spec: dict[str, Any]):
    super().__init__(session, spec["url"], client="custom-harness")
    self.name = spec["name"]
    self.tools: list[dict[str, Any]] = []

  async def start(self) -> None:
    """Initializes the MCP session and fetches the server's tool list."""
    await self.initialize()
    self.tools = await self.list_tools()

  async def call(self, name: str, arguments: dict[str, Any]) -> str:
    """Calls tool `name` on the MCP server and formats the result as text.

    Args:
      name: Unprefixed MCP tool name on this server.
      arguments: Tool input arguments dictionary.

    Returns:
      Formatted text output (prefixed with `error: ` if `isError` is set).
    """
    result = await self.call_tool(name, arguments)
    parts = []
    content = (
        result.get("content") if isinstance(result.get("content"), list) else []
    )
    for item in content:
      kind = item.get("type") if isinstance(item, dict) else None
      if kind == "text":
        parts.append(str(item.get("text", "")))
      elif kind == "resource":
        parts.append(json.dumps(item.get("resource"))[:TOOL_RESULT_CHARS])
      elif kind == "resource_link":  # its uri, name and mimeType
        parts.append(json.dumps(item)[:TOOL_RESULT_CHARS])
      else:
        parts.append(f"[{kind or 'unknown'} content not shown]")
    if not parts and result.get("structuredContent") is not None:
      parts.append(json.dumps(result["structuredContent"]))
    text = "\n".join(parts) or "(no content)"
    return f"error: {text}" if result.get("isError") else text


class Reply:
  """Accumulates a streamed chat-completion response and its tool calls."""

  def __init__(self):
    self.text, self.reasoning, self.calls, self.usage, self.finish = (
        "",
        "",
        {},
        None,
        None,
    )
    self.extra = {}  # fields beyond DELTA_FIELDS, sent back with the message
    self._by_index, self._by_id, self._last = {}, {}, None

  def add_call(self, part: Any) -> None:
    """Adds one streamed tool-call delta to the accumulated calls.

    Groups deltas by `index`, or by `id` when an endpoint omits or reuses
    `index`. Deltas with neither continue the most recent call unless
    `_another_call` detects a new call boundary. Preserves provider-specific
    extra fields on both the call and its `function`.

    Args:
      part: Streamed tool-call delta object from a completion chunk.
    """
    index, call_id = (
        getattr(part, "index", None),
        getattr(part, "id", None) or "",
    )
    function = getattr(part, "function", None)
    name = (getattr(function, "name", None) or "") if function else ""
    key = self._by_index.get(index) if index is not None else None
    if (
        key is not None
        and call_id
        and self.calls[key]["id"] not in ("", call_id)
    ):
      key = None
    if (
        key is not None
        and not call_id
        and name
        and self._another_call(self.calls[key], name)
    ):
      key = None
    if key is None and call_id:
      key = self._by_id.get(call_id)
    if (
        key is None
        and index is None
        and not call_id
        and self._last is not None
        and not (name and self._another_call(self.calls[self._last], name))
    ):
      key = self._last
    if key is None:
      key = len(self.calls)
      self.calls[key] = {
          "id": "",
          "name": "",
          "arguments": "",
          "extra": {},
          "function_extra": {},
      }
    if index is not None:
      self._by_index[index] = key
    if call_id:
      self._by_id[call_id] = key
    call = self.calls[key]
    call["id"] = call["id"] or call_id
    call["name"] = call["name"] or name
    call["arguments"] += (
        (getattr(function, "arguments", None) or "") if function else ""
    )
    call["extra"] = merged(call["extra"], extra_fields(part, CALL_FIELDS))
    if function:
      call["function_extra"] = merged(
          call["function_extra"], extra_fields(function, FUNCTION_FIELDS)
      )
    self._last = key

  @staticmethod
  def _another_call(call: dict[str, Any], name: str) -> bool:
    """Checks whether a nameless-ID delta for `name` starts a new tool call.

    Returns `True` when `call` already has a function name and either `name`
    differs or `call["arguments"]` is already a complete JSON object.

    Args:
      call: Currently accumulating tool-call dictionary.
      name: Function name on the incoming delta.

    Returns:
      `True` if the delta begins a separate tool call, else `False`.
    """
    if not call["name"]:
      return False
    if name != call["name"]:
      return True
    try:
      return isinstance(json.loads(call["arguments"]), dict)
    except ValueError:
      return False

  def message(self) -> dict[str, Any]:
    """Builds the assistant message dict for the conversation history.

    Preserves provider-specific fields while stripping unsigned thinking blocks
    that Claude would reject.

    Returns:
      The formatted assistant message dictionary.
    """
    message = {**self.extra, "role": "assistant", "content": self.text or None}
    if self.calls:
      message["tool_calls"] = [
          {
              **c["extra"],
              "id": c["id"],
              "type": "function",
              "function": {
                  **c["function_extra"],
                  "name": c["name"],
                  "arguments": c["arguments"],
              },
          }
          for c in self.calls.values()
      ]
    if self.reasoning:
      message["reasoning_content"] = self.reasoning
    return drop_thinking(message, unless=signed)


class OutOfTime(Exception):  # pylint: disable=g-bad-exception-name
  """Raised when retrying a failed model call would exceed the time budget."""


class CutOff(asyncio.TimeoutError):  # pylint: disable=g-bad-exception-name
  """Raised when a streamed reply is cut off by its per-call deadline."""


class StreamBadRequest(openai.OpenAIError):  # pylint: disable=g-bad-exception-name
  """Raised when an SSE stream reports a non-retryable bad request error.

  OpenAI streams report errors via `type` and `code` strings (such as
  `invalid_request_error` or `context_length_exceeded`) instead of an HTTP 400
  status. Treating them as 400-equivalent allows `remedy()` to adjust the
  request rather than retrying it unchanged.
  """


# `type` or `code` values of an in-stream error that mark a bad request
BAD_REQUEST = frozenset({
    "invalid_request_error",
    "context_length_exceeded",
    "invalid_value",
    "invalid_prompt",
})


def stream_error(error: Any) -> openai.OpenAIError:
  """Classifies an in-stream error object as a bad request or a truncated stream.

  Args:
    error: Error object or dict reported inside an SSE stream.

  Returns:
    `StreamBadRequest` if the error type, code, or message indicates an invalid
    request or context overflow; otherwise `StreamCut` so the call is retried.
  """
  def field(name: str) -> Any:
    if isinstance(error, dict):
      return error.get(name)
    return getattr(error, name, None)

  message = str(field("message") or "")
  named = {field("type"), field("code")} & BAD_REQUEST
  if named or CONTEXT_FULL.search(message):
    return StreamBadRequest(message)
  return StreamCut(f"the stream reported an error: {message}")


DELIVERABLE_EXTS = (
    "xlsx|xlsm|docx|pdf|ifc|dxf|dwg|json|geojson|csv|tsv|zip|xml|yaml|yml|"
    "txt|md|html|svg|png|jpg|jpeg|py|sh|step|stp|igs|iges|obj|stl|glb|gltf|"
    "parquet|sqlite|db|pptx|odt|ods"
)
DELIVERABLE_PATH_RE = re.compile(
    rf"(?:^|(?<=[\s`\"'(\[=,:]))((?:\./|\.\./|/|[A-Za-z0-9_.-]+/)*[A-Za-z0-9_.-]+\.(?:{DELIVERABLE_EXTS}))(?![A-Za-z0-9_.-])",
    re.I | re.M,
)


def append_unresolved_failures(summary: str, failures: list[str]) -> str:
  """Appends checks that still fail to the final message.

  The harness stops fixing when time runs out; returning a clean-looking
  summary at that point would claim compliance the gate did not confirm.
  """
  if not failures:
    return summary
  shown = failures[:10]
  lines = [f"- {f}" for f in shown]
  if len(failures) > len(shown):
    lines.append(f"- ... and {len(failures) - len(shown)} more")
  return (
      f"{(summary or '').rstrip()}\n\n## Unresolved deterministic checks\n"
      "These automated checks were still failing when time ran out:\n"
      + "\n".join(lines)
  )


# Harness-owned files that workers may mention in summaries or planner JSON.
# They are never task deliverables, even if their names resemble output files.
HARNESS_INTERNAL_FILES = frozenset({
    "verify_spec.py",
    "spec_constraints.json",
    "deliverable_metrics.json",
    "deliverable_metrics.template.json",
    "ple_extract.py",
    "deliverable_extractors.py",
})
WORKSPACE_DIRECTIVE_RE = re.compile(
    r"(?i)\b(?:working\s+in|work\s+in|working\s+directory(?:\s+is)?|"
    r"workdir(?:\s+is)?|workspace(?:\s+(?:root|directory))?(?:\s+is)?|"
    r"project\s+(?:documents\s+are\s+under|folder\s+is|directory\s+is|"
    r"root\s+is))\s+[`'\"]?(?P<path>/[^`'\"\s)]+)[`'\"]?"
)
ABSOLUTE_DELIVERABLE_RE = re.compile(
    r"(?i)\b(?:write|save|deliver|submit|produce)\s+(?:your\s+)?"
    r"(?:deliverable|output|submission|it)\s+(?:to|as|at)\s+"
    r"[`'\"]?(?P<path>/[^`'\"\s)]+)[`'\"]?"
)


def _clean_abs_path(raw: str) -> str:
  path = raw.strip().strip("`'\"()[]").rstrip(".,;:")
  if path != "/":
    path = path.rstrip("/")
  return posixpath.normpath(path)


def extract_task_workspace_dirs(task: str) -> list[str]:
  """Extracts absolute task workspace roots named in the task instruction.

  PLE tasks often run with a parent `workdir` (for example `/filesystem`) while
  the instruction names a project directory below it and refers to deliverables
  relative to that directory (`output/submission.zip`). Resolving those paths
  against the project root avoids checking `/filesystem/output/submission.zip`.
  """
  if not task:
    return []
  roots: list[str] = []

  def add(path: str) -> None:
    norm = _clean_abs_path(path)
    if norm and posixpath.isabs(norm) and norm not in roots:
      roots.append(norm)

  for match in WORKSPACE_DIRECTIVE_RE.finditer(task):
    add(match.group("path"))
  if not roots:
    # Fallback for instructions that name `<workspace>/output/<deliverable>`
    # without an explicit "working in" sentence.
    for match in ABSOLUTE_DELIVERABLE_RE.finditer(task):
      path = _clean_abs_path(match.group("path"))
      parent = posixpath.dirname(path)
      if posixpath.basename(parent) == "output":
        add(posixpath.dirname(parent))
  return roots


def _is_internal_deliverable(raw: str) -> bool:
  base = posixpath.basename(raw.replace("\\", "/")).lower()
  return base in HARNESS_INTERNAL_FILES


def _resolve_deliverable(
    raw: str, workdir: str, roots: list[str]
) -> str | None:
  raw = raw.strip().strip("`'\"()[]").rstrip(".,;:")
  if not raw or raw.startswith("//") or "://" in raw:
    return None
  if _is_internal_deliverable(raw):
    return None
  if posixpath.isabs(raw):
    return posixpath.normpath(raw)
  if roots:
    root = roots[0]
    root_base = posixpath.basename(root)
    # A summary may name the workspace directory explicitly rather than a path
    # relative to it (for example `task_dir/output/report.pdf`).
    if raw == root_base or raw.startswith(root_base + "/"):
      return posixpath.normpath(posixpath.join(workdir, raw))
    return posixpath.normpath(posixpath.join(root, raw))
  return posixpath.normpath(posixpath.join(workdir, raw))


def _archive_member_names(paths: list[str]) -> set[str]:
  names: set[str] = set()
  for path in paths:
    try:
      if not os.path.isfile(path):
        continue
      with zipfile.ZipFile(path) as zf:
        for info in zf.infolist():
          if info.is_dir():
            continue
          names.add(posixpath.basename(info.filename).lower())
    except Exception:
      continue
  return names


def extract_deliverable_paths(
    plan: str, summary: str, workdir: str, roots: list[str] | None = None
) -> list[str]:
  """Extracts unique candidate deliverable file paths from `summary` and `plan`.

  Args:
    plan: Planner output text.
    summary: Worker summary text.
    workdir: Task container working directory.
    roots: Optional task workspace roots for resolving relative paths.

  Returns:
    Deduplicated list of normalized candidate file paths (up to 50).
  """
  roots = list(roots or [])
  candidates: list[tuple[str, str]] = []
  for text in (summary, plan):
    if not text:
      continue
    for match in DELIVERABLE_PATH_RE.finditer(text):
      raw = match.group(1).lstrip("`'\"(:[{").rstrip("`'\".,;:)]}")
      if (
          not raw
          or raw.startswith("//")
          or "://" in text[max(0, match.start() - 8):match.start() + 3]
      ):
        continue
      norm = _resolve_deliverable(raw, workdir, roots)
      if norm:
        candidates.append((raw, norm))

  # Files listed as contents of a submitted archive are checked through that
  # archive, not as standalone files at the task root.
  archives = [
      norm for raw, norm in candidates if raw.lower().endswith(".zip")
  ]
  members = _archive_member_names(archives)
  if members:
    filtered: list[tuple[str, str]] = []
    for raw, norm in candidates:
      posix_raw = raw.replace("\\", "/")
      if (
          posixpath.dirname(posix_raw) in ("", ".")
          and posixpath.basename(posix_raw).lower() in members
      ):
        continue
      filtered.append((raw, norm))
    candidates = filtered

  seen: set[str] = set()
  paths: list[str] = []
  for _raw, norm in candidates:
    if norm not in seen:
      seen.add(norm)
      paths.append(norm)
      if len(paths) >= 50:
        break
  return paths


MAX_LEDGER_ITEMS = 60
LEDGER_DISPLAY_ITEMS = 24


def parse_gap_lines(text: str) -> list[str]:
  """Splits a numbered or bulleted verifier reply into individual gaps."""
  gaps: list[str] = []
  for raw in (text or "").splitlines():
    line = raw.strip()
    if not line:
      continue
    match = re.match(r"^(?:\d+[.)]|[-*])\s+(.*)$", line)
    if match:
      gaps.append(match.group(1).strip())
  if gaps:
    return gaps
  stripped = (text or "").strip()
  if not stripped or stripped.strip("*_. \r\n\t").upper() == "PASS":
    return []
  return [stripped]


class GapLedger:
  """Tracks verification gaps across fix rounds as a regression checklist.

  Every precheck failure and verifier gap stays visible by id in later rounds,
  so a fix for a new gap cannot silently drop an earlier check. Identical gaps
  reported by different sources are one item; each source reconciles only the
  items it reported, and an item resolves when no active source reports it.
  """

  def __init__(self, max_items: int = MAX_LEDGER_ITEMS):
    self.max_items = max_items
    self.round = 0
    self._items: dict[str, dict[str, Any]] = {}
    self._order: list[str] = []
    self._dropped_keys: set[str] = set()
    self._dropped = 0

  @staticmethod
  def _gap_key(text: str) -> str:
    return re.sub(r"\s+", " ", str(text)).strip().lower()

  def begin_round(self, label: str = "") -> None:
    """Starts a new verification/fix round."""
    self.round += 1

  def record(self, source: str, gaps: list[str]) -> None:
    """Reconciles the gaps reported by `source` in the current round."""
    current: dict[str, str] = {}
    for raw in gaps:
      text = str(raw).strip().lstrip("-* ").strip()
      if not text:
        continue
      key = self._gap_key(text)
      if key not in current:
        current[key] = text

    for key in self._order:
      item = self._items[key]
      active = item["active_sources"]
      if source in active and key not in current:
        active.remove(source)
        if not active:
          item["status"] = "resolved"
          item["resolved_round"] = self.round

    for key, text in current.items():
      if key in self._items:
        item = self._items[key]
        if source not in item["active_sources"]:
          item["active_sources"].append(source)
        if source not in item["sources"]:
          item["sources"].append(source)
        was_resolved = item["status"] != "open"
        item["text"] = text
        item["last_seen"] = self.round
        item["status"] = "open"
        item["resolved_round"] = None
        if was_resolved:
          item["reopened"] = item.get("reopened", 0) + 1
      elif len(self._order) < self.max_items:
        self._items[key] = {
            "id": f"G{len(self._order) + 1:02d}",
            "text": text,
            "source": source,
            "sources": [source],
            "active_sources": [source],
            "first_seen": self.round,
            "last_seen": self.round,
            "status": "open",
            "resolved_round": None,
        }
        self._order.append(key)
      elif key not in self._dropped_keys:
        self._dropped_keys.add(key)
        self._dropped += 1

  def open_items(self) -> list[dict[str, Any]]:
    """Returns open items in first-seen order."""
    return [
        self._items[k] for k in self._order if self._items[k]["status"] == "open"
    ]

  def all_items(self) -> list[dict[str, Any]]:
    """Returns every ledger item in first-seen order."""
    return [self._items[k] for k in self._order]

  def summary_line(self) -> str:
    """Returns a compact one-line status summary for logs."""
    items = self.all_items()
    open_count = sum(1 for item in items if item["status"] == "open")
    reopened = sum(1 for item in items if item.get("reopened"))
    return (
        f"gap ledger: {open_count} open, {len(items) - open_count} resolved, "
        f"{reopened} reopened"
    )

  def format_for_prompt(self, limit: int = LEDGER_DISPLAY_ITEMS) -> str:
    """Formats the ledger as a compact checklist for verifier/fix prompts."""
    if not self._order:
      return ""
    items = self.all_items()
    open_count = sum(1 for item in items if item["status"] == "open")
    # Keep all open gaps first, then the most recent resolved ones as
    # regression checks.
    ordered = [i for i in items if i["status"] == "open"]
    ordered += [i for i in items if i["status"] != "open"][-max(0, limit - len(ordered)):]
    shown = ordered[:limit]
    hidden = len(items) - len(shown)
    reopened = sum(1 for item in items if item.get("reopened"))
    status_bits = f"{open_count} open, {len(items) - open_count} resolved"
    if reopened:
      status_bits += f", {reopened} reopened"
    lines = [
        "## Verification gap ledger",
        f"Status: {status_bits}.",
        "Re-check each item; omit it only if it is fixed and do not regress "
        "resolved items.",
    ]
    for item in shown:
      status = item["status"]
      if status == "resolved":
        status = f"resolved r{item.get('resolved_round')}"
      else:
        status = f"open since r{item['first_seen']}"
      if item.get("reopened"):
        status += f", reopened {item['reopened']}"
      sources = "/".join(item.get("sources") or [item.get("source", "")])
      lines.append(f"- [{item['id']}][{sources}, {status}] {item['text']}")
    if self._dropped:
      lines.append(f"- ({self._dropped} further gap(s) not retained)")
    if hidden:
      lines.append(f"- ({hidden} older item(s) omitted)")
    if open_count == 0:
      lines.append("- No open ledger gaps.")
    return "\n".join(lines)


class StreamCut(openai.OpenAIError):  # pylint: disable=g-bad-exception-name
  """Raised when an SSE stream ends before reporting a finish reason.

  Indicates a dropped connection, proxy timeout, or transient in-stream error.
  The partial response is discarded and the call is retried.
  """


class Agent:
  """Manages the conversation, tool execution, and context compaction loop."""

  def __init__(self, session: taskbridge.Session):
    self.session = session
    self.tools = list(TOOLS)
    self.active_tools: list[dict[str, Any]] | None = None
    self.mcp: dict[str, tuple[MCPServer, dict[str, Any]]] = {}
    self.messages: list[dict[str, Any]] = []
    self.prompt_tokens = 0
    # Each call asks for output_limit(): output_ceiling (MAX_OUTPUT_TOKENS,
    # lowered by shrink_output when the endpoint refuses that many), or less
    # when the context window has less room beside the prompt.
    self.output_ceiling = int(os.environ.get("MAX_OUTPUT_TOKENS", "32000"))
    self.context_window: int | None = None  # learned from a context-full error
    self.max_output = self.output_ceiling  # the limit the last call asked for
    # max_tokens once an endpoint refuses this one
    self.token_limit = "max_completion_tokens"
    # empty once an endpoint refuses it
    self.effort = {"reasoning_effort": EFFORT}
    # whether calls go to the Responses API rather than Chat Completions
    self.responses = MODEL.lower().startswith(RESPONSES_MODELS)
    self.finish_margin = FINISH_MARGIN_SEC
    self.verify_spec_sha256: str = ""
    self.verify_spec_bytes: bytes = b""
    self.frozen_constraint_count: int = 0
    # Constraints from the task text at the first build. Later (worker-written)
    # planner JSON can tighten these but not drop or loosen them.
    self.baseline_constraints: list = []
    self.baseline_captured: bool = False
    self.spec_corpus: dict[str, str] | None = None
    self.corpus_truncated: set[str] = set()
    self._solution_precheck_cache: dict[str, tuple[str, list[str], list[str]]] = {}
    # Persistent verification gaps across precheck/verifier/fix rounds.
    self.gap_ledger = GapLedger()
    # Deliverable paths named in spec_constraints.json, for snapshotting.
    self.spec_deliverables: list[str] = []
    self.spec_gate_error: str = ""
    self.spec_prompt: str = ""
    self.pending_images: list[tuple[str, str, str]] = []
    # Non-empty once the model endpoint has stopped answering for good (an
    # exhausted quota, an outage). The run then ends cleanly with whatever is
    # on disk, so a partial deliverable is still graded instead of becoming a
    # harness error.
    self.model_down: str = ""

  async def probe_environment(self) -> str:
    """Probes installed Python libraries and CLI tools in the task container.

    Returns:
      A concise multi-line summary of available libraries and CLI tools, or an
      empty string if the probe fails.
    """
    script = """python3 - <<'PYEOF'
import importlib.metadata as md
import importlib.util
import shutil
import sys

pkgs = [
    ("ifcopenshell", "ifcopenshell"),
    ("ezdxf", "ezdxf"),
    ("shapely", "shapely"),
    ("openpyxl", "openpyxl"),
    ("docx", "python-docx"),
    ("pypdf", "pypdf"),
    ("PyPDF2", "PyPDF2"),
    ("pdfplumber", "pdfplumber"),
    ("fitz", "PyMuPDF"),
    ("reportlab", "reportlab"),
    ("scipy", "scipy"),
    ("numpy", "numpy"),
    ("pandas", "pandas"),
    ("matplotlib", "matplotlib"),
    ("PIL", "Pillow"),
    ("lxml", "lxml"),
    ("yaml", "pyyaml"),
    ("geopandas", "geopandas"),
    ("trimesh", "trimesh"),
    ("sympy", "sympy"),
    ("pint", "pint"),
    ("cv2", "opencv-python"),
    ("pptx", "python-pptx"),
    ("cadquery", "cadquery"),
    ("build123d", "build123d"),
    ("openseespy", "openseespy"),
    ("pandapower", "pandapower"),
    ("gmsh", "gmsh"),
    ("meshio", "meshio"),
    ("pyvista", "pyvista"),
    ("OCP", "cadquery-ocp"),
]
installed, missing = [], []
for mod, label in pkgs:
  if importlib.util.find_spec(mod) is not None:
    ver = ""
    try:
      ver = f" ({md.version(label)})"
    except Exception:
      pass
    installed.append(f"{label}{ver}")
  else:
    missing.append(label)

tools = [
    "python3", "libreoffice", "soffice", "pdftoppm", "pdftotext", "pdfinfo",
    "gs", "pandoc", "jq", "rg", "unzip", "zip", "7z", "xelatex", "pdflatex",
    "convert", "magick", "ffmpeg", "octave", "gcc", "node",
    "gmsh", "ccx", "freecadcmd", "OpenSees",
]
avail_tools = [t for t in tools if shutil.which(t)]
print(f"Python: {sys.version.split()[0]}")
print("Installed Python libraries:", ", ".join(installed) if installed else "none")
print("Missing probed libraries:", ", ".join(missing) if missing else "none")
print("Available CLI tools:", ", ".join(avail_tools) if avail_tools else "none")
PYEOF"""
    try:
      result = await self.session.exec(script, 20)
    except Exception as exc:
      await self.session.log(f"env probe failed: {exc}")
      return ""
    if result.get("exit_code") != 0:
      await self.session.log(
          f"env probe exited {result.get('exit_code')}: {result.get('output', '')[:300]}"
      )
      return ""
    return (result.get("output") or "").strip()

  async def precheck_deliverables(
      self, plan: str, summary: str
  ) -> tuple[str, list[str]]:
    """Runs deterministic existence, size, and format checks on deliverables.

    Args:
      plan: Planner output text.
      summary: Worker summary text.

    Returns:
      A tuple `(report_text, failures)` where `report_text` is a human-readable
      summary for `VERIFIER` and `failures` is a list of failure descriptions.
    """
    roots = extract_task_workspace_dirs(self.session.instruction)
    paths = extract_deliverable_paths(
        plan, summary, self.session.workdir, roots=roots
    )
    if not paths:
      lines = ["No candidate deliverable paths extracted from plan/summary."]
      spec_report, spec_failures = await self.run_verify_spec_gate()
      if spec_report:
        lines.append(spec_report)
      return "\n".join(lines), spec_failures

    encoded = base64.b64encode(json.dumps(paths).encode("utf-8")).decode("ascii")
    cache_b64 = base64.b64encode(
        json.dumps(
            {k: v[0] for k, v in self._solution_precheck_cache.items()}
        ).encode("utf-8")
    ).decode("ascii")
    metrics_path = os.environ.get("VERIFY_METRICS_PATH", VERIFY_METRICS_DEFAULT)
    metrics_b64 = base64.b64encode(
        json.dumps(metrics_path).encode("utf-8")
    ).decode("ascii")
    # Embed the extractor source so archive expansion and content checks cannot
    # be skipped when the `/tmp` copy written by the inventory pass is missing.
    dext_b64 = ""
    dext_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "deliverable_extractors.py"
    )
    if os.path.isfile(dext_path):
      with open(dext_path, "rb") as fh:
        dext_b64 = base64.b64encode(fh.read()).decode("ascii")
    script = f"""python3 - <<'PYEOF'
import base64, csv, hashlib, json, os, sys, xml.etree.ElementTree as ET, zipfile

paths = json.loads(base64.b64decode("{encoded}").decode("utf-8"))
sol_cache = json.loads(base64.b64decode("{cache_b64}").decode("utf-8"))
metrics_path = json.loads(base64.b64decode("{metrics_b64}").decode("utf-8"))
passed, failed, warnings, sol_results = [], [], [], {{}}

_dext = None
if "{dext_b64}":
  try:
    import types as _types
    _dext = _types.ModuleType("deliverable_extractors")
    exec(
        compile(base64.b64decode("{dext_b64}").decode("utf-8"),
                "<deliverable_extractors>", "exec"),
        _dext.__dict__,
    )
  except Exception:
    _dext = None
if _dext is None:
  try:
    if "/tmp" not in sys.path:
      sys.path.insert(0, "/tmp")
    import deliverable_extractors as _dext
  except Exception:
    _dext = None
if _dext is not None:
  try:
    _members, _arch_errors = _dext.expand_archives(paths)
    for _err in _arch_errors:
      if _err not in failed:
        failed.append(_err)
    paths.extend(_members)
  except Exception as _exc:
    warnings.append(f"WARNING: archive expansion failed: {{_exc}}")

def opt_import(name):
  try:
    return __import__(name)
  except Exception:
    return None

openpyxl = opt_import("openpyxl")
docx = opt_import("docx")
pypdf = opt_import("pypdf") or opt_import("PyPDF2")
fitz = opt_import("fitz")
ifcopenshell = opt_import("ifcopenshell")
ezdxf = opt_import("ezdxf")
yaml = opt_import("yaml")

for p in paths:
  if not os.path.exists(p):
    failed.append(f"MISSING: {{p}}")
    continue
  if not os.path.isfile(p):
    failed.append(f"NOT A FILE: {{p}}")
    continue
  size = os.path.getsize(p)
  if size <= 0:
    failed.append(f"EMPTY (0 bytes): {{p}}")
    continue
  ext = os.path.splitext(p)[1].lower()
  try:
    with open(p, "rb") as fh:
      head = fh.read(32)
    if ext in (".json", ".geojson"):
      with open(p, "r", encoding="utf-8") as fh:
        json.load(fh)
    elif ext in (".xlsx", ".xlsm", ".docx", ".pptx", ".zip"):
      if not head.startswith(b"PK\\x03\\x04") and not head.startswith(b"PK"):
        raise ValueError("missing ZIP/OOXML magic bytes")
      with zipfile.ZipFile(p, "r") as zf:
        bad = zf.testzip()
        if bad is not None:
          raise ValueError(f"corrupt zip member: {{bad}}")
        names = set(zf.namelist())
      if ext in (".xlsx", ".xlsm"):
        if "[Content_Types].xml" not in names:
          raise ValueError("missing [Content_Types].xml in xlsx")
        if openpyxl is not None:
          wb = openpyxl.load_workbook(p, read_only=True, data_only=True)
          _ = wb.sheetnames
          wb.close()
      elif ext == ".docx":
        if "word/document.xml" not in names:
          raise ValueError("missing word/document.xml in docx")
        if docx is not None:
          d = docx.Document(p)
          _ = len(d.paragraphs)
      elif ext == ".pptx":
        if "ppt/presentation.xml" not in names:
          raise ValueError("missing ppt/presentation.xml in pptx")
    elif ext == ".pdf":
      if not head.lstrip().startswith(b"%PDF-"):
        raise ValueError("missing %PDF- header")
      if pypdf is not None:
        r = pypdf.PdfReader(p)
        if len(r.pages) < 1:
          raise ValueError("PDF has 0 pages")
      elif fitz is not None:
        doc = fitz.open(p)
        if doc.page_count < 1:
          raise ValueError("PDF has 0 pages")
        doc.close()
    elif ext == ".ifc":
      if b"ISO-10303-21;" not in head and not head.lstrip(b"\\xef\\xbb\\xbf \\t\\r\\n").startswith(b"ISO-10303-21"):
        raise ValueError("missing ISO-10303-21 STEP header")
      if ifcopenshell is not None:
        model = ifcopenshell.open(p)
        if not model.by_type("IfcRoot"):
          raise ValueError("empty IFC model (no IfcRoot entities)")
    elif ext == ".dxf":
      if ezdxf is not None:
        ezdxf.readfile(p)
      else:
        with open(p, "r", encoding="utf-8", errors="replace") as fh:
          txt = fh.read()
        if "SECTION" not in txt or "EOF" not in txt:
          raise ValueError("missing SECTION/EOF in DXF")
    elif ext == ".csv":
      with open(p, "r", encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))
      if not rows:
        raise ValueError("CSV has 0 rows")
    elif ext in (".xml", ".svg"):
      ET.parse(p)
    elif ext in (".yaml", ".yml") and yaml is not None:
      with open(p, "r", encoding="utf-8") as fh:
        yaml.safe_load(fh)
    elif ext == ".png":
      if not head.startswith(b"\\x89PNG\\r\\n\\x1a\\n"):
        raise ValueError("invalid PNG magic bytes")
    elif ext in (".jpg", ".jpeg"):
      if not head.startswith(b"\\xff\\xd8\\xff"):
        raise ValueError("invalid JPEG magic bytes")
    elif ext in (".sqlite", ".db"):
      if not head.startswith(b"SQLite format 3\\x00"):
        raise ValueError("invalid SQLite header")
    elif ext == ".py":
      with open(p, "r", encoding="utf-8") as fh:
        _src = fh.read()
      compile(_src, p, "exec")
      if os.path.basename(p) == "solution.py" and ("OUT_PATH" in _src or "sys.argv" in _src):
        _sha = hashlib.sha256(_src.encode("utf-8")).hexdigest()
        if sol_cache.get(p) != _sha:
          import subprocess as _sp, sys as _sys
          _out_ifc = "/tmp/_precheck_solution_out.ifc"
          if os.path.exists(_out_ifc):
            os.remove(_out_ifc)
          _sol_err, _sol_warn = [], []
          try:
            _r = _sp.run([_sys.executable, p, _out_ifc], capture_output=True, text=True, timeout={PRECHECK_SOLUTION_TIMEOUT_SEC})
            if _r.returncode != 0:
              _sol_err.append(f"INVALID FORMAT ({{p}}): execution failed (rc={{_r.returncode}}): {{(_r.stderr or _r.stdout)[-400:]}}")
            elif os.path.isfile(_out_ifc) and os.path.getsize(_out_ifc) > 0:
              paths.append(_out_ifc)
          except _sp.TimeoutExpired:
            _sol_warn.append(f"WARNING ({{p}}): precheck execution timed out after {PRECHECK_SOLUTION_TIMEOUT_SEC}s; skipped")
          sol_results[p] = {{"sha": _sha, "errors": _sol_err, "warnings": _sol_warn}}
          failed.extend(_sol_err)
          warnings.extend(_sol_warn)
          if _sol_err:
            continue
    passed.append(f"OK: {{p}} ({{size}} bytes)")
  except Exception as exc:
    failed.append(f"INVALID FORMAT ({{p}}): {{exc}}")

if _dext is not None:
  try:
    _sanity_targets = [p for p in paths if not p.lower().endswith(".zip")]
    for _err in _dext.sanity_check_deliverables(_sanity_targets):
      if _err not in failed:
        failed.append(_err)
  except Exception:
    pass
  try:
    for _err in _dext.check_metrics_consistency(
        metrics_path, paths, base_dir=os.getcwd()
    ):
      if _err not in failed:
        failed.append(_err)
  except Exception as _exc:
    warnings.append(f"WARNING: metrics consistency check failed: {{_exc}}")

print(json.dumps({{"passed": passed, "failed": failed, "warnings": warnings, "sol_results": sol_results}}))
PYEOF"""
    try:
      result = await self.session.exec(script, PRECHECK_TIMEOUT_SEC)
    except Exception as exc:
      return f"Pre-check execution failed: {exc}", []
    if result.get("exit_code") != 0:
      out = (result.get("output") or "").strip()[:500]
      return f"Pre-check script exited {result.get('exit_code')}: {out}", []
    try:
      data = json.loads((result.get("output") or "").strip().splitlines()[-1])
      passed = data.get("passed", [])
      failed = data.get("failed", [])
      warnings = data.get("warnings", [])
      sol_results = data.get("sol_results") or {}
    except Exception as exc:
      return f"Pre-check output parse error: {exc}", []
    for p, entry in sol_results.items():
      if isinstance(entry, dict) and entry.get("sha"):
        self._solution_precheck_cache[p] = (
            str(entry["sha"]),
            list(entry.get("errors") or []),
            list(entry.get("warnings") or []),
        )
    for p in paths:
      if p in self._solution_precheck_cache and p not in sol_results:
        _, c_errs, c_warns = self._solution_precheck_cache[p]
        for e in c_errs:
          if e not in failed:
            failed.append(e)
        for w in c_warns:
          if w not in warnings:
            warnings.append(w)
    lines = []
    if failed:
      lines.append("FAILED CHECKS:")
      lines.extend(f"- {item}" for item in failed)
    if warnings:
      lines.append("WARNINGS:")
      lines.extend(f"- {item}" for item in warnings)
    if passed:
      lines.append("PASSED CHECKS:")
      lines.extend(f"- {item}" for item in passed)

    spec_report, spec_failures = await self.run_verify_spec_gate()
    if spec_report:
      lines.append(spec_report)
    for item in spec_failures:
      if item not in failed:
        failed.append(item)
    return "\n".join(lines) or "No deliverable checks produced.", failed

  async def install_and_inventory(self) -> str:
    """Installs `/tmp/ple_extract.py` in the container and runs `--inventory`.

    Returns:
      The inventory output string, or an empty string if unavailable/failed.
    """
    extractor_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "ple_extract.py"
    )
    if not os.path.isfile(extractor_path):
      return ""
    with open(extractor_path, "rb") as fh:
      encoded = base64.b64encode(fh.read()).decode("ascii")
    dext_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "deliverable_extractors.py"
    )
    dext_snippet = ""
    if os.path.isfile(dext_path):
      with open(dext_path, "rb") as fh:
        dext_encoded = base64.b64encode(fh.read()).decode("ascii")
      dext_snippet = (
          f"open('/tmp/deliverable_extractors.py', 'wb').write(base64.b64decode('{dext_encoded}'))\n"
      )
    cmd = (
        "python3 - <<'PYEOF'\n"
        "import base64\n"
        f"open('/tmp/ple_extract.py', 'wb').write(base64.b64decode('{encoded}'))\n"
        f"{dext_snippet}"
        "PYEOF\n"
        f"python3 /tmp/ple_extract.py --inventory {json.dumps(self.session.workdir)}"
    )
    try:
      result = await self.session.exec(cmd, 30)
    except Exception as exc:
      await self.session.log(f"inventory failed: {exc}")
      return ""
    if result.get("exit_code") != 0:
      await self.session.log(
          f"inventory exited {result.get('exit_code')}: {result.get('output', '')[:300]}"
      )
      return ""
    return (result.get("output") or "").strip()

  async def collect_spec_corpus(self) -> dict[str, str]:
    """Collects text/JSON from non-output, non-superseded workspace input files."""
    if self.spec_corpus is not None:
      return self.spec_corpus
    script = """python3 - <<'PYEOF'
import json, os, re, subprocess, sys, time
start = time.monotonic()
workdir = os.getcwd()
skip_dirs = {"output", "submission", "deliverables", ".git", "__pycache__", "node_modules", ".venv"}
superseded_re = re.compile(r"(?:^|[/_\\s-])(?:superseded|void|obsolete|deprecated|archived?)(?:$|[/_\\s.-])", re.I)
rev_re = re.compile(r"(?i)(?:^|[/_\\s-])rev[_\\s-]*([0-9]+|[a-z])(?:$|[/_\\s.-])")
text_exts = {".md", ".txt", ".json"}
doc_exts = {".pdf", ".docx", ".xlsx", ".xlsm"}
corpus = {}
truncated = []
candidates = []
for root, dirs, files in os.walk(workdir):
  dirs[:] = sorted(d for d in dirs if d not in skip_dirs)
  for fn in sorted(files):
    p = os.path.join(root, fn)
    rel = os.path.relpath(p, workdir)
    if superseded_re.search(rel):
      continue
    ext = os.path.splitext(fn)[1].lower()
    if ext not in text_exts and ext not in doc_exts:
      continue
    try:
      if os.path.getsize(p) > 512 * 1024:
        truncated.append(rel)
        continue
    except OSError:
      continue
    candidates.append((rel, p, ext))

# Drop older rev files when a newer rev with the same base stem exists.
by_stem = {}
for rel, p, ext in candidates:
  m = rev_re.search(rel)
  if m:
    stem = rev_re.sub("_", rel).lower()
    tok = m.group(1).upper()
    rank = (1, int(tok)) if tok.isdigit() else (0, ord(tok))
    prev = by_stem.get(stem)
    if prev is None or rank > prev[0]:
      by_stem[stem] = (rank, rel)
superseded_revs = set()
for rel, _, _ in candidates:
  m = rev_re.search(rel)
  if m:
    stem = rev_re.sub("_", rel).lower()
    if by_stem.get(stem, (None, rel))[1] != rel:
      superseded_revs.add(rel)
candidates = [(r, p, e) for r, p, e in candidates if r not in superseded_revs]

if len(candidates) > 12:
  truncated.append("*")

for rel, p, ext in candidates[:12]:
  if time.monotonic() - start > 60.0:
    truncated.append("*")
    break
  try:
    if ext in text_exts:
      with open(p, "r", encoding="utf-8", errors="replace") as fh:
        txt = fh.read(30001)
      if len(txt) > 30000:
        truncated.append(rel)
        txt = txt[:30000]
      corpus[rel] = txt
    elif os.path.isfile("/tmp/ple_extract.py"):
      r = subprocess.run(
          [sys.executable, "/tmp/ple_extract.py", "--extract", p, "--max-chars", "30001"],
          capture_output=True, text=True, timeout=10,
      )
      if r.returncode == 0 and r.stdout.strip():
        txt = r.stdout
        if len(txt) > 30000:
          truncated.append(rel)
          txt = txt[:30000]
        corpus[rel] = txt
  except Exception:
    truncated.append(rel)
print(json.dumps({"corpus": corpus, "truncated": sorted(set(truncated))}))
PYEOF"""
    corpus: dict[str, str] = {}
    trunc: set[str] = set()
    try:
      res = await self.session.exec(script, 90)
      if res.get("exit_code") == 0 and (res.get("output") or "").strip():
        parsed = json.loads((res.get("output") or "").strip().splitlines()[-1])
        if isinstance(parsed, dict) and isinstance(parsed.get("corpus"), dict):
          corpus = {str(k): str(v) for k, v in parsed["corpus"].items() if v}
          trunc = {str(x) for x in (parsed.get("truncated") or []) if x}
    except Exception:
      corpus = {}
      trunc = {"*"}
    self.spec_corpus = corpus
    self.corpus_truncated = trunc
    return corpus

  async def build_and_freeze_spec_suite(
      self, task: str, plan: str, upgrade_only: bool = False
  ) -> str:
    """Builds, audits, installs, and SHA-256-freezes `/tmp/verify_spec.py`.

    Constraints found on the first call (the task text, before the worker
    runs) are a floor: later planner JSON may tighten them but not drop or
    loosen them (`SPEC_LOCK_BASELINE=0` turns this off).

    Planner JSON in `/tmp/spec_constraints.json` is authoritative. Regex
    extraction from `task`/`plan` is a fallback only: line-derived guesses are
    merged only when the planner produced no constraints, and explicitly
    claused deterministic constraints are merged when they do not duplicate a
    planner clause.

    Missing constraints are a skip, not a failure: many engineering tasks have
    no numeric `quantity operator value unit` line, and the verifier still
    grades those tasks.

    Returns:
      A diagnostic note for `WORKER` / logs.
    """
    raw_json = ""
    try:
      res = await self.session.exec(
          f"if [ -f {SPEC_CONSTRAINTS_PATH} ]; then cat {SPEC_CONSTRAINTS_PATH}; fi",
          15,
      )
      if res.get("exit_code") == 0:
        raw_json = (res.get("output") or "").strip()
    except Exception as exc:
      await self.session.log(f"spec_constraints read failed: {exc}")

    det_constraints = spec_constraints.parse_constraints_from_text(
        f"{task}\n{plan}", source_doc="task_and_plan"
    )
    corpus = await self.collect_spec_corpus()
    skipped: list[str] = []
    try:
      constraints, skipped = spec_constraints.load_and_merge_constraints(
          raw_json, deterministic=det_constraints
      )
    except Exception as exc:
      skipped = [f"invalid planner JSON: {exc}"]
      constraints = det_constraints

    if skipped:
      await self.session.log(
          "spec_constraints dropped: " + "; ".join(skipped[:10])
      )

    if corpus and constraints:
      constraints, q_rejected = spec_constraints.verify_quotes(
          constraints, corpus, require_quote=False, truncated_docs=self.corpus_truncated
      )
      if q_rejected:
        await self.session.log(
            "spec_constraints quote rejected: " + "; ".join(q_rejected[:10])
        )

    if SPEC_LOCK_BASELINE:
      if not self.baseline_captured:
        self.baseline_captured = True
        self.baseline_constraints = [
            c for c in constraints if c.source != "corpus"
        ]
      elif self.baseline_constraints:
        constraints, notes = spec_constraints.merge_with_baseline(
            constraints, self.baseline_constraints
        )
        if notes:
          await self.session.log("spec baseline: " + "; ".join(notes[:10]))

    if corpus:
      ws_constraints = spec_constraints.parse_workspace_corpus(corpus)
      existing = {
          (c.applies_to, c.operator, c.threshold, c.unit.lower())
          for c in constraints
      }
      for c in ws_constraints:
        key = (c.applies_to, c.operator, c.threshold, c.unit.lower())
        if key not in existing:
          existing.add(key)
          constraints.append(c)

    roots = extract_task_workspace_dirs(task)
    deliverables = extract_deliverable_paths(
        plan, "", self.session.workdir, roots=roots
    )
    if raw_json:
      try:
        parsed_meta = json.loads(spec_constraints.strip_fence(raw_json))
        if isinstance(parsed_meta, dict) and isinstance(
            parsed_meta.get("deliverables"), list
        ):
          for d in parsed_meta["deliverables"]:
            p = _resolve_deliverable(
                str(d), self.session.workdir, roots
            )
            if p and p not in deliverables:
              deliverables.append(p)
      except Exception:
        pass

    self.spec_deliverables = list(deliverables)

    if not constraints:
      if upgrade_only:
        return ""
      self.spec_gate_error = ""
      self.spec_prompt = ""
      note = (
          "No structured numeric constraints found in "
          f"{SPEC_CONSTRAINTS_PATH} or task/plan; the spec gate is skipped "
          "(not a failure)."
      )
      await self.session.log(f"verify_spec gate: {note}")
      return note

    if upgrade_only and len(constraints) <= self.frozen_constraint_count:
      return ""

    script_text = spec_constraints.generate_verify_script(
        constraints, deliverables
    )
    ok, issues = spec_constraints.audit_generated_script(
        constraints, script_text
    )
    if not ok:
      self.spec_gate_error = "Spec suite build skipped: " + "; ".join(issues)
      self.spec_prompt = ""
      await self.session.log(f"verify_spec gate: {self.spec_gate_error}")
      return self.spec_gate_error

    self.spec_prompt = spec_constraints.spec_prompt_section(constraints)
    self.verify_spec_bytes = script_text.encode("utf-8")
    self.verify_spec_sha256 = spec_constraints.sha256_bytes(
        self.verify_spec_bytes
    )
    self.spec_gate_error = ""

    if not await self.reinstall_verify_spec():
      self.verify_spec_sha256 = ""
      self.verify_spec_bytes = b""
      self.spec_gate_error = (
          f"Spec suite skipped: failed to install {VERIFY_SPEC_PATH}."
      )
      self.spec_prompt = ""
      await self.session.log(f"verify_spec gate: {self.spec_gate_error}")
      return self.spec_gate_error

    self.frozen_constraint_count = len(constraints)
    note = (
        f"{VERIFY_SPEC_PATH} generated and locked "
        f"(sha256={self.verify_spec_sha256[:12]}, "
        f"{len(constraints)} constraint(s) "
        f"[planner={sum(1 for c in constraints if c.source == 'planner')}, "
        f"deterministic={sum(1 for c in constraints if c.source != 'planner')}], "
        f"{len(deliverables)} deliverable(s))."
    )
    await self.session.log(f"verify_spec gate: {note}")
    return note

  async def snapshot_deliverables(self, paths: list[str]) -> list[str]:
    """Copies existing deliverables into `OPT_SNAPSHOT_DIR`.

    Args:
      paths: Absolute candidate deliverable paths.

    Returns:
      The paths that existed and were copied (the ones `restore_deliverables`
      can put back).
    """
    if not paths:
      return []
    quoted = " ".join(shlex.quote(p) for p in paths)
    snap = shlex.quote(OPT_SNAPSHOT_DIR)
    cmd = (
        f"rm -rf {snap} && mkdir -p {snap}\n"
        f"for p in {quoted}; do\n"
        f'  if [ -e "$p" ]; then cp -a --parents -- "$p" {snap}/ && echo "$p"; fi\n'
        "done\n"
    )
    try:
      res = await self.session.exec(cmd, 60)
    except Exception as exc:
      await self.session.log(f"optimization snapshot failed: {exc}")
      return []
    if res.get("exit_code") != 0:
      await self.session.log(
          f"optimization snapshot exited {res.get('exit_code')}: "
          f"{(res.get('output') or '')[:300]}"
      )
      return []
    return [
        line.strip()
        for line in (res.get("output") or "").splitlines()
        if line.strip() in paths
    ]

  async def restore_deliverables(self, paths: list[str]) -> bool:
    """Puts snapshotted deliverables back, overwriting the optimized ones."""
    if not paths:
      return False
    quoted = " ".join(shlex.quote(p) for p in paths)
    snap = OPT_SNAPSHOT_DIR
    cmd = (
        "set -e\n"
        f"for p in {quoted}; do\n"
        f'  src={shlex.quote(snap)}"$p"\n'
        '  if [ -d "$src" ]; then mkdir -p "$p" && cp -af "$src/." "$p/";\n'
        '  else mkdir -p "$(dirname "$p")" && cp -af -- "$src" "$p"; fi\n'
        "done\n"
    )
    try:
      res = await self.session.exec(cmd, 60)
    except Exception as exc:
      await self.session.log(f"optimization restore failed: {exc}")
      return False
    if res.get("exit_code") != 0:
      await self.session.log(
          f"optimization restore exited {res.get('exit_code')}: "
          f"{(res.get('output') or '')[:300]}"
      )
      return False
    return True

  async def read_objective_report(self) -> dict[str, Any] | None:
    """Reads and validates the worker's `objective.json`, if any."""
    try:
      res = await self.session.exec(
          f"cat {shlex.quote(OBJECTIVE_REPORT_PATH)} 2>/dev/null || true", 15
      )
    except Exception as exc:
      await self.session.log(f"objective report read failed: {exc}")
      return None
    return optimization.parse_objective_report(res.get("output") or "")

  async def read_metrics_file(self, path: str) -> dict[str, Any] | None:
    """Reads one JSON metrics object, or None when it is absent or invalid."""
    try:
      res = await self.session.exec(
          f"cat {shlex.quote(path)} 2>/dev/null || true", 15
      )
    except Exception as exc:
      await self.session.log(f"metrics read failed for {path}: {exc}")
      return None
    try:
      data = json.loads((res.get("output") or "").strip())
    except Exception:
      return None
    return data if isinstance(data, dict) else None

  async def finish_optimization(
      self, snapped: list[str], pre_summary: str, post_summary: str
  ) -> tuple[str, bool, str]:
    """Keeps the optimized design or restores the pre-optimization snapshot.

    The design is kept only when the deterministic gate still passes and the
    worker's report shows the objective improved. When the report names a
    `metric`, its values are re-read from the pre-optimization snapshot and the
    final metrics file instead of trusting the worker's numbers.

    Args:
      snapped: Paths returned by `snapshot_deliverables`.
      pre_summary: Worker summary from before the optimization round.
      post_summary: Worker summary from after it.

    Returns:
      `(summary, kept, reason)`. When the snapshot was restored, `summary` is
      the pre-optimization summary so it matches the files on disk.
    """
    _report_text, failures = await self.precheck_deliverables(
        "", f"{pre_summary}\n{post_summary}"
    )
    report = await self.read_objective_report()
    keep, reason = optimization.decide_keep(failures, report)
    if keep and report is not None:
      metrics_path = os.environ.get("VERIFY_METRICS_PATH", VERIFY_METRICS_DEFAULT)
      before_metrics, after_metrics = None, None
      if report.get("metric"):
        before_metrics = await self.read_metrics_file(
            os.path.join(OPT_SNAPSHOT_DIR, metrics_path.lstrip("/"))
        )
        after_metrics = await self.read_metrics_file(metrics_path)
      checked, note = optimization.verify_objective_report(
          report, before_metrics, after_metrics
      )
      await self.session.log(f"optimization objective check: {note}")
      if checked is None:
        keep, reason = False, note
      else:
        keep, reason = optimization.decide_keep(failures, checked)
    if keep:
      return post_summary, True, reason
    restored = await self.restore_deliverables(snapped)
    if not restored:
      reason += " (restore FAILED; files may be in the optimized state)"
    return pre_summary, False, reason

  async def run_parametric_model_solve(
      self,
      expected_baseline: float | None = None,
      direction: str = "min",
  ) -> dict[str, Any] | None:
    """Runs the pure-Python optimizer over PARAM_MODEL_PATH when present."""
    try:
      exists = await self.session.exec(
          f"test -f {shlex.quote(PARAM_MODEL_PATH)}", 10
      )
    except Exception:
      return None
    if exists.get("exit_code") != 0:
      return None
    script = optimization.build_model_solve_runner_script(
        PARAM_MODEL_PATH,
        VERIFY_SPEC_PATH,
        MODEL_SOLVE_RESULT_PATH,
        expected_baseline=expected_baseline,
        max_evals=MODEL_SOLVE_MAX_EVALS,
        direction=direction,
    )
    try:
      res = await self.session.exec(f"python3 -c {shlex.quote(script)}", 30)
    except Exception as exc:
      await self.session.log(f"parametric model solve failed: {exc}")
      return None
    if res.get("exit_code") != 0:
      out = (res.get("output") or "").strip()[:300]
      await self.session.log(
          f"parametric model solve exited {res.get('exit_code')}: {out}"
      )
      return None
    try:
      lines = (res.get("output") or "").strip().splitlines()
      return json.loads(lines[-1]) if lines else None
    except Exception as exc:
      await self.session.log(f"parametric model solve parse failed: {exc}")
      return None

  async def optimization_round(
      self,
      task: str,
      work_msgs: list[dict[str, Any]],
      summary: str,
      reserve_sec: float,
  ) -> str:
    """Spends spare time improving an already compliant design.

    Skips unless the task states an objective, the gate passes and enough time
    is left. The result is kept only if still compliant and measurably better;
    otherwise the pre-optimization deliverables are restored.

    Args:
      task: The task instruction.
      work_msgs: The worker conversation (extended in place).
      summary: The worker's current summary.
      reserve_sec: Seconds that must remain afterwards for the final gate.

    Returns:
      The summary matching the files left on disk.
    """
    objective = optimization.detect_objective(task)
    go, why = optimization.should_optimize(
        objective,
        self.session.time_left(),
        reserve_sec,
        OPT_MIN_SECONDS,
        OPTIMIZE_ROUND,
    )
    if not go:
      await self.session.log(f"optimization round skipped: {why}")
      return summary

    _report, failures = await self.precheck_deliverables("", summary)
    if failures:
      await self.session.log(
          "optimization round skipped: deliverables not yet compliant"
      )
      return summary

    metrics_path = os.environ.get("VERIFY_METRICS_PATH", VERIFY_METRICS_DEFAULT)
    paths = list(
        dict.fromkeys(
            extract_deliverable_paths(
                "",
                summary,
                self.session.workdir,
                roots=extract_task_workspace_dirs(self.session.instruction),
            )
            + self.spec_deliverables
            + [metrics_path]
        )
    )
    snapped = await self.snapshot_deliverables(paths)
    if not [p for p in snapped if p != metrics_path]:
      await self.session.log(
          "optimization round skipped: nothing could be snapshotted"
      )
      return summary
    try:
      await self.session.exec(
          f"rm -f {shlex.quote(OBJECTIVE_REPORT_PATH)} {shlex.quote(MODEL_SOLVE_RESULT_PATH)}",
          15,
      )
    except Exception:
      pass

    await self.session.log(f"optimization round: objective = {objective}")
    work_msgs.append({
        "role": "user",
        "content": optimization.OPTIMIZE_PROMPT.format(
            objective=objective,
            constraints_path=SPEC_CONSTRAINTS_PATH,
            metrics_path=metrics_path,
            verify_path=VERIFY_SPEC_PATH,
            report_path=OBJECTIVE_REPORT_PATH,
        ) + optimization.MODEL_SOLVE_HINT.format(model_path=PARAM_MODEL_PATH),
    })
    new_summary = (
        await self.run_loop(
            work_msgs,
            self.tools,
            reserve_sec,
            final=True,
            max_turns=OPT_MAX_TURNS,
        )
        or summary
    )
    current_report = await self.read_objective_report()
    solve_res = await self.run_parametric_model_solve(
        expected_baseline=(
            current_report["before"] if current_report else None
        ),
        direction=(
            current_report["direction"] if current_report else "min"
        ),
    )
    if solve_res is None and (
        current_report is None
        or not optimization.objective_improved(current_report)
    ):
      await self.session.log(
          "optimization round: nudging worker to write parametric model"
      )
      work_msgs.append({
          "role": "user",
          "content": optimization.MODEL_SOLVE_NUDGE_PROMPT.format(
              model_path=PARAM_MODEL_PATH,
              verify_path=VERIFY_SPEC_PATH,
          ),
      })
      new_summary = (
          await self.run_loop(
              work_msgs,
              self.tools,
              reserve_sec,
              final=True,
              max_turns=min(10, OPT_MAX_TURNS),
          )
          or new_summary
      )
      current_report = await self.read_objective_report()
      solve_res = await self.run_parametric_model_solve(
          expected_baseline=(
              current_report["before"] if current_report else None
          ),
          direction=(
              current_report["direction"] if current_report else "min"
          ),
      )
    if solve_res is not None:
      if not solve_res.get("sanity_ok"):
        await self.session.log(
            f"parametric model sanity checks failed: {solve_res.get('sanity_errors')}"
        )
      elif solve_res.get("improved") and solve_res.get("best_x") is not None:
        solve_dir = solve_res.get("direction", "min")
        should_apply = current_report is None or optimization.objective_improved({
            "direction": solve_dir,
            "before": current_report["after"],
            "after": solve_res["best_obj"],
        })
        if should_apply:
          await self.session.log(
              f"parametric model solve improved objective: "
              f"{solve_res['baseline_obj']:g} -> {solve_res['best_obj']:g} "
              f"({solve_res['feasible_evals']}/{solve_res['evals']} feasible)"
          )
          work_msgs.append({
              "role": "user",
              "content": optimization.MODEL_SOLVE_APPLY_PROMPT.format(
                  model_path=PARAM_MODEL_PATH,
                  evals=solve_res["evals"],
                  feasible_evals=solve_res["feasible_evals"],
                  baseline_obj=solve_res["baseline_obj"],
                  best_obj=solve_res["best_obj"],
                  best_x_json=json.dumps(solve_res["best_x"]),
                  metrics_path=metrics_path,
                  verify_path=VERIFY_SPEC_PATH,
                  report_path=OBJECTIVE_REPORT_PATH,
              ),
          })
          new_summary = (
              await self.run_loop(
                  work_msgs,
                  self.tools,
                  reserve_sec,
                  final=True,
                  max_turns=min(10, OPT_MAX_TURNS),
              )
              or new_summary
          )
    kept_summary, kept, reason = await self.finish_optimization(
        snapped, summary, new_summary
    )
    await self.session.log(
        f"optimization round {'KEPT' if kept else 'REVERTED'}: {reason}"
    )
    if not kept:
      work_msgs.append({
          "role": "user",
          "content": optimization.RESTORED_NOTE.format(reason=reason),
      })
    return kept_summary

  async def reinstall_verify_spec(self) -> bool:
    """Writes the frozen `/tmp/verify_spec.py` bytes back into the container.

    Used after the worker deletes or edits the script. The harness keeps the
    canonical bytes, so tampering is repaired rather than turned into an
    unfixable deliverable failure.

    Returns:
      True when the script compiled and was installed read-only.
    """
    if not self.verify_spec_bytes:
      return False
    encoded = base64.b64encode(self.verify_spec_bytes).decode("ascii")
    cmd = (
        "set -e\n"
        "chmod 0644 " + VERIFY_SPEC_PATH + " 2>/dev/null || true\n"
        "python3 - <<'PYEOF'\n"
        "import base64\n"
        f"open({VERIFY_SPEC_PATH!r}, 'wb').write(base64.b64decode('{encoded}'))\n"
        "PYEOF\n"
        f"python3 -m py_compile {VERIFY_SPEC_PATH}\n"
        f"chmod 0444 {VERIFY_SPEC_PATH}\n"
    )
    try:
      res = await self.session.exec(cmd, 20)
    except Exception as exc:
      await self.session.log(f"verify_spec install failed: {exc}")
      return False
    if res.get("exit_code") != 0:
      await self.session.log(
          "verify_spec install exited "
          f"{res.get('exit_code')}: {(res.get('output') or '')[:300]}"
      )
      return False
    return True

  async def run_verify_spec_gate(self) -> tuple[str, list[str]]:
    """Runs the frozen `/tmp/verify_spec.py` and reports metric failures.

    Integrity problems are repaired (the harness owns the canonical bytes) and
    then reported as a warning. Only constraint/metric failures are hard
    failures, because those describe a deliverable that does not meet the spec.
    """
    if not self.verify_spec_sha256:
      return "", []

    runner = (
        "python3 - <<'PYEOF'\n"
        "import hashlib, json, os, subprocess\n"
        f"p = {VERIFY_SPEC_PATH!r}\n"
        "if not os.path.isfile(p):\n"
        "  print(json.dumps({'status': 'MISSING'}))\n"
        "else:\n"
        "  digest = hashlib.sha256(open(p, 'rb').read()).hexdigest()\n"
        f"  if digest != {self.verify_spec_sha256!r}:\n"
        "    print(json.dumps({'status': 'TAMPERED', 'digest': digest}))\n"
        "  else:\n"
        "    r = subprocess.run(['python3', p], capture_output=True, text=True, timeout=60)\n"
        "    print(json.dumps({'status': 'RAN', 'rc': r.returncode, 'stdout': r.stdout, 'stderr': r.stderr}))\n"
        "PYEOF"
    )

    async def probe() -> dict[str, Any] | str:
      try:
        res = await self.session.exec(runner, 75)
      except Exception as exc:
        return f"Spec verification execution failed: {exc}"
      if res.get("exit_code") != 0:
        return (
            f"Spec verification runner exited {res.get('exit_code')}: "
            f"{(res.get('output') or '')[:300]}"
        )
      try:
        return json.loads((res.get("output") or "").strip().splitlines()[-1])
      except Exception as exc:
        return f"Spec verification output parse error: {exc}"

    payload = await probe()
    if isinstance(payload, str):
      await self.session.log(f"verify_spec gate warning: {payload}")
      return "", []

    status = payload.get("status")
    if status in ("MISSING", "TAMPERED"):
      repaired = await self.reinstall_verify_spec()
      if repaired:
        await self.session.log(
            f"verify_spec gate: repaired {status.lower()} script from frozen bytes"
        )
        payload = await probe()
        if isinstance(payload, str):
          await self.session.log(f"verify_spec gate warning: {payload}")
          return "", []
        status = payload.get("status")
      if status in ("MISSING", "TAMPERED"):
        note = (
            f"SPEC GATE SKIPPED: {VERIFY_SPEC_PATH} could not be restored "
            f"(status={status})."
        )
        await self.session.log(note)
        return note, []

    rc = payload.get("rc")
    stdout = (payload.get("stdout") or "").strip()
    stderr = (payload.get("stderr") or "").strip()
    if rc == 0:
      return (
          f"SPEC GATE PASSED (sha256={self.verify_spec_sha256[:12]}): {stdout}",
          [],
      )

    try:
      parsed = json.loads(stdout.splitlines()[-1]) if stdout else {}
    except Exception:
      parsed = {}
    failures = [str(e) for e in parsed.get("errors", []) if e]
    if not failures:
      # The frozen script crashed or was killed: a harness-side problem, not a
      # spec violation, so warn instead of blocking a correct deliverable.
      note = (
          f"SPEC GATE SKIPPED: script exited {rc} without constraint "
          f"failures: {(stdout or stderr)[:400]}"
      )
      await self.session.log(note)
      return note, []
    return "SPEC GATE FAILED:\n" + "\n".join(f"- {f}" for f in failures), failures

  async def run(self) -> str:
    """Runs the 3-stage plan, work, and verify-fix loop for the task.

    Returns:
      The final summary message produced by the worker.
    """
    mcp = await self.connect_mcp()
    total = self.session.time_left()

    def until(share: float) -> float:
      return 0.0 if total is None else max(0.0, total * share)

    def time_for(wrap_up: float) -> bool:
      left = self.session.time_left()
      return left is None or left - wrap_up >= MIN_STEP_SEC

    read_only = [
        t
        for t in self.tools
        if t["function"]["name"] in ("bash", "read_file", "view_image", "mcp_find")
    ]
    task = self.session.instruction
    minutes = int(total / 60) if total else "unlimited"
    env_info = await self.probe_environment()
    if env_info:
      await self.session.log(f"env: {env_info[:600]}")
    env_section = f"\n\n## Container Environment\n{env_info}" if env_info else ""

    inventory_info = await self.install_and_inventory()
    if inventory_info:
      await self.session.log(f"inventory: {inventory_info[:600]}")
    inv_section = (
        f"\n\n## File Inventory & Revision Flags\n{clip(inventory_info, 12000)}"
        if inventory_info
        else ""
    )

    # Stage 0: initial deterministic spec parse (0 LLM tokens)
    spec_note = ""
    if self.session.time_left() is None or self.session.time_left() >= 180:
      spec_note = await self.build_and_freeze_spec_suite(task, "")

    # Stage 1: Engineer / Build (single working context)
    worker_prompt = f"{task}{env_section}{inv_section}"
    if spec_note:
      worker_prompt = f"{worker_prompt}\n\n## Spec Script Note\n{spec_note}"
    if self.spec_prompt:
      worker_prompt = f"{worker_prompt}\n\n## Spec Constraints\n{self.spec_prompt}"
    work_msgs = [
        {
            "role": "system",
            "content": WORKER.format(
                workdir=self.session.workdir, mcp=mcp, minutes=minutes
            ),
        },
        {"role": "user", "content": worker_prompt},
    ]
    worker_margin = (
        min(FINISH_MARGIN_SEC, max(total, 0) / 4)
        if total is not None and total < 300
        else (until(CHECK_SHARE) if total is not None else FINISH_MARGIN_SEC)
    )
    _tok_before_work = self.prompt_tokens
    summary = await self.run_loop(work_msgs, self.tools, worker_margin, final=True)
    await self.session.log(
        f"[TOKENS:WORK] prompt_tokens_after={self.prompt_tokens}"
        f" delta={self.prompt_tokens - _tok_before_work}"
    )
    if self.model_down:
      await self.session.log(
          "run ends early: the model is unavailable after the build stage"
      )
      return summary

    # CI Gate: freeze spec_constraints.json written during Build before Verifier runs
    if self.session.time_left() is None or self.session.time_left() >= 120:
      await self.build_and_freeze_spec_suite(task, summary)

    # Stage 2: Independent Verification + Fix Loop
    _fix_round = 0
    for _ in range(MAX_FIX_ROUNDS):
      if self.model_down:
        break
      _fix_round += 1
      self.gap_ledger.begin_round(f"fix round {_fix_round}")
      verify_margin = until(CHECK_SHARE / 2)
      if not time_for(verify_margin):
        break
      precheck_report, precheck_failures = await self.precheck_deliverables(
          "", summary
      )
      self.gap_ledger.record("precheck", precheck_failures)
      await self.session.log(f"precheck: {precheck_report[:800]}")
      if precheck_failures:
        verdict = (
            "Deterministic CI gate failed:\n"
            + "\n".join(f"- {f}" for f in precheck_failures)
        )
        await self.session.log(
            f"verifier: skipped (CI gate found {len(precheck_failures)} failure(s))"
        )
      else:
        ledger_section = self.gap_ledger.format_for_prompt()
        review = (
            f"## Task\n{task}\n\n## The engineer's"
            f" summary\n{summary}\n\n## Deterministic CI Gate\n"
            f"{precheck_report}"
        )
        if ledger_section:
          review += f"\n\n{ledger_section}"
        verify_msgs = [
            {
                "role": "system",
                "content": VERIFIER.format(workdir=self.session.workdir, mcp=mcp),
            },
            {"role": "user", "content": review},
        ]
        _tok_before_verify = self.prompt_tokens
        verdict = await self.run_loop(
            verify_msgs, read_only, verify_margin, final=False
        )
        await self.session.log(
            f"[TOKENS:VERIFY:{_fix_round}] prompt_tokens_after={self.prompt_tokens}"
            f" delta={self.prompt_tokens - _tok_before_verify}"
        )
        await self.session.log(f"verifier: {verdict[:1000]}")
        if verdict.strip("*_. \r\n\t").upper() in ("", "PASS"):
          self.gap_ledger.record("verifier", [])
          break
        self.gap_ledger.record("verifier", parse_gap_lines(verdict))
      fix_margin = (
          min(FINISH_MARGIN_SEC, max(total, 0) / 4)
          if total is not None
          else FINISH_MARGIN_SEC
      )
      if not time_for(fix_margin):
        break
      ledger_section = self.gap_ledger.format_for_prompt()
      fix_prompt = (
          "An independent verifier checked your deliverables and found"
          f" these gaps:\n{verdict}\n\nFix every gap, re-verify the files,"
          " and reply with your updated summary."
      )
      if ledger_section:
        fix_prompt += (
            f"\n\n{ledger_section}\n\nRe-check every open and resolved ledger "
            "item before finishing; do not regress a resolved item."
        )
      work_msgs.append({
          "role": "user",
          "content": fix_prompt,
      })
      summary = (
          await self.run_loop(work_msgs, self.tools, fix_margin, final=True)
          or summary
      )
      if self.model_down:
        break
      if self.session.time_left() is None or self.session.time_left() >= 120:
        await self.build_and_freeze_spec_suite(task, summary, upgrade_only=True)

    # Optimization round: once compliant, use spare time to improve the stated
    # objective. Reverts itself if the gate fails or the objective did not
    # improve, and leaves time for the final gate below.
    summary = await self.optimization_round(
        task,
        work_msgs,
        summary,
        reserve_sec=FINISH_MARGIN_SEC + until(CHECK_SHARE / 4),
    ) if not self.model_down else summary

    # Final deterministic gate: run once even when the verify loop was skipped
    # for time, and once more after the last fix round.
    final_margin = until(CHECK_SHARE / 4)
    failures: list[str] = []
    if time_for(final_margin):
      report, failures = await self.precheck_deliverables("", summary)
      self.gap_ledger.record("final gate", failures)
      await self.session.log(f"final gate: {report[:800]}")
      if failures:
        fix_margin = (
            min(FINISH_MARGIN_SEC, max(total, 0) / 4)
            if total is not None
            else FINISH_MARGIN_SEC
        )
        if time_for(fix_margin):
          work_msgs.append({
              "role": "user",
              "content": (
                  "The final deterministic gate failed. Fix every item below,"
                  " re-run /tmp/verify_spec.py, and reply with your updated"
                  f" summary:\n" + "\n".join(f"- {f}" for f in failures)
              ),
          })
          summary = (
              await self.run_loop(work_msgs, self.tools, fix_margin, final=True)
              or summary
          )
          report, failures = await self.precheck_deliverables("", summary)
          self.gap_ledger.record("final gate", failures)
          await self.session.log(f"final gate after fix: {report[:800]}")
    await self.session.log(
        f"[TOKENS:TOTAL] final_prompt_tokens={self.prompt_tokens}"
    )
    await self.session.log(self.gap_ledger.summary_line())
    return append_unresolved_failures(
        summary or self.session.final_message, failures
    )

  async def run_loop(
      self,
      messages: list[dict[str, Any]],
      tools: list[dict[str, Any]],
      finish_margin: float,
      final: bool = True,
      max_turns: int | None = None,
  ) -> str:
    """Runs a tool-calling loop on `messages` until completion or `finish_margin`.

    Args:
      messages: Mutable conversation history list for this step.
      tools: OpenAI tool definitions available to this step.
      finish_margin: Remaining task seconds at which this step wraps up.
      final: Whether text replies update `session.final_message`.
      max_turns: Optional hard cap on model turns in this step.

    Returns:
      The final text response produced by this step.
    """
    self.messages = messages
    self.active_tools = tools
    self.finish_margin = finish_margin
    self.pending_images.clear()
    self.prompt_tokens = self.estimate_prompt_tokens()
    # head: the text of an answer cut off at the output limit
    nudges, head, turns = 0, "", 0
    while True:
      if self.model_down:
        return self.finish_offline(final)
      left = self.session.time_left()
      if left is not None and left < self.finish_margin:
        return await self.finish("Time is almost up for this step.", final=final)
      if max_turns is not None and turns >= max_turns:
        return await self.finish(
            f"Step turn limit ({max_turns}) reached.", final=final
        )
      turns += 1
      try:
        reply = await self.complete(head=head if final else None)
      except OutOfTime:
        return await self.finish(
            "Time is almost up, and the model is not answering.", final=final
        )
      # what it streamed is the answer if the summary call fails too
      except CutOff:
        return await self.finish("Time is almost up for this step.", final=final)
      except openai.APIError as exc:
        self.model_down = f"{type(exc).__name__}: {str(exc)[:300]}"
        await self.session.log(f"model endpoint unavailable: {self.model_down}")
        return self.finish_offline(final)
      arguments = [parse_arguments(call) for call in reply.calls.values()]
      if reply.text or reply.calls:
        # A turn with neither (its output went to hidden reasoning, or a content
        # filter stopped it) is not sent back: endpoints refuse an assistant
        # message with null content and no tool calls.
        self.messages.append(reply.message())
      text = visible(head + reply.text)
      # Text emitted alongside tool calls is progress narration, not the final
      # summary. If the run is cut off after such a turn, `finish()` falls back
      # to `final_message`; recording the narration here would send a fragment
      # such as "Now let's view M-101.png." to the grader.
      if final and text and not reply.calls:
        self.session.final_message = text
      if not reply.calls:
        if visible(reply.text) and reply.finish == "length":
          # cut off at the output limit: ask for the rest, and reset the
          # empty-turn count
          nudges, head = 0, head + reply.text
          self.messages.append({
              "role": "user",
              "content": (
                  f"Your reply was cut off at the {self.max_output}-token"
                  " output limit. Continue where it stopped, and put long"
                  " content in files with write_file rather than in a reply."
              ),
          })
          continue
        if visible(reply.text) or nudges >= 2:
          return text or (self.session.final_message if final else "")
        nudges += 1  # only consecutive empty turns end the run
        self.messages.append({
            "role": "user",
            "content": (
                "Continue the task; when it is done, answer with "
                "your summary of the deliverables."
                if final
                else "Continue and finish with your answer."
            ),
        })
        continue
      nudges, head = 0, ""
      for call, args in zip(reply.calls.values(), arguments):
        result = (
            await self.run_tool(call["name"], args)
            if isinstance(args, dict)
            else args
        )
        if reply.finish == "length" and isinstance(args, str):
          result += (
              f" Your reply hit the {self.max_output}-token output limit; write"
              " large files in parts."
          )
        self.messages.append(
            {"role": "tool", "tool_call_id": call["id"], "content": result}
        )
      left = self.session.time_left()
      if left is not None:
        step_left = max(0, int((left - self.finish_margin) // 60))
        note = f"\n[{step_left} minutes left for this step]"
        if isinstance(self.messages[-1]["content"], list):
          self.messages[-1]["content"].append({"type": "text", "text": note.strip()})
        else:
          self.messages[-1]["content"] += note
      if self.pending_images:
        img_parts: list[dict[str, Any]] = [
            {"type": "text", "text": "Attached image(s) from view_image:"}
        ]
        for img_path, mime, b64 in self.pending_images:
          img_parts.append({"type": "text", "text": f"Image: {img_path}"})
          img_parts.append(
              {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}}
          )
        self.messages.append({"role": "user", "content": img_parts})
        self.pending_images.clear()
      if self.prompt_tokens > self.compact_at():
        await self.compact()

  def finish_offline(self, final: bool = True) -> str:
    """Ends a step without another model call after the endpoint fails.

    Args:
      final: Whether the returned text becomes the run's final message.

    Returns:
      The run's final message, or a short note when none was recorded yet.
    """
    note = (
        "Stopped early: the model endpoint stopped answering "
        f"({self.model_down}). The files already written to disk are the "
        "final state of this run."
    )
    if not final:
      return note
    existing = (self.session.final_message or "").strip()
    if not existing:
      self.session.final_message = note
    elif "Stopped early" not in existing:
      self.session.final_message = f"{existing}\n\n{note}"
    return self.session.final_message

  async def finish(self, why: str, final: bool = True) -> str:
    """Prompts the model for a final summary without tools when time is up.

    Args:
      why: Reason string prepended to the wrap-up prompt.
      final: Whether to fall back to `self.session.final_message`.

    Returns:
      The final summary text, falling back to `self.session.final_message` if `final`.
    """
    self.messages.append({
        "role": "user",
        "content": (
            f"{why} Stop working now and answer with your final "
            "summary: what you delivered, where, and the key results."
            if final
            else f"{why} Stop working now and reply with your answer."
        ),
    })
    left = self.session.time_left()
    # the summary call gets taskbridge.time_share(left, 30) seconds, and at
    # least 5
    reserve = (
        0 if left is None else left - max(5, taskbridge.time_share(left, 30))
    )
    try:
      text = visible(
          (
              await self.complete(tool_choice="none", reserve=reserve, head="")
          ).text
      )
    except (CutOff, openai.OpenAIError, OutOfTime):
      text = ""
    return text or (self.session.final_message if final else "")

  async def connect_mcp(self) -> str:
    """Connects to the task's MCP servers and registers their tools.

    Exposes a small set of MCP tools directly as OpenAI functions; for larger
    tool sets, lists their names in the system prompt and exposes `mcp_find`
    and `mcp_call`.

    Returns:
      The system-prompt section describing the available MCP tools.
    """
    for spec in self.session.mcp_servers:
      server = MCPServer(self.session, spec)
      try:
        await server.start()
      except (taskbridge.TaskError, RuntimeError, ValueError) as exc:
        await self.session.log(f"MCP server {server.name} unavailable: {exc}")
        continue
      for t in server.tools:
        name = re.sub(r"[^A-Za-z0-9_-]", "_", f"{server.name}__{t['name']}")
        self.mcp[unique_name(name, self.mcp)] = (server, t)
      await self.session.log(
          f"MCP server {server.name}: {len(server.tools)} tools"
      )
    if not self.mcp:
      return ""
    functions = [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": (t.get("description") or t["name"])[:1024],
                "parameters": (
                    {
                        k: v
                        for k, v in (t.get("inputSchema") or {}).items()
                        if k != "$schema"
                    }
                    or {"type": "object", "properties": {}}
                ),
            },
        }
        for name, (_, t) in self.mcp.items()
    ]
    if (
        len(json.dumps(functions)) <= DIRECT_MCP_CHARS
        and len(self.tools) + len(functions) <= MAX_TOOLS
    ):
      self.tools += functions
      return MCP_DIRECT
    self.tools += MCP_TOOLS
    servers: dict[str, list[str]] = {}
    for name, (server, _) in self.mcp.items():
      servers.setdefault(server.name, []).append(name)
    return MCP_CATALOG.format(
        catalog="\n".join(
            f"{s}: {', '.join(names)}" for s, names in servers.items()
        )
    )

  def find_mcp(self, query: str) -> str:
    """Finds MCP tools matching `query` and formats their schemas.

    Returns as many matching tool schemas as fit within `TOOL_RESULT_CHARS`
    (always at least one, without truncating any individual schema).

    Args:
      query: Tool name or search keywords.

    Returns:
      Formatted descriptions and JSON parameter schemas of matching tools.
    """
    words = [w for w in re.split(r"[^a-z0-9]+", query.lower()) if w]

    def score(item):
      name, (_, t) = item
      text = f"{name} {t.get('description') or ''}".lower()
      return (
          (query == name) * 100
          + sum(w in name.lower() for w in words) * 3
          + sum(w in text for w in words)
      )

    best = [
        item
        for item in sorted(self.mcp.items(), key=score, reverse=True)[:8]
        if score(item) > 0
    ]
    if not best:
      return (
          f"no tool matches {query!r}; the names are listed in the system"
          " prompt"
      )
    found = [
        f"{name}: {(t.get('description') or '')[:400]}\nparameters:"
        f" {json.dumps(t.get('inputSchema') or {})}"
        for name, (_, t) in best
    ]
    while len(found) > 1 and len("\n\n".join(found)) > TOOL_RESULT_CHARS:
      found.pop()
    return "\n\n".join(found)

  async def complete(
      self,
      tool_choice: str = "auto",
      reserve: float | None = None,
      head: str | None = None,
  ) -> Reply:
    """Streams one model completion with retries and context-limit recovery.

    Stops streaming `reserve` seconds before the task deadline. Automatically
    adapts token limit parameters, shrinks output ceilings, or compacts the
    conversation when the endpoint reports a context-length error.

    Args:
      tool_choice: OpenAI `tool_choice` value (`"auto"` or `"none"`).
      reserve: Seconds before the task deadline at which to cut off the call.
      head: Prefix text from a prior length-truncated reply, if continuing.

    Returns:
      The completed `Reply` object.

    Raises:
      OutOfTime: If a transient error occurs and there is not enough time left
        to wait and retry.
      CutOff: If the response is still streaming when `reserve` is reached.
      openai.APIError: If a non-retryable API error occurs or retries are
        exhausted.
      StreamCut: If every stream, retries included, ends without a finish
        reason.
    """
    reserve = self.finish_margin if reserve is None else reserve
    waits = iter(RETRY_WAITS)
    while True:
      try:
        reply = await self.stream(self.messages, tool_choice, reserve, head)
        if reply.finish is None:
          calls_ok = bool(reply.calls) and all(
              not isinstance(parse_arguments(dict(c)), str)
              for c in reply.calls.values()
          )
          if calls_ok:
            reply.finish = "tool_calls"
          elif visible(reply.text):
            reply.finish = "stop"
          else:
            raise StreamCut("the stream ended without a finish reason")
        await self.record(reply)
        return reply
      except openai.APIStatusError as exc:
        if exc.status_code == 400 and await self.remedy(str(exc)):
          continue
        if not (exc.status_code in (408, 409, 429) or exc.status_code >= 500):
          raise
        failure = exc
      except StreamBadRequest as exc:
        if await self.remedy(str(exc)):
          continue
        raise
      # a connection error, a timeout, or a stream that errored or ended early
      except (openai.APIError, StreamCut) as exc:
        failure = exc
      wait = next(waits, None)
      if wait is None:
        raise failure
      left = self.session.time_left()
      if left is not None and left - wait < reserve:
        await self.session.log(
            f"model call failed ({str(failure)[:300]}); no time left to wait"
            f" {wait}s"
        )
        raise OutOfTime(str(failure)[:300]) from failure
      await self.session.log(
          f"model call failed ({str(failure)[:300]}); again in {wait}s"
      )
      await asyncio.sleep(wait)

  async def remedy(self, error: str) -> bool:
    """Adjusts request parameters for the next call after a bad request.

    Args:
      error: The error message returned by a 400 response or stream failure.

    Returns:
      True if the request parameters were adjusted and the call can be retried.
    """
    if CONTEXT_FULL.search(error):
      # The conversation does not fit. Try in this order:
      # 1. fewer output tokens, when the error shows that alone makes room
      #    (restored as the prompt shrinks);
      # 2. compact() what the model has already read;
      # 3. fewer output tokens anyway, when the error did not give the
      #    prompt's size;
      # 4. cut_unread(), the tool results the model has not read yet.
      sent, measured = self.max_output, self.learn_context(error)
      if (
          measured
          and self.room() >= MIN_OUTPUT
          and self.output_limit() < sent
      ):
        return True
      return bool(
          await self.compact(force=True)
          or (not measured and self.output_limit() < sent)
          or self.cut_unread()
      )
    return (
        self.use_responses(error)
        or self.use_max_tokens(error)
        or self.drop_effort(error)
        or self.shrink_output(error)
    )

  def use_responses(self, error: str) -> bool:
    """Switches to the Responses API if a Chat Completions 400 points there.

    Args:
      error: Error message string from a 400 `APIStatusError`.

    Returns:
      `True` if calls now go to the Responses API.
    """
    if self.responses or not RESPONSES_ONLY.search(error):
      return False
    self.responses = True
    return True

  def use_max_tokens(self, error: str) -> bool:
    """Switches to `max_tokens` if `error` rejects `max_completion_tokens`.

    Args:
      error: Error message string from a 400 `APIStatusError`.

    Returns:
      `True` if the token limit parameter was switched to `max_tokens`.
    """
    if (
        self.token_limit != "max_completion_tokens"
        or "max_completion_tokens" not in error
        or not UNSUPPORTED.search(error)
    ):
      return False
    self.token_limit = "max_tokens"
    return True

  def drop_effort(self, error: str) -> bool:
    """Stops sending `reasoning_effort` once an endpoint refuses it.

    A model without reasoning, or a server that does not know the parameter,
    answers `400` naming it (`reasoning.effort` on the Responses API).

    Args:
      error: Error message string from a 400 `APIStatusError`.

    Returns:
      `True` if `reasoning_effort` was being sent and is now dropped.
    """
    if not self.effort or not re.search(r"reasoning[._]effort", error):
      return False
    self.effort = {}
    return True

  def shrink_output(self, error: str) -> bool:
    """Lowers `output_ceiling` when `error` indicates a smaller output limit.

    Args:
      error: Error message string from a 400 `APIStatusError`.

    Returns:
      `True` if `output_ceiling` was reduced, else `False`.
    """
    if UNSUPPORTED.search(error):
      return False
    limit = re.search(r"(\d+)\s*\(exclusive\)", error)
    stated = re.search(
        r"at most (\d+)|(\d+), which is the maximum|maximum (?:allowed"
        r" )?(?:number of )?(?:output|"
        r"completion) tokens (?:is |of )?(\d+)",
        error,
        re.I,
    )
    if limit:
      new = int(limit.group(1)) - 1
    elif stated:
      new = int(next(g for g in stated.groups() if g))
    elif re.search(
        r"max_?(completion_)?tokens|maxOutputTokens|output tokens", error, re.I
    ):
      new = self.max_output // 2
    else:
      return False
    if new >= self.max_output or new < MIN_OUTPUT:
      return False
    self.output_ceiling = new
    return True

  def learn_context(self, error: str) -> bool:
    """Extracts context window and prompt token counts from `error`.

    Args:
      error: Error message string from a context-length `APIStatusError`.

    Returns:
      `True` if both `context_window` and `prompt_tokens` are now known.
    """
    window, prompt = WINDOW_RE.search(error), PROMPT_RE.search(error)
    if window:
      self.context_window = int(next(g for g in window.groups() if g))
    if prompt:
      self.prompt_tokens = int(next(g for g in prompt.groups() if g))
    return bool(prompt and self.context_window)

  def room(self) -> int | None:
    """Returns remaining output token capacity in the known context window.

    Returns:
      Available tokens beside the prompt, or `None` if the window size is
      unknown.
    """
    return (
        self.context_window - self.prompt_tokens - CONTEXT_MARGIN
        if self.context_window
        else None
    )

  def output_limit(self) -> int:
    """Computes the max output tokens to request on the next completion call.

    Returns:
      `output_ceiling`, clamped down to `room()` when known (never below
      `MIN_OUTPUT`).
    """
    room = self.room()
    return (
        self.output_ceiling
        if room is None
        else max(MIN_OUTPUT, min(self.output_ceiling, room))
    )

  def compact_at(self) -> int:
    """Returns the prompt token threshold at which to trigger compaction.

    Returns:
      `COMPACT_AT_TOKENS`, or a lower threshold when the known context window
      requires more room for output.
    """
    if not self.context_window:
      return COMPACT_AT_TOKENS
    room = min(self.output_ceiling, self.context_window // 2)
    return max(
        self.context_window // 4,
        min(COMPACT_AT_TOKENS, self.context_window - room - CONTEXT_MARGIN),
    )

  def estimate_prompt_tokens(self) -> int:
    """Estimates prompt token count at four JSON characters per token.

    Skips `output_items`, which repeat a Responses API turn's text and calls
    plus encrypted reasoning whose length does not track its token count.
    Counts `image_url` blocks as ~1024 tokens instead of raw base64 length.

    Returns:
      Estimated number of tokens in `self.messages`.
    """
    chars = 0
    image_tokens = 0
    for m in self.messages:
      content = m.get("content")
      if isinstance(content, list):
        rest = {k: v for k, v in m.items() if k not in ("output_items", "content")}
        chars += len(json.dumps(rest))
        for part in content:
          if isinstance(part, dict) and part.get("type") == "image_url":
            image_tokens += 1024
          else:
            chars += len(json.dumps(part))
      else:
        chars += len(
            json.dumps({k: v for k, v in m.items() if k != "output_items"})
        )
    return chars // 4 + image_tokens

  async def stream(
      self,
      messages: list[dict[str, Any]],
      tool_choice: str,
      reserve: float,
      head: str | None = None,
  ) -> Reply:
    """Streams a single chat completion call up to `reserve` seconds before end.

    If `head` is provided and the stream is cut off or cancelled, updates
    `self.session.final_message` with `visible(head + reply.text)`.

    Args:
      messages: Conversation message list to send.
      tool_choice: OpenAI `tool_choice` setting (`"auto"` or `"none"`).
      reserve: Seconds to hold back before the session deadline.
      head: Prefix text from an earlier truncated response, or `None`.

    Returns:
      The accumulated `Reply` instance.

    Raises:
      CutOff: If the stream times out at `left - reserve`.
      asyncio.CancelledError: If the task is cancelled during streaming.
    """
    left = self.session.time_left()
    self.max_output = self.output_limit()
    reply = Reply()

    async def read():
      if self.responses:
        await self.respond(reply, messages, tool_choice)
        return
      try:
        stream = await asyncio.wait_for(
            client.chat.completions.create(
                model=MODEL,
                messages=marked(messages),
                tools=self.active_tools or self.tools,
                tool_choice=tool_choice,
                stream=True,
                stream_options={"include_usage": True},
                **self.effort,
                **{self.token_limit: self.max_output},
            ),
            timeout=CHUNK_IDLE_SEC,
        )
      except asyncio.TimeoutError:
        raise StreamCut(
            f"model stream did not start within {CHUNK_IDLE_SEC:.0f}s"
        ) from None
      stream_iter = stream.__aiter__()
      while True:
        try:
          chunk = await asyncio.wait_for(
              stream_iter.__anext__(), timeout=CHUNK_IDLE_SEC
          )
        except StopAsyncIteration:
          break
        except asyncio.TimeoutError:
          raise StreamCut(
              f"model stream stalled (no chunk for {CHUNK_IDLE_SEC:.0f}s)"
          ) from None
        reply.usage = chunk.usage or reply.usage
        if not chunk.choices:
          continue
        delta = chunk.choices[0].delta
        reply.finish = chunk.choices[0].finish_reason or reply.finish
        reply.text += delta.content or ""
        reply.reasoning += (
            getattr(delta, "reasoning_content", None)
            or getattr(delta, "reasoning", None)
            or ""
        )
        reply.extra = merged(reply.extra, extra_fields(delta, DELTA_FIELDS))
        for part in delta.tool_calls or []:
          reply.add_call(part)

    try:
      await asyncio.wait_for(read(), None if left is None else left - reserve)
    except (asyncio.TimeoutError, asyncio.CancelledError) as exc:
      if head is not None:
        self.session.final_message = (
            visible(head + reply.text) or self.session.final_message
        )
      if isinstance(exc, asyncio.CancelledError):
        raise
      raise CutOff() from None
    except openai.APIError as exc:
      # the SDK raises an error sent inside a chat stream as an APIError
      said = {
          "message": getattr(exc, "message", None) or str(exc),
          "type": getattr(exc, "type", None),
          "code": getattr(exc, "code", None),
      }
      if isinstance(exc, openai.APIStatusError) or isinstance(
          stream_error(said), StreamCut
      ):
        raise
      raise StreamBadRequest(said["message"]) from exc
    for n, call in reply.calls.items():
      call["id"] = call["id"] or f"call_{n}_{len(self.messages)}"
      # some open models leak chat-template tokens into it
      call["name"] = call["name"].split("<|")[0].strip()
    return reply

  async def respond(
      self, reply: Reply, messages: list[dict[str, Any]], tool_choice: str
  ) -> None:
    """Streams a single Responses API call into `reply`.

    Keeps the conversation in Chat Completions format and converts it on each
    call via `response_input`. Because `store=False`, each response's output
    items (including encrypted reasoning) are saved and echoed back on
    subsequent turns. If the stream ends before `response.completed` or
    `response.incomplete`, `reply.finish` remains `None` so the call is retried.

    Args:
      reply: The `Reply` to populate as events arrive.
      messages: Conversation message list to send.
      tool_choice: `"auto"` or `"none"`.

    Raises:
      StreamCut: If the stream reports a transient error.
      StreamBadRequest: If the stream reports a non-retryable bad request.
    """
    effort = self.effort.get("reasoning_effort")
    stream = await client.responses.create(
        model=MODEL,
        input=response_input(messages),
        tools=[
            {"type": "function", **t["function"], "strict": False}
            for t in (self.active_tools or self.tools)
        ],
        tool_choice=tool_choice,
        stream=True,
        store=False,
        include=["reasoning.encrypted_content"],
        max_output_tokens=self.max_output,
        **({"reasoning": {"effort": effort}} if effort else {}),
    )
    async for event in stream:
      kind = getattr(event, "type", "")
      if kind == "response.output_text.delta":
        reply.text += event.delta or ""
      elif kind in ("error", "response.failed"):
        raise stream_error(
            getattr(getattr(event, "response", None), "error", None) or event
        )
      elif kind in ("response.completed", "response.incomplete"):
        done = event.response
        items = [i.model_dump(exclude_none=True) for i in done.output or []]
        reply.extra = {"output_items": items}
        reply.text = "".join(
            part.get("text", "")
            for item in items
            if item.get("type") == "message"
            for part in item.get("content") or []
            if part.get("type") == "output_text"
        )
        for item in items:
          if item.get("type") == "function_call":
            reply.calls[len(reply.calls)] = {
                "id": item.get("call_id") or "",
                "name": item.get("name") or "",
                "arguments": item.get("arguments") or "",
                "extra": {},
                "function_extra": {},
            }
        reply.usage = chat_usage(done.usage)
        reason = getattr(done.incomplete_details, "reason", None)
        if kind == "response.completed":
          reply.finish = "tool_calls" if reply.calls else "stop"
        else:
          reply.finish = reason if reason == "content_filter" else "length"

  async def record(self, reply: Reply) -> None:
    """Updates `prompt_tokens` from `reply` and reports token usage.

    Args:
      reply: Completed `Reply` from `stream()`.
    """
    if reply.usage is None:
      self.prompt_tokens = self.estimate_prompt_tokens()
      return
    self.prompt_tokens = reply.usage.prompt_tokens or 0
    await self.report(reply)

  async def report(self, reply: Reply) -> None:
    """Reports token usage from `reply` to the evaluator session if present.

    Args:
      reply: Completed `Reply` whose `usage` should be reported.
    """
    usage = reply.usage
    if usage is None:
      return
    cached = (
        getattr(
            getattr(usage, "prompt_tokens_details", None), "cached_tokens", 0
        )
        or 0
    )
    await self.session.usage(
        MODEL, usage.prompt_tokens or 0, usage.completion_tokens or 0, cached
    )

  async def run_tool(self, name: str, args: dict[str, Any]) -> str:
    """Dispatches a tool call by `name` and returns its clipped text output.

    Args:
      name: Tool function name (`bash`, `read_file`, `write_file`, `edit_file`,
        `mcp_find`, `mcp_call`, or a direct MCP tool name).
      args: Parsed tool arguments dictionary.

    Returns:
      The tool output or error string.
    """
    await self.session.log(f"{name} {json.dumps(args)[:400]}")
    try:
      if name == "mcp_call":
        name, args = str(args.get("tool", "")), args.get("arguments") or {}
        args = json.loads(args) if isinstance(args, str) else args
        if name not in self.mcp:
          return f"error: no tool named {name!r}; use mcp_find"
      if name in self.mcp:
        server, t = self.mcp[name]
        return clip(await server.call(t["name"], args))
      if name == "mcp_find":
        return self.find_mcp(str(args.get("query", "")))
      handler = {
          "bash": self.bash,
          "read_file": self.read_file,
          "view_image": self.view_image,
          "write_file": self.write_file,
          "edit_file": self.edit_file,
      }.get(name)
      return (
          clip(await handler(**args))
          if handler
          else f"error: there is no tool named {name}"
      )
    except taskbridge.TaskError as exc:
      return f"error: {exc}"
    except (
        AttributeError,
        KeyError,
        TypeError,
        ValueError,
        RuntimeError,
    ) as exc:
      return f"error: {type(exc).__name__}: {exc}"

  def path(self, path: str) -> str:
    """Resolves `path` relative to `self.session.workdir` if not absolute.

    Args:
      path: Absolute or workdir-relative file path.

    Returns:
      The resolved container path string.
    """
    return (
        path
        if path.startswith("/")
        else posixpath.join(self.session.workdir, path)
    )

  async def bash(self, command: str, timeout_sec: int = 120) -> str:
    """Executes `command` with bash in the task container.

    Args:
      command: Shell command string to run.
      timeout_sec: Timeout in seconds, cut to end before the time kept for the
        final summary.

    Returns:
      Formatted exit code and command output string.
    """
    cap = int(self.session.limits.get("exec_timeout_sec") or 600)
    left = self.session.time_left()
    if left is not None:
      cap = min(cap, max(1, int(left - self.finish_margin)))
    result = await self.session.exec(
        command, taskbridge.positive_int(timeout_sec, 120, cap)
    )
    note = " (timed out)" if result.get("timed_out") else ""
    return (
        "exit code"
        f" {result['exit_code']}{note}\n{result['output'] or '(no output)'}"
    )

  async def read_file(self, path: str) -> str:
    """Reads a UTF-8 text file from `path` in the task container.

    Args:
      path: File path inside the task container.

    Returns:
      Decoded file contents, or a notice if the file is binary, an image, or empty.
    """
    data = await self.session.read_file(self.path(path))
    lower = path.lower()
    if lower.endswith((".png", ".jpg", ".jpeg", ".webp", ".gif")):
      return (
          f"{path} is an image file ({len(data)} bytes); call"
          f" view_image(path={path!r}) to inspect it visually."
      )
    if b"\0" in data[:8192]:
      return (
          f"{path} is a binary file ({len(data)} bytes); inspect it with bash"
          " (python3, unzip -l, ...)"
      )
    return data.decode("utf-8", "replace") or "(empty file)"

  async def view_image(self, path: str) -> str:
    """Queues an image file from the task container for visual inspection.

    Args:
      path: Image file path inside the task container.

    Returns:
      A status string confirming the image was queued or explaining why not.
    """
    ext_mime = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
        ".gif": "image/gif",
    }
    lower = path.lower()
    mime = next((m for ext, m in ext_mime.items() if lower.endswith(ext)), None)
    if mime is None:
      return (
          f"error: {path} does not have a supported image extension"
          " (.png, .jpg, .jpeg, .webp, .gif)"
      )
    data = await self.session.read_file(self.path(path))
    if not data:
      return f"error: {path} is empty"
    max_bytes = 6 * 1024 * 1024
    if len(data) > max_bytes:
      return (
          f"error: {path} is {len(data)} bytes (limit {max_bytes} bytes); crop"
          " or downscale it first with python3"
      )
    b64 = base64.b64encode(data).decode("ascii")
    self.pending_images.append((path, mime, b64))
    return f"Loaded {path} ({len(data)} bytes, {mime}) for visual inspection."

  async def write_file(
      self, path: str, content: str, append: bool = False
  ) -> str:
    """Writes or appends `content` to `path` in the task container.

    Args:
      path: Destination file path inside the task container.
      content: Text content to write.
      append: Whether to append to the file instead of overwriting.

    Returns:
      Confirmation string with the resulting file size in bytes.
    """
    size = await self.session.write_file(
        self.path(path), content, append=bool(append)
    )
    return f"{path} now holds {size} bytes"

  async def edit_file(
      self, path: str, old_text: str, new_text: str, replace_all: bool = False
  ) -> str:
    """Replaces `old_text` with `new_text` in `path` inside the task container.

    Args:
      path: Target file path inside the task container.
      old_text: Substring to search for.
      new_text: Replacement string.
      replace_all: Whether to replace all occurrences instead of requiring one.

    Returns:
      Confirmation string or an error message if `old_text` is missing or
      ambiguous.
    """
    text = (await self.session.read_file(self.path(path))).decode("utf-8")
    count = text.count(old_text) if old_text else 0
    if count == 0:
      return f"error: old_text was not found in {path}"
    if count > 1 and not replace_all:
      return (
          f"error: old_text occurs {count} times in {path}; add context to make"
          " it unique, or set replace_all"
      )
    await self.session.write_file(
        self.path(path),
        text.replace(old_text, new_text, -1 if replace_all else 1),
    )
    return f"replaced {count if replace_all else 1} occurrence(s) in {path}"

  def unread(self) -> list[dict[str, Any]]:
    """Returns tool result messages appended after the last assistant turn.

    Returns:
      List of unread `"tool"` role message dictionaries.
    """
    last = max(
        (n for n, m in enumerate(self.messages) if m["role"] == "assistant"),
        default=0,
    )
    return [m for m in self.messages[last:] if m["role"] == "tool"]

  async def compact(self, force: bool = False) -> bool:
    """Compacts conversation history without modifying unread tool results.

    First truncates older read tool outputs (keeping `KEEP_RECENT_RESULTS`
    unless `force` is `True`). If that is insufficient, summarizes older turns
    via a model call. Claude's thinking blocks stay on the kept turns: a block's
    signature does not depend on the turns before it, and Claude refuses a tool
    loop whose newest turn lost its block.

    Args:
      force: Whether compaction was triggered by a context-full error.

    Returns:
      `True` if any tool results were truncated or turns were summarized.
    """
    unread = {id(m) for m in self.unread()}
    # Drop old base64 image payloads first (keep at most the newest 2 image turns)
    img_msgs = [
        (n, m)
        for n, m in enumerate(self.messages)
        if isinstance(m.get("content"), list)
        and any(
            isinstance(p, dict) and p.get("type") == "image_url"
            for p in m["content"]
        )
    ]
    img_cuts = 0
    for _, m in img_msgs if force else img_msgs[:-2]:
      labels = [
          p.get("text", "")
          for p in m["content"]
          if isinstance(p, dict) and p.get("type") == "text"
      ]
      m["content"] = (
          "[previous image(s) removed to save context: "
          + "; ".join(labels)
          + "]"
      )
      img_cuts += 1
    if img_cuts:
      await self.session.log(f"context: pruned {img_cuts} old image turn(s)")
    results = [
        (n, m) for n, m in enumerate(self.messages) if m["role"] == "tool"
    ]
    # with `force`, the endpoint's own count of the prompt wins when it is
    # larger: the estimate can run low
    cuts, size = [], max(
        self.estimate_prompt_tokens(), self.prompt_tokens if force else 0
    )
    for n, m in results if force else results[:-KEEP_RECENT_RESULTS]:
      if force and self.context_window and size <= self.compact_at():
        break
      if len(m["content"]) > 600 and id(m) not in unread:
        size -= (len(m["content"]) - 400) // 4
        m["content"] = (
            m["content"][:400]
            + "\n[... removed to save context; run the tool again if needed"
            " ...]"
        )
        cuts.append(n)
    if cuts:
      await self.session.log(f"context: cut {len(cuts)} old tool results")
      self.prompt_tokens = self.estimate_prompt_tokens()
      if (
          not force
          or not self.context_window
          or self.prompt_tokens <= self.compact_at()
      ):
        return True
    cut = len(self.messages) - 6
    # the kept turns must not start with tool results whose call was replaced by
    # the notes
    while cut > 3 and self.messages[cut]["role"] == "tool":
      cut -= 1
    if cut < 10:  # too few turns to be worth a notes call
      return bool(cuts)
    text = ""
    try:
      notes = await self.stream(
          self.messages[:cut] + [{"role": "user", "content": SUMMARY_PROMPT}],
          "none",
          self.finish_margin,
      )
      await self.report(notes)
      if notes.finish is not None:
        text = visible(notes.text)
        if text and notes.finish == "length":
          text += "\n[the notes were cut off at the output limit]"
      else:
        await self.session.log(
            "context: the notes were cut short; falling back to window drop"
        )
    except (openai.APIError, StreamCut, asyncio.TimeoutError) as exc:
      await self.session.log(
          f"context: notes failed ({str(exc)[:200] or 'out of time'});"
          " falling back to window drop"
      )
    if not text:
      await self.session.log(
          f"context: notes empty; dropping {cut - 2} oldest messages"
      )
      summary_msg = (
          "[Earlier turns were removed to save context. Re-read files or"
          " re-run checks if you need prior details.]"
      )
    else:
      summary_msg = (
          "Your notes on the work so far (earlier "
          "turns were removed to save context):\n"
          + text
      )
    self.messages = (
        self.messages[:2]
        + [{"role": "user", "content": summary_msg}]
        + self.messages[cut:]
    )
    if text:
      await self.session.log(f"context: replaced {cut - 2} messages with notes")
    self.prompt_tokens = self.estimate_prompt_tokens()
    return True

  def cut_unread(self) -> bool:
    """Truncates unread tool results as a last resort when context is full.

    Clips each unread tool output exceeding `2 * UNREAD_KEEP` to an equal share
    of the remaining context window (or halves it when the window size is
    unknown).

    Returns:
      `True` if at least one unread tool result was shortened, else `False`.
    """
    unread = [m for m in self.unread() if len(m["content"]) > 2 * UNREAD_KEEP]
    if not unread:
      return False
    share = None
    if self.context_window:
      rest = (
          self.estimate_prompt_tokens()
          - sum(len(m["content"]) for m in unread) // 4
      )
      share = (self.compact_at() - rest) * 4 // len(unread)
    for m in unread:
      size = len(m["content"])
      # a share within 100 characters of the size would barely shrink it
      keep = size // 2 if share is None or share >= size - 100 else share
      m["content"] = clip(m["content"], max(UNREAD_KEEP, keep))
    self.prompt_tokens = self.estimate_prompt_tokens()
    return True


async def solve(session: taskbridge.Session) -> str:
  """Runs `Agent` on `session` and returns the final answer.

  Args:
    session: Active task session.

  Returns:
    The final summary string returned by the agent.
  """
  print(
      f"task: workdir {session.workdir}, model {MODEL},"
      f" {len(session.mcp_servers)} MCP server(s)",
      file=sys.stderr,
  )
  return await Agent(session).run()


if __name__ == "__main__":
  taskbridge.run(solve)
