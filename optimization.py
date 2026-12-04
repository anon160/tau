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

"""Pure helpers for the post-compliance optimization round.

Design tasks are scored on constraint compliance and on how close the design
gets to the best achievable value of a stated objective (for example installed
cost). A compliant but un-optimized design earns no objective credit, so after
the deterministic gate passes the harness spends spare time improving the
design, and keeps the result only if it is still compliant and measurably
better. Everything here is free of I/O so it can be unit-tested directly.
"""

from __future__ import annotations

import json
import math
import re
from typing import Any

# Phrases that state a goal to optimize. A bare "minimum" is deliberately not
# here: "minimum 2 in clearance" is a limit, not an objective.
_OBJECTIVE_RE = re.compile(
    r"\b(?:"
    r"minimi[sz](?:e|es|ed|ing|ation)"
    r"|maximi[sz](?:e|es|ed|ing|ation)"
    r"|optimi[sz](?:e|es|ed|ing|ation)"
    r"|cheapest|least[- ]cost|minimum[- ]cost|lowest[- ](?:total[- ]|installed[- ]|"
    r"life[- ]?cycle[- ]|capital[- ]|first[- ])?cost"
    r"|most (?:economical|cost[- ]effective|efficient)"
    r"|least (?:expensive|costly)"
    r"|shortest (?:route|path|length|total)"
    r"|life[- ]?cycle cost|LCC"
    r"|as (?:cheap|short|small|light|efficient) as (?:possible|practical)"
    r")\b",
    re.IGNORECASE,
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")

_DIRECTION_ALIASES = {
    "min": "min", "minimize": "min", "minimise": "min", "minimum": "min",
    "lower": "min", "lowest": "min", "decrease": "min",
    "max": "max", "maximize": "max", "maximise": "max", "maximum": "max",
    "higher": "max", "highest": "max", "increase": "max",
}


def detect_objective(text: str) -> str:
  """Returns the sentence that states an optimization goal, or "".

  Args:
    text: The task instruction.

  Returns:
    The first sentence containing an objective phrase (trimmed to 400
    characters), or an empty string when the task states no objective, in which
    case the optimization round is skipped.
  """
  for sentence in _SENTENCE_SPLIT_RE.split(text or ""):
    if _OBJECTIVE_RE.search(sentence):
      return sentence.strip()[:400]
  return ""


def _finite_number(value: Any) -> float | None:
  if isinstance(value, bool) or value is None:
    return None
  try:
    number = float(value)
  except (TypeError, ValueError):
    return None
  return number if math.isfinite(number) else None


def parse_objective_report(raw: str) -> dict[str, Any] | None:
  """Parses the worker's `objective.json`.

  Expected shape: `{"direction": "min"|"max", "before": n, "after": n}` with
  optional `unit`, `bound` and `description`.

  Returns:
    A normalized dict with `direction` (`min` or `max`) and float `before` and
    `after`, or None when the report is missing or unusable.
  """
  text = (raw or "").strip()
  fenced = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, re.S | re.I)
  if fenced:
    text = fenced.group(1)
  try:
    data = json.loads(text)
  except (ValueError, TypeError):
    return None
  if not isinstance(data, dict):
    return None
  direction = _DIRECTION_ALIASES.get(str(data.get("direction") or "").strip().lower())
  before = _finite_number(data.get("before"))
  after = _finite_number(data.get("after"))
  if direction is None or before is None or after is None:
    return None
  return {
      "direction": direction,
      "before": before,
      "after": after,
      "unit": str(data.get("unit") or ""),
      "bound": _finite_number(data.get("bound")),
      "description": str(data.get("description") or ""),
  }


def objective_improved(report: dict[str, Any], rel_tol: float = 1e-6) -> bool:
  """True when `after` beats `before` in the report's direction.

  A change smaller than `rel_tol` (relative to `before`) counts as no change, so
  rounding noise never justifies keeping a modified design.
  """
  before, after = report["before"], report["after"]
  tol = rel_tol * max(abs(before), 1e-12)
  if report["direction"] == "min":
    return after < before - tol
  return after > before + tol


def decide_keep(
    gate_failures: list[str], report: dict[str, Any] | None
) -> tuple[bool, str]:
  """Decides whether to keep the optimized design or restore the snapshot.

  Keeping needs both a clean compliance gate and a reported improvement. A
  missing or unusable report restores the snapshot: an unmeasured change is
  more likely to be a regression than a gain.

  Returns:
    `(keep, reason)`.
  """
  if gate_failures:
    return False, (
        f"compliance gate failed after optimization ({len(gate_failures)} "
        f"failure(s)): {gate_failures[0][:200]}"
    )
  if report is None:
    return False, "no usable objective report was written"
  if not objective_improved(report):
    return False, (
        f"objective did not improve ({report['direction']}: "
        f"{report['before']:g} -> {report['after']:g})"
    )
  return True, (
      f"objective improved ({report['direction']}: "
      f"{report['before']:g} -> {report['after']:g}"
      f"{' ' + report['unit'] if report['unit'] else ''})"
  )


def should_optimize(
    objective: str,
    time_left: float | None,
    reserve_sec: float,
    min_work_sec: float,
    enabled: bool = True,
) -> tuple[bool, str]:
  """Decides whether the optimization round should start.

  Args:
    objective: Result of `detect_objective` for the task.
    time_left: Seconds left in the task, or None when unlimited.
    reserve_sec: Time that must remain afterwards for the final gate.
    min_work_sec: Least useful working time for the round.
    enabled: Master switch.

  Returns:
    `(run, reason)`; `reason` explains a skip.
  """
  if not enabled:
    return False, "optimization round disabled"
  if not objective:
    return False, "task states no optimization objective"
  if time_left is not None and time_left - reserve_sec < min_work_sec:
    return False, (
        f"not enough time ({time_left:.0f}s left, need "
        f"{reserve_sec + min_work_sec:.0f}s)"
    )
  return True, ""


OPTIMIZE_PROMPT = """The deliverables now pass the deterministic gate. A compliant design alone earns little credit: \
the design is also scored on how far it gets toward the best achievable value of the task's objective, measured \
against a naive compliant design.

Objective stated in the task: {objective}

Improve the design toward that objective without giving up any requirement:
1. Compute the objective for the current design in Python and keep that number as the "before" value.
2. Estimate a bound on what any compliant design could reach (for example, optimise each element on its own while \
ignoring the constraints that couple them). The gap to that bound tells you how much is left to gain; stop when it is \
small.
3. Change the design in small steps (cheaper compliant options, shorter routes, lighter or fewer members, ...). Use \
only options the project documents allow, and keep every governing code limit, safety margin, addendum and explicit \
task requirement intact. Never relax a constraint and never edit `{constraints_path}`.
4. After each change, regenerate every affected deliverable and `{metrics_path}` from the same code, then run \
`python3 {verify_path}`. Keep a change only if the gate passes and the objective improves; otherwise undo it.
5. Keep all deliverables consistent with each other: schedules, workbook, memo and drawings must show the same final \
design and numbers.
6. When finished, write `{report_path}` as JSON: \
{{"direction": "min" or "max", "before": <number>, "after": <number>, "unit": "<unit>", "bound": <number or null>, \
"description": "<what the number measures>"}}. "after" must be recomputed from the final files, not estimated.

If you cannot find a better compliant design, say so and leave the files unchanged. The harness kept a copy of the \
deliverables from before this step and restores it if the gate fails or the objective did not improve. Reply with a \
short summary of the final design and the before and after values."""

RESTORED_NOTE = """The harness restored your deliverables to their pre-optimization state: {reason}. The files on disk \
are the compliant design from before the optimization step. Continue from that state and do not repeat the \
optimization."""
