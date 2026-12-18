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

"""Structured spec-constraint parsing, Pint unit normalization, and test generation.

The planner writes `/tmp/spec_constraints.json`; this module validates it,
normalizes thresholds with Pint, and generates a self-contained
`/tmp/verify_spec.py` that the task container can run without Pint. The
generated script compares `/tmp/deliverable_metrics.json` (written by the
worker) against the constraints.

Pint is optional at import time: without it the module degrades to exact-unit
comparisons instead of crashing the harness.
"""

from __future__ import annotations

import ast
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
import re
from typing import Any
import unicodedata

try:  # Pint is installed by requirements.txt; degrade rather than crash.
  import pint

  UREG: Any = pint.UnitRegistry()
  PINT_AVAILABLE = True
except Exception:  # pragma: no cover - exercised only on a broken install
  pint = None
  UREG = None
  PINT_AVAILABLE = False

if UREG is not None:
  # Define common physical-engineering units/aliases not always built in.
  for _defn in (
      "psf = lbf / foot**2",
      "ksi = 1000 * lbf / inch**2",
      "klf = 1000 * lbf / foot",
      "plf = lbf / foot",
      "gpm = gallon / minute",
      "cfm = foot**3 / minute",
      "fps = foot / second",
      "dB = 1 * dimensionless",
      "dBA = 1 * dimensionless",
  ):
    try:
      UREG.define(_defn)
    except Exception:
      pass

# Lowercase spellings -> Pint-parseable canonical unit strings. Pint is
# case-sensitive, so this table is what makes "KPA", "PSI" and "GPM" work.
UNIT_ALIASES: dict[str, str] = {
    "%": "percent",
    "pct": "percent",
    "percent": "percent",
    "dimensionless": "dimensionless",
    "m": "m",
    "mm": "mm",
    "cm": "cm",
    "km": "km",
    "in": "inch",
    "in.": "inch",
    "ft": "foot",
    "ft.": "foot",
    "yd": "yard",
    "cy": "yard**3",
    "cu yd": "yard**3",
    "sq ft": "foot**2",
    "sf": "foot**2",
    "sq in": "inch**2",
    "m2": "m**2",
    "m3": "m**3",
    "l": "liter",
    "gal": "gallon",
    "gal/min": "gpm",
    "gpm": "gpm",
    "ft3/min": "cfm",
    "cfm": "cfm",
    "ft/s": "fps",
    "fps": "fps",
    "m/s": "m/s",
    "m3/s": "m**3/s",
    "km/h": "kilometer/hour",
    "kph": "kilometer/hour",
    "mph": "mile/hour",
    "pa": "Pa",
    "kpa": "kPa",
    "mpa": "MPa",
    "gpa": "GPa",
    "psf": "psf",
    "psi": "psi",
    "ksi": "ksi",
    "klf": "klf",
    "plf": "plf",
    "lbf/ft2": "psf",
    "lb/ft2": "psf",
    "lbf/in2": "psi",
    "lb/in2": "psi",
    "kip/ft": "klf",
    "n": "N",
    "kn": "kN",
    "lbf": "lbf",
    "lb": "lb",
    "kips": "kip",
    "kip": "kip",
    "kg": "kg",
    "g": "g",
    "v": "volt",
    "kv": "kilovolt",
    "a": "ampere",
    "ma": "milliampere",
    "w": "watt",
    "kw": "kilowatt",
    "mw": "megawatt",
    "kva": "kilovolt * ampere",
    "hz": "Hz",
    "degc": "degC",
    "degf": "degF",
    "c": "degC",
    "f": "degF",
    "k": "kelvin",
    "s": "second",
    "sec": "second",
    "min": "minute",
    "hr": "hour",
    "h": "hour",
    "hour": "hour",
    "day": "day",
    "yr": "year",
    "year": "year",
    "db": "dB",
    "dba": "dBA",
    "count": "dimensionless",
    "counts": "dimensionless",
    "each": "dimensionless",
    "ea": "dimensionless",
    "pcs": "dimensionless",
    "unit": "dimensionless",
    "units": "dimensionless",
    "item": "dimensionless",
    "items": "dimensionless",
    "rack": "dimensionless",
    "racks": "dimensionless",
    "cabinet": "dimensionless",
    "cabinets": "dimensionless",
    "head": "dimensionless",
    "heads": "dimensionless",
    "device": "dimensionless",
    "devices": "dimensionless",
    "element": "dimensionless",
    "elements": "dimensionless",
    "clash": "dimensionless",
    "clashes": "dimensionless",
    "row": "dimensionless",
    "rows": "dimensionless",
    "zone": "dimensionless",
    "zones": "dimensionless",
    "room": "dimensionless",
    "rooms": "dimensionless",
    "port": "dimensionless",
    "ports": "dimensionless",
    "circuit": "dimensionless",
    "circuits": "dimensionless",
    "panel": "dimensionless",
    "panels": "dimensionless",
    "fixture": "dimensionless",
    "fixtures": "dimensionless",
    "file": "dimensionless",
    "files": "dimensionless",
    "sheet": "dimensionless",
    "sheets": "dimensionless",
    "page": "dimensionless",
    "pages": "dimensionless",
    "layer": "dimensionless",
    "layers": "dimensionless",
    "ratio": "dimensionless",
    "factor": "dimensionless",
}

VALID_OPS = {"<=", ">=", "<", ">", "==", "!="}
OP_MAP = {
    "max": "<=",
    "maximum": "<=",
    "at most": "<=",
    "no more than": "<=",
    "not exceed": "<=",
    "<=": "<=",
    "≤": "<=",
    "min": ">=",
    "minimum": ">=",
    "at least": ">=",
    "no less than": ">=",
    ">=": ">=",
    "≥": ">=",
    "<": "<",
    ">": ">",
    "=": "==",
    "==": "==",
    "!=": "!=",
}

# A unit that can follow a numeric threshold. Longer alternatives come first
# where one spelling is a prefix of another (m3/s before m, kPa before Pa).
_UNIT_PATTERN = (
    r"%(?=\s|$|[,.;:)])|(?:"
    # Unambiguous spellings: "PSI", "KPA", "GPM" are all fine.
    r"(?i:m3/s|m/s|km/h|mph|kph|psf|psi|ksi|klf|plf|kPa|GPa|Pa|kips?|kN|lbf|lb|"
    r"mm|cm|km|min|yd|cy|gpm|cfm|fps|kVA|kW|kV|Hz|degC|degF|in\.?|ft\.?|"
    r"hour|hr)"
    r"|"
    # Case carries meaning here (MPa vs mPa, MW vs mW), and a lone lowercase
    # "a"/"s"/"k" is almost always prose, so these match exactly as written.
    r"(?-i:MPa|MW|mA|A|N|W|K|m|s)"
    r")\b"
)
_CLAUSE_PATTERN = (
    r"(?:(?P<clause>(?:Clause|Section|Art\.?|Article|Req\.?|Item|§)\s*"
    r"[A-Za-z0-9._-]+)\s*[:\-–—]\s*)?"
)
_OP_PATTERN = (
    r"(?P<op><=|>=|<|>|==|!=|≤|≥|at\s+most|at\s+least|no\s+more\s+than|"
    r"no\s+less\s+than|not\s+exceed|minimum|maximum)"
)

# "wall thickness at least 8 in"
CONSTRAINT_LINE_RE = re.compile(
    _CLAUSE_PATTERN
    + r"(?P<qty>[A-Za-z][A-Za-z0-9_ /\-]{2,60}?)\s+"
    + _OP_PATTERN
    + r"\s+(?P<val>-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*"
    + rf"(?P<unit>{_UNIT_PATTERN})",
    re.IGNORECASE,
)

# "minimum compressive strength of 4000 psi"
CONSTRAINT_NOUN_RE = re.compile(
    _CLAUSE_PATTERN
    + r"(?P<op>minimum|maximum|at\s+least|at\s+most|no\s+more\s+than|"
    r"no\s+less\s+than|not\s+exceed)\s+"
    + r"(?P<qty>[A-Za-z][A-Za-z0-9_ /\-]{2,60}?)\s+"
    + r"(?:of\s+|is\s+|shall\s+be\s+)?"
    + r"(?P<val>-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*"
    + rf"(?P<unit>{_UNIT_PATTERN})",
    re.IGNORECASE,
)

# "minimum 2 in clearance"
CONSTRAINT_OP_VAL_QTY_RE = re.compile(
    _CLAUSE_PATTERN
    + r"(?P<op>minimum|maximum|at\s+least|at\s+most|no\s+more\s+than|"
    r"no\s+less\s+than|not\s+exceed)\s+"
    + r"(?P<val>-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*"
    + rf"(?P<unit>{_UNIT_PATTERN})\s+"
    + r"(?:of\s+)?(?P<qty>[A-Za-z][A-Za-z0-9_ /\-]{2,40})",
    re.IGNORECASE,
)

# A second bound on the same quantity: "... at least 8 in. and no more than 12 in."
_FOLLOW_ON_RE = re.compile(
    r"^\.?\s*[,;]?\s*(?:and|but)\s+"
    + _OP_PATTERN
    + r"\s+(?P<val>-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*"
    + rf"(?P<unit>{_UNIT_PATTERN})",
    re.IGNORECASE,
)

_AUX = re.compile(
    r"\b(?:shall|will|must|should|is|are|was|were|be|being|been|has|have|"
    r"had|can|may)\b",
    re.IGNORECASE,
)
_LEADING_ARTICLE = re.compile(r"^(?:the|a|an|this|that|these|those)\s+", re.I)
_BAD_QTY_TOKENS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "check", "ensure", "for",
    "in", "is", "it", "its", "least", "maximum", "minimum", "most", "no",
    "not", "of", "on", "or", "per", "provide", "see", "shall", "should",
    "submit", "that", "the", "these", "this", "those", "to", "use", "using",
    "verify", "with",
}
# "2 in the report" is prose, not inches.
_IN_AMBIGUOUS_NEXT = {
    "a", "accordance", "addition", "all", "an", "any", "case", "each",
    "general", "lieu", "order", "situations", "that", "the", "these", "this",
    "those", "total", "where", "which", "writing",
}

COMMON_UNITS = [
    "m", "mm", "cm", "km", "ft", "in", "yd", "m**2", "m**3", "L", "gal",
    "Pa", "kPa", "MPa", "GPa", "psf", "psi", "ksi",
    "N", "kN", "lbf", "kip", "klf", "plf",
    "kg", "g", "lb",
    "m**3/s", "gpm", "cfm", "m/s", "fps", "km/h", "kph", "mph",
    "V", "kV", "A", "mA", "W", "mW", "kW", "MW", "kVA", "Hz",
    "K", "degC", "degF", "second", "minute", "hour",
    "dimensionless", "%", "percent",
]


@dataclass
class Constraint:
  """Canonical representation of a numeric engineering spec constraint."""

  source_doc: str
  clause: str
  quantity: str
  unit: str
  operator: str
  threshold: float
  applies_to: str
  source_ref: str = ""
  normalized_value: float | None = None
  normalized_unit: str = ""
  source: str = "planner"
  # Verbatim text of the spec that states this requirement (optional).
  source_quote: str = ""


# Spellings whose meaning depends on case. These are looked up before the
# lowercase table, which would otherwise read "mW" (milliwatt) as megawatt.
UNIT_ALIASES_EXACT: dict[str, str] = {
    "mW": "milliwatt",
    "MW": "megawatt",
    "mPa": "millipascal",
    "MPa": "MPa",
    "mA": "milliampere",
    "MA": "megaampere",
    "mV": "millivolt",
    "MV": "megavolt",
    "Mm": "megameter",
}


_AMBIGUOUS_LOWER = {
    lowered
    for lowered in {k.lower() for k in UNIT_ALIASES_EXACT}
    if len({UNIT_ALIASES_EXACT[k] for k in UNIT_ALIASES_EXACT if k.lower() == lowered}) > 1
}


def canonical_unit(unit: str) -> str:
  """Maps common engineering unit spellings to Pint-parseable unit strings."""
  raw = (unit or "").strip()
  if not raw:
    return "dimensionless"
  if raw in UNIT_ALIASES_EXACT:
    return UNIT_ALIASES_EXACT[raw]
  return UNIT_ALIASES.get(raw.lower(), raw)


def canonical_op(op: str) -> str:
  """Normalizes comparison operators to Python comparison strings."""
  key = re.sub(r"\s+", " ", (op or "").strip().lower())
  if key in OP_MAP:
    return OP_MAP[key]
  raise ValueError(f"Unsupported operator: {op!r}")


def strip_fence(raw: str) -> str:
  """Strips a Markdown code fence around a JSON document, if present."""
  text = (raw or "").strip()
  match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, re.S | re.I)
  return match.group(1).strip() if match else text


def conversion_affine(
    from_unit: str, to_unit: str
) -> tuple[float, float] | None:
  """Returns `(scale, offset)` so `value * scale + offset` converts units.

  Unlike a plain factor, this handles affine units such as degC and degF.
  """
  src, dst = canonical_unit(from_unit), canonical_unit(to_unit)
  if UREG is None:
    return (1.0, 0.0) if src.lower() == dst.lower() else None
  try:
    zero = UREG.Quantity(0.0, src).to(dst).magnitude
    one = UREG.Quantity(1.0, src).to(dst).magnitude
    return float(one - zero), float(zero)
  except Exception:
    return None


def conversion_factor(from_unit: str, to_unit: str) -> float | None:
  """Returns the multiplicative scale for linear units, or `None`."""
  affine = conversion_affine(from_unit, to_unit)
  return affine[0] if affine is not None else None


def normalize_constraint(item: dict[str, Any]) -> Constraint:
  """Validates a constraint dict and normalizes its threshold with Pint."""
  source_doc = str(item.get("source_doc") or "spec").strip()
  clause = str(item.get("clause") or "").strip()
  quantity = str(item.get("quantity") or "").strip()
  unit = str(item.get("unit") or "").strip() or "dimensionless"
  op = canonical_op(str(item.get("operator") or ""))
  threshold = float(item["threshold"])
  applies_to = str(item.get("applies_to") or "").strip()
  source = str(item.get("source") or "planner").strip() or "planner"
  source_ref = str(item.get("source_ref") or "").strip()
  source_quote = str(item.get("source_quote") or "").strip()
  if not clause or not quantity or not applies_to:
    raise ValueError("Constraint missing required clause, quantity, or applies_to")

  pint_unit = canonical_unit(unit)
  if UREG is not None:
    try:
      base_q = UREG.Quantity(threshold, pint_unit).to_base_units()
    except Exception as exc:
      raise ValueError(
          f"cannot normalize unit {unit!r} ({pint_unit!r}): {exc}"
      ) from exc
    normalized_value = float(base_q.magnitude)
    normalized_unit = str(base_q.units)
  else:
    normalized_value = threshold
    normalized_unit = pint_unit

  return Constraint(
      source_doc=source_doc,
      clause=clause,
      quantity=quantity,
      unit=unit,
      operator=op,
      threshold=threshold,
      applies_to=applies_to,
      normalized_value=normalized_value,
      normalized_unit=normalized_unit,
      source=source,
      source_quote=source_quote,
      source_ref=source_ref,
  )


def _clean_quantity(raw: str) -> str:
  """Turns a captured phrase into a short noun phrase suitable as a metric key."""
  qty = re.sub(r"\s+", " ", raw or "").strip(" :-–—")
  qty = _LEADING_ARTICLE.sub("", qty)
  qty = _AUX.split(qty, maxsplit=1)[0].strip()
  qty = _LEADING_ARTICLE.sub("", qty)
  return re.sub(r"\s+", " ", qty).strip()


def _valid_quantity(qty: str) -> bool:
  """Rejects verb phrases and stopword fragments as metric names."""
  if not qty or len(qty) < 3 or len(qty.split()) > 5:
    return False
  tokens = [t.strip(".,;:()[]").lower() for t in qty.split()]
  return not any(t in _BAD_QTY_TOKENS for t in tokens)


def _in_is_prose(line: str, match: re.Match[str]) -> bool:
  """Detects `2 in the report` (prose) as opposed to `2 in of cover`."""
  if (match.group("unit") or "").strip().rstrip(".").lower() != "in":
    return False
  tail = line[match.end():].lstrip()
  first = re.match(r"[A-Za-z]+", tail)
  return bool(first and first.group(0).lower() in _IN_AMBIGUOUS_NEXT)


def _line_constraints(
    line: str, line_no: int, source_doc: str
) -> list[Constraint]:
  """Extracts and validates every numeric constraint on one line."""
  found: list[Constraint] = []
  candidates: list[tuple[int, int, str, re.Match[str]]] = []
  for kind, pattern in (
      ("line", CONSTRAINT_LINE_RE),
      ("noun", CONSTRAINT_NOUN_RE),
      ("opval", CONSTRAINT_OP_VAL_QTY_RE),
  ):
    for match in pattern.finditer(line):
      candidates.append(
          (match.start(), -(match.end() - match.start()), kind, match)
      )
  # Prefer the earliest, longest reading and discard overlapping alternatives
  # (e.g. "at least 3 ft" in "footing shall be at least 3 ft below grade").
  candidates.sort(key=lambda item: (item[0], item[1]))
  accepted: list[tuple[int, int]] = []
  for start, _neglen, kind, match in candidates:
    end = match.end()
    if any(start < a_end and end > a_start for a_start, a_end in accepted):
      continue
    raw_qty = (match.group("qty") or "").strip()
    # In "minimum 2 in the report", "the report" is prose, not a metric.
    if kind == "opval" and re.match(
        r"^(?:the|a|an|this|that|these|those)\b", raw_qty, re.I
    ):
      continue
    if _in_is_prose(line, match):
      continue
    qty = _clean_quantity(raw_qty)
    if not _valid_quantity(qty):
      continue
    try:
      op = canonical_op(match.group("op"))
      val = float(match.group("val"))
    except (ValueError, TypeError):
      continue
    accepted.append((start, end))
    unit = (match.group("unit") or "").strip()
    clause = (match.groupdict().get("clause") or "").strip()
    clause = clause or f"{source_doc}:L{line_no}"
    slug = re.sub(r"[^a-z0-9]+", "_", qty.lower()).strip("_") or "metric"
    bounds = [(op, val, unit)]
    follow = _FOLLOW_ON_RE.match(line[end:])
    if follow:
      try:
        bounds.append((
            canonical_op(follow.group("op")),
            float(follow.group("val")),
            (follow.group("unit") or "").strip(),
        ))
        accepted.append((end, end + follow.end()))
      except (ValueError, TypeError):
        pass
    for b_op, b_val, b_unit in bounds:
      try:
        found.append(
            normalize_constraint({
                "source_doc": source_doc,
                "clause": clause,
                "quantity": qty,
                "unit": b_unit,
                "operator": b_op,
                "threshold": b_val,
                "applies_to": slug,
                "source": "deterministic",
            })
        )
      except Exception:
        continue
  return found


def parse_constraints_from_text(
    text: str,
    source_doc: str = "task_instruction",
    source: str = "deterministic",
) -> list[Constraint]:
  """Deterministically extracts explicit numeric constraints from spec text.

  This is a fallback for when the planner does not write structured JSON. It is
  deliberately conservative: a candidate is dropped unless it has a short noun
  phrase, a known unit, and an unambiguous reading.
  """
  found: list[Constraint] = []
  seen: set[tuple[str, str, float, str]] = set()
  for line_no, line in enumerate((text or "").splitlines(), start=1):
    for constraint in _line_constraints(line, line_no, source_doc):
      if source != "deterministic":
        constraint = Constraint(
            **{**asdict(constraint), "source": source}
        )
      key = (
          constraint.applies_to,
          constraint.operator,
          constraint.threshold,
          constraint.unit.lower(),
      )
      if key in seen:
        continue
      seen.add(key)
      found.append(constraint)
  return found


_JSON_UNIT_SUFFIXES: dict[str, str] = {
    "m": "m",
    "mm": "mm",
    "cm": "cm",
    "km": "km",
    "ft": "ft",
    "in": "in",
    "m2": "m2",
    "sqm": "m2",
    "m3": "m3",
    "psi": "psi",
    "kpa": "kPa",
    "mpa": "MPa",
    "psf": "psf",
    "kw": "kW",
    "kva": "kVA",
    "db": "dB",
    "dba": "dBA",
    "pct": "percent",
    "percent": "percent",
    "s": "s",
    "sec": "s",
    "hr": "hour",
    "hrs": "hour",
    "h": "hour",
}
_JSON_SKIP_PATHS = {"output_schema", "schema", "example", "examples", "sample"}
_JSON_CONFIG_WORDS = {
    "iterations", "iteration", "iter", "runtime", "timeout", "retries", "retry",
    "samples", "sample", "epochs", "epoch", "batch", "workers", "worker",
    "threads", "thread", "steps", "step", "seed", "turns", "turn", "budget",
    "tokens", "token", "items", "item",
}


def _json_key_constraint(key: str) -> tuple[str, str, str] | None:
  """Infers `(operator, unit, metric_slug)` from a JSON key name, or `None`."""
  low = key.lower().strip()
  parts = [p for p in re.split(r"[^a-z0-9]+", low) if p]
  if not parts:
    return None
  unit = "dimensionless"
  if parts[-1] in _JSON_UNIT_SUFFIXES and len(parts) >= 2:
    unit = _JSON_UNIT_SUFFIXES[parts[-1]]
    core = parts[:-1]
  else:
    core = parts
  if not core or any(w in _JSON_CONFIG_WORDS for w in core):
    return None
  if core == ["cap"]:
    return None
  op = ""
  if any(w in core for w in ("lower", "floor")) or core[0] in ("min", "minimum"):
    op = ">="
  elif any(w in core for w in ("upper", "ceiling")) or core[0] in ("max", "maximum"):
    op = "<="
  elif core[-1] in ("min", "minimum", "setback", "buffer", "clearance", "separation"):
    op = ">="
  elif core[-1] in ("max", "maximum", "limit", "cap"):
    op = "<="
  elif any(w in core for w in ("setback", "buffer", "clearance", "separation")):
    op = ">="
  if not op:
    return None
  # Require a known unit suffix unless the key explicitly uses min/max/limit/cap.
  if (
      unit == "dimensionless"
      and core[0] not in ("min", "minimum", "max", "maximum")
      and core[-1] not in ("min", "max", "limit", "cap")
  ):
    return None
  slug = "_".join(core)
  return op, unit, slug


def parse_constraints_from_json(
    raw_json: str,
    source_doc: str = "json_spec",
    source: str = "deterministic",
) -> list[Constraint]:
  """Deterministically extracts numeric bound keys from structured JSON specs."""
  try:
    data = json.loads(raw_json)
  except Exception:
    return []
  found: list[Constraint] = []
  seen: set[tuple[str, str, float, str]] = set()

  def walk(node: Any, path: list[str]) -> None:
    if isinstance(node, dict):
      for k, v in node.items():
        ks = str(k)
        if ks.lower() in _JSON_SKIP_PATHS:
          continue
        if isinstance(v, (int, float)) and not isinstance(v, bool):
          inferred = _json_key_constraint(ks)
          if inferred is not None:
            op, unit, slug = inferred
            if not math.isfinite(float(v)):
              continue
            try:
              c = normalize_constraint({
                  "source_doc": source_doc,
                  "clause": ".".join(path + [ks]),
                  "quantity": slug.replace("_", " "),
                  "unit": unit,
                  "operator": op,
                  "threshold": float(v),
                  "applies_to": slug,
                  "source": source,
              })
              key = (c.applies_to, c.operator, c.threshold, c.unit.lower())
              if key not in seen:
                seen.add(key)
                found.append(c)
            except Exception:
              pass
        elif isinstance(v, (dict, list)):
          walk(v, path + [ks])
    elif isinstance(node, list):
      for idx, item in enumerate(node[:50]):
        if isinstance(item, (dict, list)):
          walk(item, path + [f"[{idx}]"])

  walk(data, [])
  return found


def parse_workspace_corpus(corpus: dict[str, str]) -> list[Constraint]:
  """Extracts advisory constraints (`source='corpus'`) from workspace files."""
  found: list[Constraint] = []
  seen: set[tuple[str, str, float, str]] = set()
  for name, text in (corpus or {}).items():
    if not text:
      continue
    items = (
        parse_constraints_from_json(text, source_doc=name, source="corpus")
        if name.lower().endswith(".json")
        else parse_constraints_from_text(text, source_doc=name, source="corpus")
    )
    for c in items:
      key = (c.applies_to, c.operator, c.threshold, c.unit.lower())
      if key not in seen:
        seen.add(key)
        found.append(c)
  return found


def load_and_merge_constraints(
    raw_json: str, deterministic: list[Constraint] | None = None
) -> tuple[list[Constraint], list[str]]:
  """Parses planner JSON and merges deterministic clauses conservatively.

  A valid planner constraint list wins. Deterministic constraints are merged
  only when they carry an explicit clause (not a line-number fallback), so
  prose-derived guesses cannot pollute a good planner suite. Without planner
  constraints, all deterministic constraints are used.

  Args:
    raw_json: Contents of `/tmp/spec_constraints.json`.
    deterministic: Constraints extracted from the task text and plan.

  Returns:
    A tuple `(constraints, skipped)` where `skipped` describes invalid planner
    items that were dropped.
  """
  items: list[dict[str, Any]] = []
  if raw_json and raw_json.strip():
    parsed = json.loads(strip_fence(raw_json))
    if isinstance(parsed, dict) and isinstance(parsed.get("constraints"), list):
      items = parsed["constraints"]
    elif isinstance(parsed, list):
      items = parsed
    else:
      raise ValueError(
          "spec_constraints.json must be a list or {constraints: [...]}"
      )

  merged: list[Constraint] = []
  skipped: list[str] = []
  seen: set[tuple[str, str, float, str]] = set()
  for item in items:
    if not isinstance(item, dict):
      skipped.append(f"not an object: {item!r}")
      continue
    try:
      constraint = normalize_constraint(item)
    except Exception as exc:
      label = item.get("clause") or item.get("quantity") or "?"
      skipped.append(f"{label}: {exc}")
      continue
    key = (
        constraint.clause,
        constraint.quantity,
        constraint.threshold,
        constraint.unit.lower(),
    )
    if key in seen:
      continue
    seen.add(key)
    merged.append(constraint)

  planner_count = len(merged)
  clauses = {
      (c.clause, c.quantity, c.operator, c.threshold, c.unit.lower())
      for c in merged
  }
  for constraint in deterministic or []:
    line_derived = constraint.clause.startswith(
        f"{constraint.source_doc}:L"
    )
    if planner_count and line_derived:
      continue
    key = (
        constraint.clause,
        constraint.quantity,
        constraint.operator,
        constraint.threshold,
        constraint.unit.lower(),
    )
    if key in clauses:
      continue
    clauses.add(key)
    merged.append(constraint)
  return merged, skipped


def _op_family(op: str) -> str:
  if op in ("<=", "<"):
    return "upper"
  if op in (">=", ">"):
    return "lower"
  return op


def _comparable_values(
    a: Constraint, b: Constraint
) -> tuple[float, float] | None:
  """Returns both thresholds in one unit, or None if they can't be compared."""
  if (
      a.normalized_value is not None
      and b.normalized_value is not None
      and a.normalized_unit
      and a.normalized_unit == b.normalized_unit
  ):
    return a.normalized_value, b.normalized_value
  if a.unit.strip().lower() == b.unit.strip().lower():
    return a.threshold, b.threshold
  return None


def merge_with_baseline(
    constraints: list[Constraint], baseline: list[Constraint]
) -> tuple[list[Constraint], list[str]]:
  """Keeps baseline (task-text) constraints as a floor under later constraints.

  A later constraint set (for example planner JSON the worker wrote) may add
  requirements or tighten a baseline one, but it can not drop or loosen a
  requirement that came straight from the task statement. A baseline
  constraint is restored when no equal-or-stricter constraint covers it.

  Returns:
    `(merged, notes)` where notes describe each restoration, for logging.
  """
  merged = list(constraints)
  notes: list[str] = []
  for base in baseline:
    family = _op_family(base.operator)
    peers = [
        c for c in merged
        if c.applies_to == base.applies_to and _op_family(c.operator) == family
    ]
    covered = False
    looser: list[Constraint] = []
    for peer in peers:
      values = _comparable_values(peer, base)
      if values is None:
        continue
      peer_v, base_v = values
      tol = 1e-9 * abs(base_v) + 1e-12
      if family == "upper":
        ok = peer_v <= base_v + tol
      elif family == "lower":
        ok = peer_v >= base_v - tol
      else:
        ok = peer.operator == base.operator and abs(peer_v - base_v) <= tol
      if ok:
        covered = True
        break
      looser.append(peer)
    if covered:
      continue
    for peer in looser:
      merged.remove(peer)
    what = f"{base.applies_to} {base.operator} {base.threshold:g} {base.unit}"
    notes.append(
        ("kept task limit over looser constraint: " if looser
         else "restored dropped task constraint: ") + what
    )
    merged.append(base)
  return merged, notes


def _unit_family_table(
    constraints: list[Constraint],
) -> dict[str, dict[str, list[float]]]:
  """Builds a self-contained affine unit-conversion table for the container."""
  families: dict[str, dict[str, list[float]]] = {}
  for constraint in constraints:
    target = constraint.normalized_unit
    if not target:
      continue
    table = families.setdefault(target, {})
    for candidate in dict.fromkeys([constraint.unit, *COMMON_UNITS]):
      affine = conversion_affine(candidate, target)
      if affine is None:
        continue
      scale, offset = affine
      exact = candidate.strip()
      table[exact] = [scale, offset]
      table[canonical_unit(candidate).strip().lower()] = [scale, offset]
      # "mW"/"MW" and "mPa"/"MPa" collide once lowercased; leaving the
      # lowercase key out makes an ambiguous report fail instead of being
      # silently read as the wrong prefix.
      if exact.lower() not in _AMBIGUOUS_LOWER:
        table[exact.lower()] = [scale, offset]
    table[target.strip().lower()] = [1.0, 0.0]
  return families


_SCRIPT_TEMPLATE = r'''#!/usr/bin/env python3
"""Auto-generated deterministic spec verification suite (do not edit)."""

from __future__ import annotations

import json
import operator
import os
import sys

# The extractor module is embedded below so that it is covered by this
# script's SHA-256 freeze (nothing in /tmp can alter what it extracts).
_DEXT_SOURCE = __DEXT_SOURCE__


def _load_dext():
  import types

  if _DEXT_SOURCE:
    module = types.ModuleType("deliverable_extractors")
    exec(compile(_DEXT_SOURCE, "<deliverable_extractors>", "exec"), module.__dict__)
    return module
  if "/tmp" not in sys.path:
    sys.path.insert(0, "/tmp")
  import deliverable_extractors

  return deliverable_extractors


try:
  _dext = _load_dext()
except Exception:
  _dext = None

DELIVERABLES = __DELIVERABLES__
CONSTRAINTS = __CONSTRAINTS__
UNIT_FACTORS = __UNIT_FACTORS__
CLAUSE_CHECKS = __CLAUSE_CHECKS__
METRICS_PATH = os.environ.get(
    "VERIFY_METRICS_PATH", "/tmp/deliverable_metrics.json"
)
TEMPLATE_PATH = os.environ.get(
    "VERIFY_METRICS_TEMPLATE", "/tmp/deliverable_metrics.template.json"
)

OPS = {
    "<=": operator.le,
    ">=": operator.ge,
    "<": operator.lt,
    ">": operator.gt,
    "==": operator.eq,
    "!=": operator.ne,
}

# Unit conversion leaves ~1e-15 relative noise, so a value sitting exactly on
# the limit (86 degF vs 30 degC) must not flip to a failure.
_CLAUSE_COUNT = {}
for _c in CONSTRAINTS:
  _CLAUSE_COUNT[_c["clause"]] = _CLAUSE_COUNT.get(_c["clause"], 0) + 1


def compare(op, actual, target):
  tol = 1e-9 * abs(target) + 1e-12
  if op == "<=":
    return actual <= target + tol
  if op == ">=":
    return actual >= target - tol
  if op == "<":
    return actual < target - tol
  if op == ">":
    return actual > target + tol
  if op == "==":
    return abs(actual - target) <= tol
  if op == "!=":
    return abs(actual - target) > tol
  raise ValueError(f"Unsupported operator {op!r}")


def to_normalized(value, unit, target_unit):
  if not target_unit or (unit or "").strip().lower() == target_unit.strip().lower():
    return float(value)
  table = UNIT_FACTORS.get(target_unit, {})
  exact = (unit or "dimensionless").strip()
  key = exact if exact in table else exact.lower()
  if key not in table:
    raise ValueError(f"Cannot convert unit {unit!r} to {target_unit!r}")
  scale, offset = table[key]
  return float(value) * scale + offset


def check_deliverables():
  errors = []
  for path in DELIVERABLES:
    if not os.path.isfile(path):
      errors.append(f"Missing deliverable file: {path}")
    elif os.path.getsize(path) <= 0:
      errors.append(f"Empty deliverable file (0 bytes): {path}")
  if _dext is not None and DELIVERABLES:
    errors.extend(_dext.sanity_check_deliverables(DELIVERABLES))
  return errors


def write_template():
  template = {
      c["applies_to"]: {"value": None, "unit": c["unit"]}
      for c in CONSTRAINTS
      if c.get("source") != "corpus"
  }
  with open(TEMPLATE_PATH, "w", encoding="utf-8") as fh:
    json.dump(template, fh, indent=2)
  return TEMPLATE_PATH


_ADVISORY_WARNINGS = []


def check_constraints():
  errors = []
  _ADVISORY_WARNINGS.clear()
  coverage = {}
  if not CONSTRAINTS:
    return errors, coverage
  metrics = None
  metrics_err = None
  if os.path.isfile(METRICS_PATH):
    try:
      with open(METRICS_PATH, "r", encoding="utf-8") as fh:
        loaded = json.load(fh)
      if isinstance(loaded, dict):
        metrics = loaded
      else:
        metrics_err = f"{METRICS_PATH} must be a JSON object."
    except Exception as exc:
      metrics_err = f"Invalid JSON in {METRICS_PATH}: {exc}"

  for c in CONSTRAINTS:
    advisory = c.get("source") == "corpus"
    sink = _ADVISORY_WARNINGS if advisory else errors
    clause = c["clause"]
    key = c["applies_to"]
    check_name = CLAUSE_CHECKS.get(
        f"{clause}|{key}|{c['operator']}|{c['threshold']:g}", "check"
    )
    cov = clause
    if _CLAUSE_COUNT.get(clause, 0) > 1:
      cov = f"{clause} [{c['operator']} {c['threshold']:g}]"
    source_ref = (c.get("source_ref") or "").strip()
    raw_val = None
    raw_unit = c["unit"]

    if source_ref:
      if _dext is None:
        sink.append(f"[{clause} -> {check_name}] deliverable_extractors unavailable for {source_ref}")
        coverage[cov] = "ADVISORY_WARN" if advisory else "ERROR"
        continue
      try:
        raw_val, ext_unit = _dext.extract_from_source_ref(source_ref)
        if ext_unit:
          raw_unit = ext_unit
      except Exception as exc:
        sink.append(f"[{clause} -> {check_name}] Failed extracting {source_ref}: {exc}")
        coverage[cov] = "ADVISORY_WARN" if advisory else "MISSING_METRIC"
        continue
    else:
      if metrics is None:
        if metrics_err:
          sink.append(f"[{clause} -> {check_name}] {metrics_err}")
        elif not advisory:
          template = write_template()
          errors.append(
              f"[{clause} -> {check_name}] Missing {METRICS_PATH} (and no source_ref). "
              f"Required keys are in {template}."
          )
        else:
          sink.append(
              f"[{clause} -> {check_name}] Advisory constraint not reported in {METRICS_PATH}."
          )
        coverage[cov] = "ADVISORY_SKIP" if advisory else "MISSING_METRIC"
        continue
      entry = metrics.get(key)
      if not isinstance(entry, dict) or "value" not in entry:
        sink.append(
            f"[{clause} -> {check_name}] Missing metric {key!r} in "
            f"{METRICS_PATH} (expected {c['operator']} {c['threshold']} "
            f"{c['unit']})"
        )
        coverage[cov] = "ADVISORY_SKIP" if advisory else "MISSING_METRIC"
        continue
      if entry.get("value") is None:
        sink.append(
            f"[{clause} -> {check_name}] Metric {key!r} is null; fill in the "
            f"computed value in {METRICS_PATH}"
        )
        coverage[cov] = "ADVISORY_SKIP" if advisory else "MISSING_METRIC"
        continue
      raw_val = entry["value"]
      raw_unit = str(entry.get("unit") or c["unit"])

    try:
      actual_norm = to_normalized(
          float(raw_val),
          raw_unit,
          c["normalized_unit"],
      )
      target_norm = float(c["normalized_value"])
      if not compare(c["operator"], actual_norm, target_norm):
        sink.append(
            f"[{clause} -> {check_name}] {c['quantity']} ({key}): "
            f"{actual_norm:.6g} {c['normalized_unit']} fails "
            f"{c['operator']} {target_norm:.6g} {c['normalized_unit']} "
            f"(spec: {c['threshold']} {c['unit']})"
        )
        coverage[cov] = "ADVISORY_WARN" if advisory else "FAIL"
      else:
        coverage[cov] = "PASS"
    except Exception as exc:
      sink.append(f"[{clause} -> {check_name}] Evaluation error: {exc}")
      coverage[cov] = "ADVISORY_WARN" if advisory else "ERROR"
  return errors, coverage


def check_metrics_consistency():
  if _dext is None or not os.path.isfile(METRICS_PATH):
    return []
  try:
    return _dext.check_metrics_consistency(
        METRICS_PATH, DELIVERABLES, base_dir=os.getcwd()
    )
  except Exception as exc:
    return [f"METRIC consistency check failed: {exc}"]


def check_warnings():
  warns = list(_ADVISORY_WARNINGS)
  if _dext is not None and DELIVERABLES and hasattr(_dext, "sanity_warnings"):
    try:
      warns.extend(_dext.sanity_warnings(DELIVERABLES))
    except Exception:
      pass
  return warns


def main():
  errors = check_deliverables()
  c_errors, coverage = check_constraints()
  errors.extend(c_errors)
  errors.extend(check_metrics_consistency())
  print(json.dumps({
      "passed": not errors,
      "errors": errors,
      "warnings": check_warnings(),
      "coverage": coverage,
  }))
  return 0 if not errors else 1


if __name__ == "__main__":
  sys.exit(main())
'''


def _read_extractors_source() -> str:
  path = os.path.join(
      os.path.dirname(os.path.abspath(__file__)), "deliverable_extractors.py"
  )
  try:
    with open(path, "r", encoding="utf-8") as fh:
      return fh.read()
  except OSError:
    return ""


def generate_verify_script(
    constraints: list[Constraint],
    deliverables: list[str],
    extractors_source: str | None = None,
) -> str:
  """Generates an executable, traceable `/tmp/verify_spec.py`.

  Args:
    constraints: Constraints to verify.
    deliverables: Deliverable paths to sanity-check.
    extractors_source: Source of `deliverable_extractors.py` to embed, so the
      script's SHA-256 freeze covers it. Defaults to the file beside this
      module; if that is unavailable the script falls back to importing it
      from `/tmp`.
  """
  if extractors_source is None:
    extractors_source = _read_extractors_source()
  serialized = [asdict(c) for c in constraints]
  unit_tables = _unit_family_table(constraints)
  clause_map = {
      f"{c.clause}|{c.applies_to}|{c.operator}|{c.threshold:g}": (
          f"check_{idx:03d}_"
          f"{re.sub(r'[^a-z0-9]+', '_', c.applies_to.lower()).strip('_') or 'req'}"
      )
      for idx, c in enumerate(constraints, start=1)
  }
  return (
      _SCRIPT_TEMPLATE.replace(
          "__DELIVERABLES__", json.dumps(deliverables, indent=2)
      )
      .replace("__CONSTRAINTS__", json.dumps(serialized, indent=2))
      .replace("__UNIT_FACTORS__", json.dumps(unit_tables, indent=2))
      .replace("__CLAUSE_CHECKS__", json.dumps(clause_map, indent=2))
      # Last, so placeholder-like text inside the embedded source is untouched.
      .replace("__DEXT_SOURCE__", json.dumps(extractors_source))
  )


def spec_prompt_section(constraints: list[Constraint]) -> str:
  """Formats the constraint table the worker needs to emit metrics."""
  if not constraints:
    return ""
  lines = [
      "The harness generated `/tmp/verify_spec.py` from the constraints below "
      "and froze its SHA-256.",
      "It reads `/tmp/deliverable_metrics.json`, a JSON object keyed by "
      "`applies_to`:",
      '  {"<applies_to>": {"value": <number>, "unit": "<unit>"}}',
      "Emit that file from the same Python code that writes each deliverable; "
      "do not hand-enter values.",
      "For a directly read value add `\"source_ref\"` (same URI forms as "
      "`/tmp/spec_constraints.json`); for a derived total add "
      "`\"reduce\": \"sum|min|max|mean|count\"` and `\"inputs\": "
      "[\"<source_ref>\", ...]`. The gate recomputes them from the written "
      "files and fails on disagreement. CSV inputs may list one row with "
      "`?row=<label>&col=<header>` or cover a whole column with "
      "`?column=<header>`. Prefer absolute source_ref paths; relative paths "
      "resolve against the task workdir. Optionally add `\"cross_check\"` "
      "with a second `value` or `source_ref`/`reduce` declaration; the gate "
      "recomputes both and requires agreement (default rtol 1e-6).",
      "",
      "| applies_to | quantity | requirement | clause |",
      "|---|---|---|---|",
  ]
  for c in constraints:
    quantity = c.quantity.replace("|", "/")
    clause = c.clause.replace("|", "/")
    lines.append(
        f"| `{c.applies_to}` | {quantity} | "
        f"{c.operator} {c.threshold:g} {c.unit} | {clause} |"
    )
  lines.append("")
  lines.append(
      "If `/tmp/deliverable_metrics.json` is missing, the gate writes a "
      "template with every required key to "
      "`/tmp/deliverable_metrics.template.json`."
  )
  return "\n".join(lines)


def audit_generated_script(
    constraints: list[Constraint], script_text: str
) -> tuple[bool, list[str]]:
  """Sanity-checks the generated script (not a claim of spec coverage)."""
  issues: list[str] = []
  if not constraints:
    return False, ["No structured spec constraints were extracted or declared."]
  if not script_text or not script_text.strip():
    return False, ["Verification script is empty or missing."]
  try:
    tree = ast.parse(script_text)
  except SyntaxError as exc:
    return False, [f"Verification script syntax error: {exc}"]

  names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
  functions = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
  required = {
      "CONSTRAINTS", "DELIVERABLES", "UNIT_FACTORS",
      "check_constraints", "check_deliverables", "main",
  }
  missing = required - (names | functions)
  if missing:
    issues.append("generated script is missing: " + ", ".join(sorted(missing)))
  if not any(isinstance(n, ast.Compare) for n in ast.walk(tree)):
    issues.append("generated script contains no comparison logic")
  for constraint in constraints:
    if not constraint.clause or not constraint.applies_to:
      issues.append(
          f"constraint {constraint.quantity!r} has no clause or applies_to"
      )
  return not issues, issues


_QUOTE_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?")
_QUOTE_FRACTION_RE = re.compile(r"(\d+)\s+(\d+)/(\d+)|(\d+)/(\d+)")


def _fold_text(text: str) -> str:
  """Lowercases and unifies whitespace, dashes and quotes for matching."""
  folded = unicodedata.normalize("NFKC", text or "")
  folded = re.sub(r"[\u2010-\u2015\u2212]", "-", folded)
  folded = re.sub(r"[\u2018\u2019]", "'", folded)
  folded = re.sub(r"[\u201c\u201d]", '"', folded)
  return re.sub(r"\s+", " ", folded).strip().lower()


def _numbers_in(text: str) -> list[float]:
  plain = (text or "").replace(",", "")
  found = [float(m) for m in _QUOTE_NUMBER_RE.findall(plain)]
  for m in _QUOTE_FRACTION_RE.finditer(plain):
    if m.group(1):
      den = int(m.group(3))
      if den:
        found.append(int(m.group(1)) + int(m.group(2)) / den)
    elif int(m.group(5)):
      found.append(int(m.group(4)) / int(m.group(5)))
  return found


def verify_quotes(
    constraints: list[Constraint],
    corpus: dict[str, str],
    require_quote: bool = False,
    truncated_docs: set[str] | None = None,
) -> tuple[list[Constraint], list[str]]:
  """Keeps only constraints whose cited source text really says so.

  An extractor (typically a model) proposes constraints with a verbatim
  `source_quote`. A hallucinated limit fails here because its quote is not in
  the document, or the quote does not contain the threshold it claims. A quote
  whose named source document was not extracted (drawings, binary formats, or
  corpus-cap omissions) is kept unverified: rejecting it would discard real
  constraints read from an image.

  Args:
    constraints: Candidate constraints.
    corpus: Document name -> extracted text. A constraint is checked against
      the document named by `source_doc` when one matches, otherwise against
      every document when `source_doc` is empty.
    require_quote: Reject constraints that carry no quote at all.
    truncated_docs: Document names whose text was truncated (or `"*"` if the
      file list was capped). Quotes missing only because a document was
      truncated or omitted are not rejected.

  Returns:
    `(kept, rejected)` where each rejected entry says why.
  """
  folded = {name: _fold_text(text) for name, text in (corpus or {}).items()}
  trunc = truncated_docs or set()
  kept: list[Constraint] = []
  rejected: list[str] = []
  for c in constraints:
    label = f"{c.applies_to} ({c.clause})"
    quote = _fold_text(c.source_quote)
    if not quote:
      if require_quote:
        rejected.append(f"{label}: no source_quote")
      else:
        kept.append(c)
      continue
    doc_key = next(
        (
            name for name in folded
            if c.source_doc and (
                c.source_doc.lower() in name.lower()
                or name.lower() in c.source_doc.lower()
            )
        ),
        None,
    )
    if doc_key is not None:
      haystacks = [folded[doc_key]]
    elif c.source_doc:
      # The cited document was not turned into text (for example a PNG drawing,
      # an IFC file, or a file dropped by the corpus cap). Rejecting an
      # unverifiable quote here would discard real constraints read from a
      # drawing, so keep it and leave the threshold check unproven.
      kept.append(c)
      continue
    else:
      haystacks = list(folded.values())
    if not any(quote in text for text in haystacks):
      if (doc_key and doc_key in trunc) or (
          doc_key is None and ("*" in trunc or not folded)
      ):
        kept.append(c)
        continue
      rejected.append(f"{label}: quote not found in source text")
      continue
    tol = 1e-9 * abs(c.threshold) + 1e-12
    if not any(abs(n - c.threshold) <= tol for n in _numbers_in(c.source_quote)):
      rejected.append(
          f"{label}: quote does not contain threshold {c.threshold:g}"
      )
      continue
    kept.append(c)
  return kept, rejected


def sha256_bytes(data: bytes) -> str:
  """Returns hex SHA-256 digest for integrity verification."""
  return hashlib.sha256(data).hexdigest()
