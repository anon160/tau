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

"""Structured spec-constraint parsing, Pint unit normalization, and test generation."""

from __future__ import annotations

import ast
from dataclasses import asdict, dataclass
import hashlib
import json
import re
from typing import Any

import pint

UREG = pint.UnitRegistry()
# Define common physical-engineering units/aliases not always built in as named.
for _defn in (
    "psf = lbf / foot**2",
    "ksi = 1000 * lbf / inch**2",
    "klf = 1000 * lbf / foot",
    "plf = lbf / foot",
    "gpm = gallon / minute",
    "cfm = foot**3 / minute",
    "fps = foot / second",
):
  try:
    UREG.define(_defn)
  except Exception:
    pass

UNIT_ALIASES = {
    "%": "percent",
    "pct": "percent",
    "in": "inch",
    "in.": "inch",
    "ft": "foot",
    "ft.": "foot",
    "sq ft": "foot**2",
    "sf": "foot**2",
    "sq in": "inch**2",
    "si": "inch**2",
    "cy": "yard**3",
    "cu yd": "yard**3",
    "gal/min": "gpm",
    "ft3/min": "cfm",
    "ft/s": "fps",
    "lbf/ft2": "psf",
    "lb/ft2": "psf",
    "lbf/in2": "psi",
    "lb/in2": "psi",
    "kips": "kip",
    "kip/ft": "klf",
    "v": "volt",
    "kv": "kilovolt",
    "a": "ampere",
    "ma": "milliampere",
    "kw": "kilowatt",
    "mw": "megawatt",
    "kva": "kilovolt * ampere",
    "degc": "degC",
    "c": "degC",
    "degf": "degF",
    "f": "degF",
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

CONSTRAINT_LINE_RE = re.compile(
    r"(?:(?P<clause>(?:Clause|Section|Art\.?|Article|Req\.?|Item)\s+[A-Za-z0-9._-]+)\s*[:\-]\s*)?"
    r"(?P<qty>[A-Za-z][A-Za-z0-9_ /\-]{2,48}?)\s+"
    r"(?P<op><=|>=|<|>|==|!=|≤|≥|at\s+most|at\s+least|no\s+more\s+than|no\s+less\s+than|not\s+exceed)\s+"
    r"(?P<val>-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*"
    r"(?P<unit>%(?=\s|$|[,.;:)])|(?:psf|psi|ksi|klf|plf|kPa|MPa|GPa|Pa|kips?|kN|N|lbf|lb|"
    r"mm|cm|m|km|in\.?|ft\.?|yd|cy|gpm|cfm|fps|kVA|kW|MW|kV|V|A|Hz|degC|degF)\b)",
    re.IGNORECASE,
)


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
  normalized_value: float | None = None
  normalized_unit: str = ""


def canonical_unit(unit: str) -> str:
  """Maps common engineering unit spellings to Pint-parseable unit strings."""
  raw = (unit or "").strip()
  if not raw:
    return "dimensionless"
  return UNIT_ALIASES.get(raw.lower(), raw)


def canonical_op(op: str) -> str:
  """Normalizes comparison operators to Python comparison strings."""
  key = re.sub(r"\s+", " ", (op or "").strip().lower())
  if key in OP_MAP:
    return OP_MAP[key]
  raise ValueError(f"Unsupported operator: {op!r}")


def normalize_constraint(item: dict[str, Any]) -> Constraint:
  """Validates a constraint dict and normalizes its threshold with Pint."""
  source_doc = str(item.get("source_doc") or "spec").strip()
  clause = str(item.get("clause") or "").strip()
  quantity = str(item.get("quantity") or "").strip()
  unit = str(item.get("unit") or "").strip() or "dimensionless"
  op = canonical_op(str(item.get("operator") or ""))
  threshold = float(item["threshold"])
  applies_to = str(item.get("applies_to") or "").strip()
  if not clause or not quantity or not applies_to:
    raise ValueError("Constraint missing required clause, quantity, or applies_to")

  pint_unit = canonical_unit(unit)
  q = UREG.Quantity(threshold, pint_unit)
  base_q = q.to_base_units()
  return Constraint(
      source_doc=source_doc,
      clause=clause,
      quantity=quantity,
      unit=unit,
      operator=op,
      threshold=threshold,
      applies_to=applies_to,
      normalized_value=float(base_q.magnitude),
      normalized_unit=str(base_q.units),
  )


def conversion_factor(from_unit: str, to_unit: str) -> float | None:
  """Returns multiplicative factor from `from_unit` to `to_unit` for linear units."""
  try:
    q = UREG.Quantity(1.0, canonical_unit(from_unit)).to(canonical_unit(to_unit))
    return float(q.magnitude)
  except Exception:
    return None


def parse_constraints_from_text(
    text: str, source_doc: str = "task_instruction"
) -> list[Constraint]:
  """Deterministically extracts explicit numeric constraints from spec text."""
  found: list[Constraint] = []
  seen: set[tuple[str, str, float]] = set()
  for idx, line in enumerate((text or "").splitlines(), start=1):
    for match in CONSTRAINT_LINE_RE.finditer(line):
      qty = re.sub(r"\s+", " ", match.group("qty")).strip(" :-")
      op = canonical_op(match.group("op"))
      val = float(match.group("val"))
      unit = match.group("unit").strip()
      clause = (match.group("clause") or f"{source_doc}:L{idx}").strip()
      slug = re.sub(r"[^a-z0-9]+", "_", qty.lower()).strip("_") or "metric"
      key = (slug, op, val)
      if key in seen:
        continue
      seen.add(key)
      try:
        found.append(
            normalize_constraint({
                "source_doc": source_doc,
                "clause": clause,
                "quantity": qty,
                "unit": unit,
                "operator": op,
                "threshold": val,
                "applies_to": slug,
            })
        )
      except Exception:
        continue
  return found


def load_and_merge_constraints(
    raw_json: str, deterministic: list[Constraint] | None = None
) -> list[Constraint]:
  """Parses JSON constraints from PLANNER and merges deterministic clauses."""
  items: list[dict[str, Any]] = []
  if raw_json and raw_json.strip():
    parsed = json.loads(raw_json)
    if isinstance(parsed, dict) and isinstance(parsed.get("constraints"), list):
      items = parsed["constraints"]
    elif isinstance(parsed, list):
      items = parsed
    else:
      raise ValueError("spec_constraints.json must be a list or {constraints: [...]}")

  merged: list[Constraint] = []
  seen_clauses: set[str] = set()
  for item in items:
    c = normalize_constraint(item)
    merged.append(c)
    seen_clauses.add(c.clause)

  for c in deterministic or []:
    if c.clause not in seen_clauses:
      merged.append(c)
      seen_clauses.add(c.clause)
  return merged


COMMON_UNITS = [
    "m", "mm", "cm", "km", "ft", "in",
    "Pa", "kPa", "MPa", "GPa", "psf", "psi", "ksi",
    "N", "kN", "lbf", "kip", "klf", "plf",
    "kg", "g", "lb",
    "m**3/s", "gpm", "cfm", "m/s", "fps",
    "V", "kV", "A", "mA", "W", "kW", "MW", "kVA", "Hz",
    "dimensionless", "%", "percent",
]


def _unit_family_table(constraints: list[Constraint]) -> dict[str, dict[str, float]]:
  """Builds a self-contained linear unit-conversion table for the task container."""
  families: dict[str, dict[str, float]] = {}
  for c in constraints:
    if not c.normalized_unit:
      continue
    try:
      target_dim = UREG.Quantity(1.0, canonical_unit(c.unit)).dimensionality
    except Exception:
      continue
    table: dict[str, float] = {}
    for cand in dict.fromkeys([c.unit, *COMMON_UNITS]):
      try:
        if UREG.Quantity(1.0, canonical_unit(cand)).dimensionality != target_dim:
          continue
      except Exception:
        continue
      factor = conversion_factor(cand, c.normalized_unit)
      if factor is not None:
        table[cand.lower()] = factor
        table[canonical_unit(cand).lower()] = factor
    if table:
      families[c.normalized_unit] = table
  return families


def generate_verify_script(
    constraints: list[Constraint], deliverables: list[str]
) -> str:
  """Generates an executable, traceable `/tmp/verify_spec.py` from constraints."""
  serialized = [asdict(c) for c in constraints]
  unit_tables = _unit_family_table(constraints)
  clause_map = {
      c.clause: f"check_{idx:03d}_{re.sub(r'[^a-z0-9]+', '_', c.applies_to.lower()).strip('_') or 'req'}"
      for idx, c in enumerate(constraints, start=1)
  }
  return f'''#!/usr/bin/env python3
"""Auto-generated deterministic spec verification suite (do not edit)."""

from __future__ import annotations

import json
import operator
import os
import sys

DELIVERABLES = {json.dumps(deliverables, indent=2)}
CONSTRAINTS = {json.dumps(serialized, indent=2)}
UNIT_FACTORS = {json.dumps(unit_tables, indent=2)}
CLAUSE_CHECKS = {json.dumps(clause_map, indent=2)}
METRICS_PATH = "/tmp/deliverable_metrics.json"

OPS = {{
    "<=": operator.le,
    ">=": operator.ge,
    "<": operator.lt,
    ">": operator.gt,
    "==": operator.eq,
    "!=": operator.ne,
}}


def to_normalized(value: float, unit: str, target_unit: str) -> float:
  if not target_unit or unit == target_unit:
    return float(value)
  table = UNIT_FACTORS.get(target_unit, {{}})
  key = (unit or "dimensionless").strip().lower()
  if key not in table:
    raise ValueError(f"Cannot convert unit {{unit!r}} to {{target_unit!r}}")
  return float(value) * table[key]


def check_deliverables() -> list[str]:
  errors: list[str] = []
  if not DELIVERABLES:
    return ["No required deliverable paths recorded."]
  for path in DELIVERABLES:
    if not os.path.isfile(path):
      errors.append(f"Missing deliverable file: {{path}}")
    elif os.path.getsize(path) <= 0:
      errors.append(f"Empty deliverable file (0 bytes): {{path}}")
  return errors


def check_constraints() -> tuple[list[str], dict[str, str]]:
  errors: list[str] = []
  coverage: dict[str, str] = {{}}
  if not CONSTRAINTS:
    return ["No structured constraints found."], coverage
  if not os.path.isfile(METRICS_PATH):
    return [
        f"Missing {{METRICS_PATH}}: worker must record computed deliverable "
        f"values (dict of applies_to -> {{value, unit}}) for spec verification."
    ], coverage
  try:
    with open(METRICS_PATH, "r", encoding="utf-8") as fh:
      metrics = json.load(fh)
  except Exception as exc:
    return [f"Invalid JSON in {{METRICS_PATH}}: {{exc}}"], coverage
  if not isinstance(metrics, dict):
    return [f"{{METRICS_PATH}} must be a JSON object."], coverage

  for c in CONSTRAINTS:
    clause = c["clause"]
    check_name = CLAUSE_CHECKS.get(clause)
    if not check_name:
      errors.append(f"Uncovered spec clause: {{clause}}")
      continue
    key = c["applies_to"]
    entry = metrics.get(key)
    if not isinstance(entry, dict) or "value" not in entry:
      errors.append(
          f"[{{clause}} -> {{check_name}}] Missing metric {{key!r}} in {{METRICS_PATH}}"
      )
      coverage[clause] = "MISSING_METRIC"
      continue
    try:
      actual_norm = to_normalized(
          float(entry["value"]),
          str(entry.get("unit") or c["unit"]),
          c["normalized_unit"],
      )
      target_norm = float(c["normalized_value"])
      if not OPS[c["operator"]](actual_norm, target_norm):
        errors.append(
            f"[{{clause}} -> {{check_name}}] {{c['quantity']}} ({{key}}): "
            f"{{actual_norm:.6g}} {{c['normalized_unit']}} fails "
            f"{{c['operator']}} {{target_norm:.6g}} {{c['normalized_unit']}} "
            f"(spec: {{c['threshold']}} {{c['unit']}})"
        )
        coverage[clause] = "FAIL"
      else:
        coverage[clause] = "PASS"
    except Exception as exc:
      errors.append(f"[{{clause}} -> {{check_name}}] Evaluation error: {{exc}}")
      coverage[clause] = "ERROR"
  return errors, coverage


def main() -> int:
  errors = check_deliverables()
  c_errors, coverage = check_constraints()
  errors.extend(c_errors)
  uncovered = [c["clause"] for c in CONSTRAINTS if c["clause"] not in CLAUSE_CHECKS]
  if uncovered:
    errors.append(f"Uncovered clauses: {{uncovered}}")
  print(json.dumps({{"passed": not errors, "errors": errors, "coverage": coverage}}))
  return 0 if not errors else 1


if __name__ == "__main__":
  sys.exit(main())
'''


def audit_spec_coverage(
    constraints: list[Constraint], script_text: str
) -> tuple[bool, list[str]]:
  """Verifies syntax, non-trivial assertions, and 100% clause coverage."""
  issues: list[str] = []
  if not constraints:
    issues.append("No structured spec constraints were extracted or declared.")
  if not script_text or not script_text.strip():
    issues.append("Verification script is empty or missing.")
    return False, issues
  try:
    tree = ast.parse(script_text)
  except SyntaxError as exc:
    issues.append(f"Verification script syntax error: {exc}")
    return False, issues

  has_op_or_assert = any(
      isinstance(node, (ast.Assert, ast.Compare)) for node in ast.walk(tree)
  )
  if not has_op_or_assert and "OPS[" not in script_text:
    issues.append("Verification script contains no real comparison/assertion logic.")

  for c in constraints:
    if c.clause not in script_text:
      issues.append(f"Uncovered spec clause in verify_spec.py: {c.clause}")
  return not issues, issues


def sha256_bytes(data: bytes) -> str:
  """Returns hex SHA-256 digest for integrity verification."""
  return hashlib.sha256(data).hexdigest()
