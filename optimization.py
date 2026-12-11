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

import inspect
import json
import math
import random
import re
import time
from typing import Any, Callable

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
  optional `unit`, `bound`, `description` and `metric`.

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
      "metric": str(data.get("metric") or "").strip(),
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


def _report_metric_value(
    metrics: Any, key: str
) -> tuple[float, str] | None:
  """Returns `(value, unit)` for one `applies_to` key in a metrics object."""
  entry = metrics.get(key) if isinstance(metrics, dict) else None
  if not isinstance(entry, dict):
    return None
  value = _finite_number(entry.get("value"))
  if value is None:
    return None
  return value, str(entry.get("unit") or "")


def verify_objective_report(
    report: dict[str, Any],
    before_metrics: Any,
    after_metrics: Any,
) -> tuple[dict[str, Any] | None, str]:
  """Replaces self-reported objective values with measured metric values.

  The worker may add `"metric": "<applies_to key>"` to `objective.json`. The
  harness then re-reads that key from the pre-optimization metrics snapshot and
  the final `deliverable_metrics.json`, so a wrong or invented `before`/`after`
  cannot justify keeping a worse design. Reports without a `metric` key keep
  the self-reported values, but are flagged in the returned note.

  Args:
    report: Parsed `objective.json`.
    before_metrics: Metrics object captured before the optimization round.
    after_metrics: Metrics object read after it.

  Returns:
    `(report, note)` where `report` has verified `before`/`after` values, or
    `None` when the named metric cannot be measured consistently.
  """
  key = str(report.get("metric") or "").strip()
  if not key:
    return report, "objective report is self-reported (no metric key)"
  before = _report_metric_value(before_metrics, key)
  after = _report_metric_value(after_metrics, key)
  if before is None or after is None:
    return None, (
        f"cannot verify objective metric {key!r}: missing or non-numeric in "
        "deliverable_metrics.json or its pre-optimization snapshot"
    )
  before_unit, after_unit = before[1].strip().lower(), after[1].strip().lower()
  if before_unit != after_unit:
    return None, (
        f"cannot verify objective metric {key!r}: unit changed "
        f"({before[1] or 'unitless'} -> {after[1] or 'unitless'})"
    )
  checked = dict(report)
  checked["before"] = before[0]
  checked["after"] = after[0]
  return checked, (
      f"objective verified from metric {key!r}: "
      f"{before[0]:g} -> {after[0]:g}"
  )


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
3. Parameterize the design variables (dimensions, routes, member sizes, catalog choices) so the pure-Python \
optimizer can search feasible combinations, or adjust the design systematically. Use \
only options the project documents allow, and keep every governing code limit, safety margin, addendum and explicit \
task requirement intact. Never relax a constraint and never edit `{constraints_path}`.
4. After each change, regenerate every affected deliverable and `{metrics_path}` from the same code, then run \
`python3 {verify_path}`. Keep a change only if the gate passes and the objective improves; otherwise undo it.
5. Keep all deliverables consistent with each other: schedules, workbook, memo and drawings must show the same final \
design and numbers.
6. When finished, write `{report_path}` as JSON: \
{{"direction": "min" or "max", "before": <number>, "after": <number>, "unit": "<unit>", "metric": "<applies_to key in \
{metrics_path} that measures the objective>", "bound": <number or null>, "description": "<what the number measures>"}}. \
"after" must be recomputed from the final files, not estimated. The harness re-reads `metric` from the \
pre-optimization snapshot and the final metrics file; a wrong `before`/`after` will be rejected.

If you cannot find a better compliant design, say so and leave the files unchanged. The harness kept a copy of the \
deliverables from before this step and restores it if the gate fails or the objective did not improve. Reply with a \
short summary of the final design and the before and after values."""

RESTORED_NOTE = """The harness restored your deliverables to their pre-optimization state: {reason}. The files on disk \
are the compliant design from before the optimization step. Continue from that state and do not repeat the \
optimization."""

MODEL_SOLVE_HINT = """

PREFERRED WORKFLOW (model-then-solve): Instead of guessing a single hand-edited design, write `{model_path}` defining:
- `VARIABLES`: dict of `{{"name": {{"type": "float"|"int", "low": a, "high": b, "baseline": v0}}}}` or \
`{{"type": "choice", "choices": [...], "baseline": v0}}`
- `DIRECTION`: `"min"` or `"max"`
- `evaluate(x)`: returns `{{"objective": <float>, "metrics": <deliverable_metrics dict>}}` (and optional `"feasible": bool`)
- Optional `MONOTONICITY`: list of `{{"var": "<name>", "relation": "non_decreasing"|"non_increasing", "target": "objective"}}`
The harness will automatically run a pure-Python search over `evaluate(x)` against the frozen gate, sanity-check `evaluate(baseline)` \
and monotonicity, and return the winning `best_x` for you to materialize into the final deliverables."""

MODEL_SOLVE_NUDGE_PROMPT = """The objective has not improved yet and `{model_path}` was not written. \
Write `{model_path}` defining `VARIABLES`, `DIRECTION` (`"min"` or `"max"`), `evaluate(x)` returning \
`{{"objective": <float>, "metrics": <deliverable_metrics dict>}}`, and optional `MONOTONICITY` checks so the \
harness can run a pure-Python search against `{verify_path}`."""

MODEL_SOLVE_APPLY_PROMPT = """The harness ran a pure-Python search over `{model_path}` ({evals} evaluations, {feasible_evals} feasible) \
and found a feasible design improving the objective from {baseline_obj:g} to {best_obj:g}:
`best_x = {best_x_json}`

Materialize this exact `best_x` into your final deliverables and `{metrics_path}`, run `python3 {verify_path}` to verify \
the frozen gate on the real files, and write `{report_path}` with `"before": {baseline_obj:g}`, `"after"` recomputed \
from the final files, and `"metric"` naming the `applies_to` key that measures the objective."""


def validate_model_spec(variables: Any) -> tuple[bool, str]:
  """Validates a parametric model's VARIABLES schema."""
  if not isinstance(variables, dict) or not variables:
    return False, "VARIABLES must be a non-empty dict"
  for name, spec in variables.items():
    if not isinstance(name, str) or not name.strip():
      return False, "variable names must be non-empty strings"
    if not isinstance(spec, dict):
      return False, f"variable {name!r} spec must be a dict"
    vtype = str(spec.get("type") or "").strip().lower()
    if vtype in ("float", "int"):
      low = _finite_number(spec.get("low", spec.get("min")))
      high = _finite_number(spec.get("high", spec.get("max")))
      if low is None or high is None or low > high:
        return False, f"variable {name!r} has invalid bounds"
    elif vtype == "choice":
      choices = spec.get("choices")
      if not isinstance(choices, (list, tuple)) or not choices:
        return False, f"variable {name!r} choices must be non-empty"
    else:
      return False, f"variable {name!r} has unsupported type {vtype!r}"
  return True, ""


def sample_baseline(variables: dict[str, Any]) -> dict[str, Any]:
  """Extracts the baseline design vector from VARIABLES."""
  x0: dict[str, Any] = {}
  for name, spec in variables.items():
    vtype = str(spec.get("type") or "").strip().lower()
    if "baseline" in spec and spec["baseline"] is not None:
      val = spec["baseline"]
    elif "default" in spec and spec["default"] is not None:
      val = spec["default"]
    elif vtype == "choice":
      val = spec["choices"][0]
    else:
      low = float(spec.get("low", spec.get("min")))
      high = float(spec.get("high", spec.get("max")))
      val = 0.5 * (low + high)
    if vtype == "int":
      val = int(round(float(val)))
    elif vtype == "float":
      val = float(val)
    x0[name] = val
  return x0


def _extract_target_value(res: dict[str, Any], target: str) -> float | None:
  if target == "objective":
    return _finite_number(res.get("objective"))
  metrics = res.get("metrics")
  if isinstance(metrics, dict) and target in metrics:
    entry = metrics[target]
    if isinstance(entry, dict):
      return _finite_number(entry.get("value"))
    return _finite_number(entry)
  return None


def run_model_sanity_checks(
    variables: dict[str, Any],
    evaluate_fn: Callable[[dict[str, Any]], dict[str, Any]],
    direction: str = "min",
    expected_baseline: float | None = None,
    monotonicity: list[dict[str, Any]] | None = None,
    feasibility_fn: Callable[[dict[str, Any]], bool] | None = None,
    rel_tol: float = 1e-3,
) -> tuple[bool, list[str]]:
  """Runs oracle-free sanity checks on a worker-supplied parametric model."""
  ok, err = validate_model_spec(variables)
  if not ok:
    return False, [err]
  if direction not in ("min", "max"):
    return False, [f"invalid direction {direction!r}"]

  errors: list[str] = []
  x0 = sample_baseline(variables)
  try:
    res0 = evaluate_fn(dict(x0))
  except Exception as exc:
    return False, [f"evaluate(baseline) raised: {exc}"]
  if not isinstance(res0, dict):
    return False, ["evaluate(baseline) must return a dict"]

  obj0 = _finite_number(res0.get("objective"))
  if obj0 is None:
    errors.append("evaluate(baseline) returned non-finite or missing 'objective'")
  if expected_baseline is not None and obj0 is not None:
    tol = rel_tol * max(abs(expected_baseline), 1e-12)
    if abs(obj0 - expected_baseline) > tol:
      errors.append(
          f"evaluate(baseline)={obj0:g} does not match expected baseline "
          f"{expected_baseline:g}"
      )
  if res0.get("feasible") is False:
    errors.append("baseline design marked infeasible by evaluate(baseline)")
  elif feasibility_fn is not None and not feasibility_fn(res0):
    errors.append("baseline design failed frozen-gate feasibility check")

  for rule in monotonicity or []:
    if not isinstance(rule, dict):
      continue
    var = rule.get("var")
    rel = str(rule.get("relation") or "").strip().lower()
    target = str(rule.get("target") or "objective")
    if var not in variables or rel not in ("non_decreasing", "non_increasing"):
      continue
    spec = variables[var]
    vtype = str(spec.get("type") or "").strip().lower()
    x1 = dict(x0)
    if vtype == "choice":
      choices = spec["choices"]
      try:
        idx = list(choices).index(x0[var])
      except ValueError:
        idx = 0
      if idx + 1 >= len(choices):
        continue
      x1[var] = choices[idx + 1]
    else:
      low = float(spec.get("low", spec.get("min")))
      high = float(spec.get("high", spec.get("max")))
      step = 1 if vtype == "int" else 0.1 * (high - low)
      cand = x0[var] + step
      if cand > high:
        cand = x0[var] - step
        if cand < low:
          continue
        # Moved downward; swap comparison expectation by skipping or inverting.
        x1[var] = cand
        try:
          res1 = evaluate_fn(x1)
        except Exception as exc:
          errors.append(f"monotonicity check for {var!r} raised: {exc}")
          continue
        v0 = _extract_target_value(res0, target)
        v1 = _extract_target_value(res1, target)
        if v0 is not None and v1 is not None:
          eps = 1e-9 * max(abs(v0), abs(v1), 1.0)
          if rel == "non_decreasing" and v1 > v0 + eps:
            errors.append(f"monotonicity violated: decreasing {var} increased {target}")
          elif rel == "non_increasing" and v1 < v0 - eps:
            errors.append(f"monotonicity violated: decreasing {var} decreased {target}")
        continue
      x1[var] = int(round(cand)) if vtype == "int" else cand
    try:
      res1 = evaluate_fn(x1)
    except Exception as exc:
      errors.append(f"monotonicity check for {var!r} raised: {exc}")
      continue
    v0 = _extract_target_value(res0, target)
    v1 = _extract_target_value(res1, target)
    if v0 is not None and v1 is not None:
      eps = 1e-9 * max(abs(v0), abs(v1), 1.0)
      if rel == "non_decreasing" and v1 < v0 - eps:
        errors.append(f"monotonicity violated: increasing {var} decreased {target}")
      elif rel == "non_increasing" and v1 > v0 + eps:
        errors.append(f"monotonicity violated: increasing {var} increased {target}")

  return len(errors) == 0, errors


def optimize_parametric_model(
    variables: dict[str, Any],
    evaluate_fn: Callable[[dict[str, Any]], dict[str, Any]],
    direction: str = "min",
    feasibility_fn: Callable[[dict[str, Any]], bool] | None = None,
    max_evals: int = 1000,
    time_budget_sec: float = 10.0,
    seed: int = 42,
) -> dict[str, Any]:
  """Searches a parametric model in pure Python using the gate as feasibility oracle."""
  rng = random.Random(seed)
  start = time.monotonic()
  x0 = sample_baseline(variables)
  evals = 0
  feasible_evals = 0

  best_x: dict[str, Any] | None = None
  best_obj: float | None = None
  best_metrics: dict[str, Any] | None = None
  baseline_obj: float | None = None

  def _is_better(cand: float, inc: float | None) -> bool:
    if inc is None:
      return True
    return cand < inc if direction == "min" else cand > inc

  def _try_eval(x: dict[str, Any]) -> bool:
    nonlocal evals, feasible_evals, best_x, best_obj, best_metrics, baseline_obj
    if evals >= max_evals or (time.monotonic() - start) >= time_budget_sec:
      return False
    evals += 1
    try:
      res = evaluate_fn(dict(x))
    except Exception:
      return True
    if not isinstance(res, dict):
      return True
    obj = _finite_number(res.get("objective"))
    if obj is None:
      return True
    if evals == 1:
      baseline_obj = obj
    if res.get("feasible") is False:
      return True
    if feasibility_fn is not None and not feasibility_fn(res):
      return True
    feasible_evals += 1
    if _is_better(obj, best_obj):
      best_obj = obj
      best_x = dict(x)
      metrics = res.get("metrics")
      best_metrics = dict(metrics) if isinstance(metrics, dict) else None
    return True

  _try_eval(x0)

  # Phase 1: 1D coordinate sweep around baseline.
  names = list(variables.keys())
  for name in names:
    spec = variables[name]
    vtype = str(spec.get("type") or "").strip().lower()
    base = dict(best_x or x0)
    if vtype == "choice":
      for choice in spec["choices"]:
        cand = dict(base)
        cand[name] = choice
        if not _try_eval(cand):
          break
    else:
      low = float(spec.get("low", spec.get("min")))
      high = float(spec.get("high", spec.get("max")))
      steps = min(11, max(3, int(high - low) + 1)) if vtype == "int" else 11
      for i in range(steps):
        val = low + (high - low) * (i / max(1, steps - 1))
        cand = dict(base)
        cand[name] = int(round(val)) if vtype == "int" else val
        if not _try_eval(cand):
          break

  # Phase 2: Global random samples + decaying-radius local perturbations.
  while evals < max_evals and (time.monotonic() - start) < time_budget_sec:
    anchor = best_x or x0
    local = best_x is not None and rng.random() < 0.65
    progress = evals / max(1, max_evals)
    scale = max(0.05, 0.5 * (1.0 - progress))
    cand = dict(anchor)
    for name in names:
      if local and len(names) > 2 and rng.random() > 0.6:
        continue
      spec = variables[name]
      vtype = str(spec.get("type") or "").strip().lower()
      if vtype == "choice":
        cand[name] = rng.choice(spec["choices"])
      else:
        low = float(spec.get("low", spec.get("min")))
        high = float(spec.get("high", spec.get("max")))
        if local:
          span = (high - low) * scale
          val = float(anchor[name]) + rng.uniform(-span, span)
          val = max(low, min(high, val))
        else:
          val = rng.uniform(low, high)
        cand[name] = int(round(val)) if vtype == "int" else val
    if not _try_eval(cand):
      break

  improved = (
      baseline_obj is not None
      and best_obj is not None
      and objective_improved({
          "direction": direction,
          "before": baseline_obj,
          "after": best_obj,
      })
  )
  return {
      "direction": direction,
      "baseline_x": x0,
      "baseline_obj": baseline_obj,
      "best_x": best_x,
      "best_obj": best_obj,
      "best_metrics": best_metrics,
      "evals": evals,
      "feasible_evals": feasible_evals,
      "improved": improved,
  }


def build_model_solve_runner_script(
    model_path: str,
    verify_path: str,
    out_path: str,
    expected_baseline: float | None = None,
    max_evals: int = 1000,
    direction: str = "min",
) -> str:
  """Builds a self-contained Python runner to validate and solve `design_model.py`."""
  helpers = "\n\n".join(
      inspect.getsource(fn)
      for fn in (
          _finite_number,
          objective_improved,
          validate_model_spec,
          sample_baseline,
          _extract_target_value,
          run_model_sanity_checks,
          optimize_parametric_model,
      )
  )
  return f"""import importlib.util, json, math, os, random, tempfile, time
from typing import Any, Callable

{helpers}

def _load_module(name, path):
  spec = importlib.util.spec_from_file_location(name, path)
  mod = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(mod)
  return mod

model = _load_module("design_model", {model_path!r})
variables = getattr(model, "VARIABLES", None)
evaluate_fn = getattr(model, "evaluate", None)
model_dir = str(getattr(model, "DIRECTION", {direction!r}) or {direction!r}).strip().lower()
if model_dir not in ("min", "max"):
  model_dir = {direction!r}
monotonicity = getattr(model, "MONOTONICITY", None)

verify_mod = None
if {verify_path!r} and os.path.exists({verify_path!r}):
  verify_mod = _load_module("verify_spec_oracle", {verify_path!r})

tmp_fd, tmp_metrics = tempfile.mkstemp(prefix="model_metrics_", suffix=".json")
os.close(tmp_fd)
try:
  def _feasibility(res):
    if verify_mod is None:
      return True
    metrics = res.get("metrics")
    if not isinstance(metrics, dict):
      return False
    with open(tmp_metrics, "w", encoding="utf-8") as fh:
      json.dump(metrics, fh)
    verify_mod.METRICS_PATH = tmp_metrics
    errs, _checked = verify_mod.check_constraints()
    return len(errs) == 0

  if not callable(evaluate_fn):
    out = {{"sanity_ok": False, "sanity_errors": ["design_model.py missing callable evaluate(x)"]}}
  else:
    sanity_ok, sanity_errors = run_model_sanity_checks(
        variables,
        evaluate_fn,
        direction=model_dir,
        expected_baseline={expected_baseline!r},
        monotonicity=monotonicity,
        feasibility_fn=_feasibility if verify_mod is not None else None,
    )
    if not sanity_ok:
      out = {{"sanity_ok": False, "sanity_errors": sanity_errors}}
    else:
      out = optimize_parametric_model(
          variables,
          evaluate_fn,
          direction=model_dir,
          feasibility_fn=_feasibility if verify_mod is not None else None,
          max_evals={int(max_evals)},
      )
      out["sanity_ok"] = True
      out["sanity_errors"] = []
finally:
  try:
    os.remove(tmp_metrics)
  except OSError:
    pass

with open({out_path!r}, "w", encoding="utf-8") as fh:
  json.dump(out, fh, indent=2)
print(json.dumps(out))
"""
