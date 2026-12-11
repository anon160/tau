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

"""Tests for the pure optimization-round helpers."""

from __future__ import annotations

import json
import unittest

import optimization as opt


class DetectObjectiveTest(unittest.TestCase):
  def test_finds_the_sentence_with_the_goal(self):
    task = (
        "Size the feeders for the new lab. Voltage drop shall not exceed 3 %. "
        "Minimise the total installed cable cost."
    )
    self.assertEqual(
        opt.detect_objective(task), "Minimise the total installed cable cost."
    )

  def test_common_phrasings(self):
    for text in (
        "Select the cheapest compliant pump.",
        "Pick equipment that minimizes 25-year life-cycle cost.",
        "Find the lowest installed cost design.",
        "Route the tray as short as possible.",
        "Maximise usable floor area.",
        "Optimise the joist spacing.",
    ):
      self.assertTrue(opt.detect_objective(text), text)

  def test_limits_and_memos_are_not_objectives(self):
    for text in (
        "Concrete shall have a minimum compressive strength of 4000 psi.",
        "Provide a minimum 2 in clearance.",
        "Give me the corrected Section 2 subtotal and the revised bond figure.",
        "",
    ):
      self.assertEqual(opt.detect_objective(text), "", text)


class ParseReportTest(unittest.TestCase):
  def report(self, **overrides):
    data = {"direction": "min", "before": 100, "after": 80, "unit": "USD"}
    data.update(overrides)
    return json.dumps(data)

  def test_valid_report(self):
    parsed = opt.parse_objective_report(self.report(bound=70))
    self.assertEqual(parsed["direction"], "min")
    self.assertEqual((parsed["before"], parsed["after"]), (100.0, 80.0))
    self.assertEqual(parsed["bound"], 70.0)
    self.assertEqual(parsed["metric"], "")

  def test_metric_key_is_retained(self):
    parsed = opt.parse_objective_report(self.report(metric="installed_cost"))
    self.assertEqual(parsed["metric"], "installed_cost")

  def test_direction_aliases_and_fences(self):
    parsed = opt.parse_objective_report(
        "```json\n" + self.report(direction="Maximize") + "\n```"
    )
    self.assertEqual(parsed["direction"], "max")

  def test_unusable_reports_return_none(self):
    for raw in (
        "",
        "not json",
        "[1, 2]",
        self.report(direction="sideways"),
        self.report(before=None),
        self.report(after="cheap"),
        self.report(before=True),
        self.report(after=float("inf")),
        '{"direction": "min", "before": 1}',
    ):
      self.assertIsNone(opt.parse_objective_report(raw), raw)


class VerifyObjectiveReportTest(unittest.TestCase):
  REPORT = {
      "direction": "min",
      "before": 100.0,
      "after": 80.0,
      "unit": "USD",
      "metric": "installed_cost",
  }

  @staticmethod
  def metrics(value, unit="USD"):
    return {"installed_cost": {"value": value, "unit": unit}}

  def test_measured_values_replace_the_self_report(self):
    checked, note = opt.verify_objective_report(
        self.REPORT, self.metrics(120), self.metrics(90)
    )
    self.assertEqual((checked["before"], checked["after"]), (120.0, 90.0))
    self.assertIn("verified", note)

  def test_invented_improvement_is_overridden_by_the_measurement(self):
    report = dict(self.REPORT, before=100.0, after=1.0)
    checked, _ = opt.verify_objective_report(
        report, self.metrics(500), self.metrics(600)
    )
    self.assertFalse(opt.objective_improved(checked))

  def test_missing_metric_values_cannot_be_verified(self):
    checked, note = opt.verify_objective_report(self.REPORT, {}, self.metrics(80))
    self.assertIsNone(checked)
    self.assertIn("cannot verify", note)

  def test_non_numeric_metric_cannot_be_verified(self):
    checked, _ = opt.verify_objective_report(
        self.REPORT,
        self.metrics("unknown"),
        self.metrics(80),
    )
    self.assertIsNone(checked)

  def test_changed_unit_cannot_be_verified(self):
    checked, note = opt.verify_objective_report(
        self.REPORT, self.metrics(100, "USD"), self.metrics(80, "EUR")
    )
    self.assertIsNone(checked)
    self.assertIn("unit changed", note)

  def test_report_without_a_metric_stays_self_reported(self):
    report = dict(self.REPORT)
    report.pop("metric")
    checked, note = opt.verify_objective_report(report, {}, {})
    self.assertEqual(checked, report)
    self.assertIn("self-reported", note)


class ImprovementTest(unittest.TestCase):
  def make(self, direction, before, after):
    return {"direction": direction, "before": before, "after": after}

  def test_min_and_max(self):
    self.assertTrue(opt.objective_improved(self.make("min", 100, 99)))
    self.assertFalse(opt.objective_improved(self.make("min", 100, 101)))
    self.assertTrue(opt.objective_improved(self.make("max", 100, 101)))
    self.assertFalse(opt.objective_improved(self.make("max", 100, 99)))

  def test_ties_and_rounding_noise_are_not_improvements(self):
    self.assertFalse(opt.objective_improved(self.make("min", 100, 100)))
    self.assertFalse(opt.objective_improved(self.make("min", 100, 100 - 1e-9)))


class DecideKeepTest(unittest.TestCase):
  GOOD = {"direction": "min", "before": 100.0, "after": 80.0, "unit": "USD"}

  def test_keeps_when_compliant_and_better(self):
    keep, reason = opt.decide_keep([], self.GOOD)
    self.assertTrue(keep)
    self.assertIn("improved", reason)

  def test_gate_failure_always_reverts_even_if_objective_improved(self):
    keep, reason = opt.decide_keep(["[4.1] strength fails"], self.GOOD)
    self.assertFalse(keep)
    self.assertIn("gate failed", reason)

  def test_missing_report_reverts(self):
    keep, reason = opt.decide_keep([], None)
    self.assertFalse(keep)
    self.assertIn("no usable objective report", reason)

  def test_worse_objective_reverts(self):
    worse = dict(self.GOOD, after=120.0)
    keep, reason = opt.decide_keep([], worse)
    self.assertFalse(keep)
    self.assertIn("did not improve", reason)


class ShouldOptimizeTest(unittest.TestCase):
  def test_runs_with_objective_and_time(self):
    self.assertEqual(opt.should_optimize("minimise cost", 5000, 600, 600), (True, ""))

  def test_unlimited_time_runs(self):
    self.assertTrue(opt.should_optimize("minimise cost", None, 600, 600)[0])

  def test_skips_without_objective_time_or_when_disabled(self):
    self.assertFalse(opt.should_optimize("", 5000, 600, 600)[0])
    run, why = opt.should_optimize("minimise cost", 1000, 600, 600)
    self.assertFalse(run)
    self.assertIn("not enough time", why)
    self.assertFalse(opt.should_optimize("minimise cost", 5000, 600, 600, False)[0])


class PromptTest(unittest.TestCase):
  def test_prompt_formats_with_every_placeholder(self):
    text = opt.OPTIMIZE_PROMPT.format(
        objective="Minimise cost.", constraints_path="/c.json",
        metrics_path="/m.json", verify_path="/v.py", report_path="/r.json",
    )
    for needle in ("Minimise cost.", "/c.json", "/m.json", "/v.py", "/r.json"):
      self.assertIn(needle, text)
    self.assertNotIn("{", text.replace('{"direction"', "").split("```")[0]
                     .replace("<number>}", ""), "unfilled placeholder")
    hint = opt.MODEL_SOLVE_HINT.format(model_path="/tmp/design_model.py")
    self.assertIn("/tmp/design_model.py", hint)
    apply = opt.MODEL_SOLVE_APPLY_PROMPT.format(
        model_path="/tmp/design_model.py",
        evals=100,
        feasible_evals=80,
        baseline_obj=800.0,
        best_obj=410.0,
        best_x_json='{"t": 4.1}',
        metrics_path="/m.json",
        verify_path="/v.py",
        report_path="/r.json",
    )
    self.assertIn("410", apply)


class ParametricModelSolveTest(unittest.TestCase):
  def test_validate_model_spec(self):
    ok, _ = opt.validate_model_spec({
        "t": {"type": "float", "low": 1.0, "high": 5.0},
        "n": {"type": "int", "low": 1, "high": 4},
        "mat": {"type": "choice", "choices": ["A", "B"]},
    })
    self.assertTrue(ok)
    self.assertFalse(opt.validate_model_spec({})[0])
    self.assertFalse(
        opt.validate_model_spec({"t": {"type": "float", "low": 5, "high": 1}})[0]
    )

  def test_sanity_checks_catch_baseline_mismatch_and_monotonicity(self):
    variables = {
        "thickness": {"type": "float", "low": 1.0, "high": 10.0, "baseline": 5.0}
    }
    def good_eval(x):
      return {
          "objective": 100.0 * x["thickness"],
          "metrics": {"stress": {"value": 1000.0 / x["thickness"], "unit": "psi"}},
      }
    ok, errs = opt.run_model_sanity_checks(
        variables,
        good_eval,
        direction="min",
        expected_baseline=500.0,
        monotonicity=[
            {"var": "thickness", "relation": "non_decreasing", "target": "objective"},
            {"var": "thickness", "relation": "non_increasing", "target": "stress"},
        ],
    )
    self.assertTrue(ok, errs)

    ok_bad_base, errs_base = opt.run_model_sanity_checks(
        variables, good_eval, expected_baseline=999.0
    )
    self.assertFalse(ok_bad_base)
    self.assertTrue(any("expected baseline" in e for e in errs_base))

    ok_bad_mono, errs_mono = opt.run_model_sanity_checks(
        variables,
        good_eval,
        monotonicity=[
            {"var": "thickness", "relation": "non_increasing", "target": "objective"}
        ],
    )
    self.assertFalse(ok_bad_mono)
    self.assertTrue(any("monotonicity violated" in e for e in errs_mono))

  def test_optimize_parametric_model_respects_feasibility_oracle(self):
    variables = {
        "thickness": {"type": "float", "low": 1.0, "high": 10.0, "baseline": 8.0},
        "grade": {"type": "choice", "choices": ["std", "high"], "baseline": "std"},
    }
    def eval_fn(x):
      mult = 1.0 if x["grade"] == "std" else 1.2
      strength = 1000.0 * x["thickness"] * mult
      cost = 100.0 * x["thickness"] * (1.0 if x["grade"] == "std" else 1.5)
      return {"objective": cost, "metrics": {"strength": strength}}

    res = opt.optimize_parametric_model(
        variables,
        eval_fn,
        direction="min",
        feasibility_fn=lambda r: r["metrics"]["strength"] >= 4000.0,
        max_evals=400,
    )
    self.assertTrue(res["improved"])
    self.assertEqual(res["baseline_obj"], 800.0)
    self.assertGreaterEqual(res["best_metrics"]["strength"], 4000.0)
    self.assertLess(res["best_obj"], 430.0)


if __name__ == "__main__":
  unittest.main()
