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


if __name__ == "__main__":
  unittest.main()
