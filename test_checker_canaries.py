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

"""Known-answer canaries for the deterministic deliverable checkers.

Each fixture is either a clean deliverable that must pass or a single-mutation
mutant that must fail with the named checker error. This catches a checker
that silently stops reading an artifact (the bug class behind the missing
whole-column CSV support).
"""

from __future__ import annotations

import json
import os
import tempfile
import unittest

import deliverable_extractors as de


class MetricCheckerCanaryTest(unittest.TestCase):
  def setUp(self):
    self.tmp = tempfile.TemporaryDirectory()
    self.addCleanup(self.tmp.cleanup)
    self.csv = self.path("cases.csv")
    with open(self.csv, "w", encoding="utf-8") as fh:
      fh.write("case,strength_psi\nA,4200\nB,4500\nC,3900\n")
    self.metrics = self.path("metrics.json")

  def path(self, name):
    return os.path.join(self.tmp.name, name)

  def declare(self, **overrides):
    entry = {
        "value": 3900,
        "unit": "psi",
        "reduce": "min",
        "inputs": [f"csv://{self.csv}?column=strength_psi"],
        "cross_check": {"value": 3900, "unit": "psi"},
    }
    entry.update(overrides)
    with open(self.metrics, "w", encoding="utf-8") as fh:
      json.dump({"strength": entry}, fh)
    return de.check_metrics_consistency(self.metrics)

  def test_clean_fixture_passes(self):
    self.assertEqual(self.declare(), [])

  def test_value_mutant_fails(self):
    errors = self.declare(value=4200)
    self.assertEqual(len(errors), 2, errors)
    self.assertTrue(any(e.startswith("METRIC MISMATCH") for e in errors))
    self.assertTrue(any("CROSS-CHECK MISMATCH" in e for e in errors))

  def test_wrong_reducer_mutant_fails(self):
    errors = self.declare(reduce="max", value=3900)
    self.assertEqual(len(errors), 1)
    self.assertIn("METRIC MISMATCH", errors[0])

  def test_missing_column_mutant_fails(self):
    errors = self.declare(
        inputs=[f"csv://{self.csv}?column=missing_psi"]
    )
    self.assertTrue(any("METRIC INPUT EXTRACTION FAILED" in e for e in errors))

  def test_unit_mutant_fails(self):
    data = self.path("strength.json")
    with open(data, "w", encoding="utf-8") as fh:
      json.dump({"strength": {"value": 3900, "unit": "psi"}}, fh)
    with open(self.metrics, "w", encoding="utf-8") as fh:
      json.dump({
          "strength": {
              "value": 3900,
              "unit": "kPa",
              "source_ref": f"json://{data}#strength",
          },
      }, fh)
    errors = de.check_metrics_consistency(self.metrics)
    self.assertEqual(len(errors), 1, errors)
    self.assertIn("METRIC UNIT MISMATCH", errors[0])

  def test_cross_check_mutant_fails(self):
    errors = self.declare(
        cross_check={"value": 3920, "unit": "psi"}
    )
    self.assertEqual(len(errors), 1)
    self.assertIn("METRIC CROSS-CHECK MISMATCH", errors[0])


class DeliverableSanityCanaryTest(unittest.TestCase):
  def setUp(self):
    self.tmp = tempfile.TemporaryDirectory()
    self.addCleanup(self.tmp.cleanup)

  def write(self, name, data, mode="w"):
    path = os.path.join(self.tmp.name, name)
    with open(path, mode) as fh:
      fh.write(data)
    return path

  def test_clean_csv_passes(self):
    path = self.write("clean.csv", "case,value\nA,12.5\n")
    self.assertEqual(de.sanity_check_deliverables([path]), [])

  def test_nonfinite_csv_mutant_fails(self):
    path = self.write("bad.csv", "case,value\nA,inf\n")
    errors = de.sanity_check_deliverables([path])
    self.assertTrue(any("Non-finite" in e for e in errors), errors)

  def test_corrupt_archive_mutant_fails(self):
    path = self.write("broken.zip", "not a zip", "w")
    errors = de.sanity_check_deliverables([path])
    self.assertTrue(any("INVALID ARCHIVE" in e for e in errors), errors)

  def test_good_archive_with_bad_member_fails(self):
    import zipfile

    path = os.path.join(self.tmp.name, "bundle.zip")
    with zipfile.ZipFile(path, "w") as zf:
      zf.writestr("table.csv", "row,value\nA,nan\n")
    errors = de.sanity_check_deliverables([path])
    self.assertTrue(any("Non-finite" in e for e in errors), errors)


if __name__ == "__main__":
  unittest.main()
