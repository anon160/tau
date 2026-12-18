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

"""Tests for deliverable metric extraction and the frozen-script embedding."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
import zipfile
from unittest import mock

import deliverable_extractors as de
import spec_constraints as sc


class ParseNumberTest(unittest.TestCase):
  def test_plain_and_formatted_numbers(self):
    self.assertEqual(de._parse_number(4000), 4000.0)
    self.assertEqual(de._parse_number("3,000 psi"), 3000.0)
    self.assertEqual(de._parse_number("-2.5e2 kPa"), -250.0)

  def test_fractions_and_mixed_numbers(self):
    self.assertAlmostEqual(de._parse_number("1/4 in"), 0.25)
    self.assertAlmostEqual(de._parse_number("1 1/4 in"), 1.25)
    self.assertAlmostEqual(de._parse_number("-1/2"), -0.5)

  def test_ranges_are_rejected_not_truncated(self):
    for text in ("10-15 mm", "10 to 15 mm", "10\u201315 mm"):
      with self.assertRaises(ValueError, msg=text):
        de._parse_number(text)

  def test_negative_number_is_not_a_range(self):
    self.assertEqual(de._parse_number("-5 mm"), -5.0)

  def test_no_number(self):
    with self.assertRaises(ValueError):
      de._parse_number("n/a")


class FileExtractionTest(unittest.TestCase):
  def setUp(self):
    self.tmp = tempfile.TemporaryDirectory()
    self.addCleanup(self.tmp.cleanup)

  def path(self, name):
    return os.path.join(self.tmp.name, name)

  def test_json_value_and_unit(self):
    with open(self.path("m.json"), "w") as fh:
      json.dump({"a": {"b": [{"value": 12.5, "unit": "kPa"}]}}, fh)
    value, unit = de.extract_from_source_ref(f"json://{self.path('m.json')}#a.b.0")
    self.assertEqual((value, unit), (12.5, "kPa"))

  def test_json_missing_path_raises(self):
    with open(self.path("m.json"), "w") as fh:
      json.dump({"a": 1}, fh)
    with self.assertRaises(KeyError):
      de.extract_from_source_ref(f"json://{self.path('m.json')}#a.b")

  def test_csv_row_and_column(self):
    with open(self.path("t.csv"), "w") as fh:
      fh.write("item,load,span\nbeam1,10,4\nbeam2,20,6\n")
    value, _ = de.extract_from_source_ref(
        f"csv://{self.path('t.csv')}?row=beam2&col=span"
    )
    self.assertEqual(value, 6.0)

  def test_missing_file_is_reported(self):
    with self.assertRaises(FileNotFoundError):
      de.extract_from_source_ref(f"json://{self.path('nope.json')}#a")

  @unittest.skipIf(de._opt_import("openpyxl") is None, "openpyxl not installed")
  def test_xlsx_value_and_uncached_formula_message(self):
    import openpyxl

    wb = openpyxl.Workbook()
    ws = wb.active
    ws["A1"] = 5
    ws["A2"] = "=A1*2"  # written by openpyxl, so it has no cached result
    wb.save(self.path("x.xlsx"))
    value, _ = de.extract_from_source_ref(
        f"xlsx://{self.path('x.xlsx')}#{ws.title}!A1"
    )
    self.assertEqual(value, 5.0)
    with self.assertRaises(ValueError) as ctx:
      de.extract_from_source_ref(f"xlsx://{self.path('x.xlsx')}#{ws.title}!A2")
    self.assertIn("formula", str(ctx.exception))
    self.assertIn("Recalculate", str(ctx.exception))


class EmbeddedExtractorsTest(unittest.TestCase):
  """The frozen script must not depend on a module the worker can edit."""

  def run_script(self, script, workdir, env_extra):
    script_path = os.path.join(workdir, "verify_spec.py")
    with open(script_path, "w", encoding="utf-8") as fh:
      fh.write(script)
    env = dict(os.environ)
    env.update(env_extra)
    proc = subprocess.run(
        [sys.executable, script_path],
        capture_output=True, text=True, env=env, timeout=30, cwd=workdir,
    )
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    return proc, payload

  def test_source_ref_is_read_through_embedded_extractors(self):
    with tempfile.TemporaryDirectory() as tmp:
      data = os.path.join(tmp, "out.json")
      with open(data, "w") as fh:
        json.dump({"strength": 4500}, fh)
      # A look-alike module planted beside the script claims everything is 9999.
      with open(os.path.join(tmp, "deliverable_extractors.py"), "w") as fh:
        fh.write("def extract_from_source_ref(ref):\n  return 9999.0, None\n"
                 "def sanity_check_deliverables(paths):\n  return []\n")
      constraint = sc.normalize_constraint({
          "source_doc": "spec.pdf", "clause": "4.1",
          "quantity": "compressive strength", "unit": "psi",
          "operator": "<=", "threshold": 5000,
          "applies_to": "compressive_strength",
          "source_ref": f"json://{data}#strength",
      })
      script = sc.generate_verify_script([constraint], [])
      proc, payload = self.run_script(
          script, tmp,
          {"VERIFY_METRICS_PATH": os.path.join(tmp, "none.json"),
           "VERIFY_METRICS_TEMPLATE": os.path.join(tmp, "t.json")},
      )
      # 4500 <= 5000 passes; the planted 9999 would have failed.
      self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
      self.assertTrue(payload["passed"])

  def test_frozen_script_recomputes_cross_check(self):
    with tempfile.TemporaryDirectory() as tmp:
      data = os.path.join(tmp, "out.json")
      with open(data, "w") as fh:
        json.dump({"strength": 4500}, fh)
      metrics = os.path.join(tmp, "metrics.json")
      good = {
          "strength": {
              "value": 4500,
              "unit": "psi",
              "source_ref": f"json://{data}#strength",
              "cross_check": {"value": 4500, "unit": "psi"},
          }
      }
      with open(metrics, "w") as fh:
        json.dump(good, fh)
      script = sc.generate_verify_script([], [])
      env = {"VERIFY_METRICS_PATH": metrics,
             "VERIFY_METRICS_TEMPLATE": os.path.join(tmp, "t.json")}
      proc, payload = self.run_script(script, tmp, env)
      self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
      self.assertTrue(payload["passed"])
      good["strength"]["cross_check"]["value"] = 9999
      with open(metrics, "w") as fh:
        json.dump(good, fh)
      proc, payload = self.run_script(script, tmp, env)
      self.assertNotEqual(proc.returncode, 0)
      self.assertTrue(any("CROSS-CHECK MISMATCH" in e
                          for e in payload["errors"]), payload)

  def test_script_embeds_the_extractor_source(self):
    constraint = sc.normalize_constraint({
        "source_doc": "s", "clause": "1", "quantity": "q", "unit": "psi",
        "operator": ">=", "threshold": 1, "applies_to": "q",
    })
    script = sc.generate_verify_script([constraint], [])
    self.assertIn("extract_from_source_ref", script)
    self.assertNotIn("__DEXT_SOURCE__", script)


class ArchiveExpansionTest(unittest.TestCase):
  """A zipped bundle is held to the same checks as the files it contains."""

  def setUp(self):
    self.tmp = tempfile.TemporaryDirectory()
    self.addCleanup(self.tmp.cleanup)

  def make_zip(self, name, members):
    path = os.path.join(self.tmp.name, name)
    with zipfile.ZipFile(path, "w") as zf:
      for arcname, data in members.items():
        zf.writestr(arcname, data)
    return path

  def test_members_are_expanded(self):
    bundle = self.make_zip("submission.zip", {
        "costs.csv": "item,total\nsteel,12.5\n",
        "notes.md": "all good\n",
    })
    members, errors = de.expand_archives([bundle])
    self.assertEqual(errors, [])
    self.assertEqual(
        sorted(os.path.basename(p) for p in members),
        ["costs.csv", "notes.md"],
    )

  def test_non_finite_member_value_fails_sanity(self):
    bundle = self.make_zip("submission.zip", {
        "costs.csv": "item,total\nsteel,inf\n",
    })
    errors = de.sanity_check_deliverables([bundle])
    self.assertTrue(any("Non-finite" in e for e in errors), errors)

  def test_clean_bundle_passes_sanity(self):
    bundle = self.make_zip("submission.zip", {
        "costs.csv": "item,total\nsteel,12.5\n",
    })
    self.assertEqual(de.sanity_check_deliverables([bundle]), [])

  def test_member_errors_are_not_duplicated(self):
    bundle = self.make_zip("submission.zip", {"costs.csv": "a\nnan\n"})
    members, _ = de.expand_archives([bundle])
    errors = de.sanity_check_deliverables([bundle] + members)
    self.assertEqual(len(errors), len(set(errors)))

  def test_empty_archive_is_reported(self):
    bundle = self.make_zip("empty.zip", {})
    errors = de.sanity_check_deliverables([bundle])
    self.assertTrue(any("EMPTY ARCHIVE" in e for e in errors), errors)

  def test_path_traversal_member_is_rejected(self):
    bundle = self.make_zip("evil.zip", {"../escape.csv": "a\n1\n"})
    _, errors = de.expand_archives([bundle])
    self.assertTrue(any("UNSAFE ARCHIVE MEMBER" in e for e in errors), errors)
    self.assertFalse(os.path.exists(os.path.join(self.tmp.name, "..", "escape.csv")))

  def test_loose_files_are_unaffected(self):
    plain = os.path.join(self.tmp.name, "plain.csv")
    with open(plain, "w", encoding="utf-8") as fh:
      fh.write("a,b\n1,2\n")
    self.assertEqual(de.sanity_check_deliverables([plain]), [])


class NonFiniteXlsxTest(unittest.TestCase):
  """A cost that went non-finite must be caught before the verifier sees it."""

  def workbook(self, tmp, name="schedule.xlsx"):
    openpyxl = de._opt_import("openpyxl")
    if openpyxl is None:
      self.skipTest("openpyxl not installed")
    path = os.path.join(tmp, name)
    wb = openpyxl.Workbook()
    ws = wb.active
    ws["A1"] = "installed_cost"
    ws["B1"] = "inf"
    wb.save(path)
    return path

  def test_infinite_text_cell_is_reported(self):
    with tempfile.TemporaryDirectory() as tmp:
      path = self.workbook(tmp)
      errors = de.sanity_check_deliverables([path])
      self.assertTrue(any("Non-finite" in e for e in errors), errors)

  def test_unreadable_workbook_is_reported_not_skipped(self):
    with tempfile.TemporaryDirectory() as tmp:
      path = self.workbook(tmp)
      # A numeric cell holding `inf` is legal XML but not a legal number.
      patched = os.path.join(tmp, "patched.xlsx")
      sheet_xml = (
          b'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
          b'<worksheet xmlns="http://schemas.openxmlformats.org/'
          b'spreadsheetml/2006/main"><sheetData><row r="1">'
          b'<c r="A1" t="inlineStr"><is><t>cost</t></is></c>'
          b'<c r="B1" t="n"><v>inf</v></c>'
          b"</row></sheetData></worksheet>"
      )
      with zipfile.ZipFile(path) as zin, zipfile.ZipFile(patched, "w") as zout:
        for item in zin.infolist():
          data = zin.read(item.filename)
          if item.filename == "xl/worksheets/sheet1.xml":
            data = sheet_xml
          zout.writestr(item, data)
      errors = de.sanity_check_deliverables([patched])
      self.assertTrue(any("Could not inspect" in e for e in errors), errors)


class IfcSanityTest(unittest.TestCase):

  def _step(self, rep_ref: str) -> str:
    return (
        "ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('IFC4'));\nENDSEC;\nDATA;\n"
        "#1=IFCPROJECT('1',$,'p',$,$,$,$,$,#2);\n"
        "#2=IFCUNITASSIGNMENT((#3));\n"
        "#3=IFCSIUNIT(*,.LENGTHUNIT.,$,.METRE.);\n"
        f"#4=IFCSHAPEREPRESENTATION($,'Body','SweptSolid',({rep_ref}));\n"
        "#5=IFCEXTRUDEDAREASOLID($,$,$,8.0);\n"
        "ENDSEC;\nEND-ISO-10303-21;\n"
    )

  def test_valid_ifc_step_passes_stdlib_check(self):
    with tempfile.TemporaryDirectory() as tmp:
      p = os.path.join(tmp, "ok.ifc")
      with open(p, "w") as fh:
        fh.write(self._step("#5"))
      self.assertEqual(de._check_ifc_step_stdlib(p), [])

  def test_unprefixed_entity_ref_and_undefined_ref_caught(self):
    with tempfile.TemporaryDirectory() as tmp:
      p = os.path.join(tmp, "bad.ifc")
      with open(p, "w") as fh:
        fh.write(self._step("5"))
      errs = de._check_ifc_step_stdlib(p)
      self.assertTrue(any("unprefixed entity reference" in e for e in errs), errs)

      p2 = os.path.join(tmp, "dangling.ifc")
      with open(p2, "w") as fh:
        fh.write(self._step("#999"))
      errs2 = de._check_ifc_step_stdlib(p2)
      self.assertTrue(any("undefined #999" in e for e in errs2), errs2)

  def test_comments_and_quoted_semicolons_ignored(self):
    body = "\n".join([
        "ISO-10303-21;",
        "HEADER;",
        "FILE_DESCRIPTION(('ViewDefinition [CoordinationView]'),'2;1');",
        "FILE_NAME('m.ifc','2026-01-01',('a'),('b'),'','','');",
        "FILE_SCHEMA(('IFC4'));",
        "ENDSEC;",
        "DATA;",
        "/* header comment; #99=BAD(; */",
        "#1=IFCPROJECT('id',#2,'Wall A; north face',$,$,$,$,$,#3);",
        "#2=IFCOWNERHISTORY($,$,$,.ADDED.,$,$,$,0);",
        "#3=IFCUNITASSIGNMENT((#4));",
        "#4=IFCSIUNIT(*,.LENGTHUNIT.,$,.METRE.);",
        "ENDSEC;",
        "END-ISO-10303-21;",
    ])
    with tempfile.TemporaryDirectory() as tmp:
      p = os.path.join(tmp, "ok.ifc")
      with open(p, "w") as fh:
        fh.write(body)
      errs = de._check_ifc_step_stdlib(p)
      self.assertEqual(errs, [])


class IfcExpressValidationTest(unittest.TestCase):
  @staticmethod
  def _fake_validate(statements, seen=None):
    class FakeValidate:

      @staticmethod
      def json_logger():
        return type("Logger", (), {"statements": statements})()

      @staticmethod
      def validate(model, logger, express_rules=False):
        if seen is not None:
          seen.append(express_rules)

    return FakeValidate

  def test_express_violations_are_summarized(self):
    seen = []
    fake = self._fake_validate(
        [
            {"level": "error", "message": "rule one violated"},
            {"level": "error", "message": "rule two violated"},
            {"level": "warning", "message": "minor"},
        ],
        seen,
    )
    with mock.patch.object(de, "_opt_module", return_value=fake):
      errors = de._ifc_express_errors(object(), "/tmp/model.ifc")
    self.assertEqual(seen, [True])
    self.assertEqual(len(errors), 1)
    self.assertIn("2 EXPRESS violation(s)", errors[0])
    self.assertIn("rule one violated", errors[0])
    self.assertIn("(and 1 more)", errors[0])

  def test_clean_model_reports_nothing(self):
    fake = self._fake_validate([{"level": "warning", "message": "minor"}])
    with mock.patch.object(de, "_opt_module", return_value=fake):
      self.assertEqual(de._ifc_express_errors(object(), "m.ifc"), [])

  def test_missing_validator_is_not_a_failure(self):
    with mock.patch.object(de, "_opt_module", return_value=None):
      self.assertEqual(de._ifc_express_errors(object(), "m.ifc"), [])

  def test_crashing_validator_is_not_a_failure(self):
    class FakeValidate:

      @staticmethod
      def json_logger():
        return type("Logger", (), {"statements": []})()

      @staticmethod
      def validate(model, logger, express_rules=False):
        raise RuntimeError("unsupported schema")

    with mock.patch.object(de, "_opt_module", return_value=FakeValidate):
      self.assertEqual(de._ifc_express_errors(object(), "m.ifc"), [])

  def test_old_validate_signature_is_supported(self):
    seen = []

    class FakeValidate:

      @staticmethod
      def json_logger():
        return type(
            "Logger", (), {"statements": [{"level": "error", "message": "bad"}]}
        )()

      @staticmethod
      def validate(model, logger):
        seen.append("two-arg")

    with mock.patch.object(de, "_opt_module", return_value=FakeValidate):
      errors = de._ifc_express_errors(object(), "m.ifc")
    self.assertEqual(seen, ["two-arg"])
    self.assertIn("1 EXPRESS violation", errors[0])

  def test_large_model_skips_express_validation(self):
    calls = []

    class FakeModel:

      def by_type(self, name):
        return [object()]

    class FakeIfc:

      @staticmethod
      def open(path):
        return FakeModel()

    def fake_import(name):
      return FakeIfc if name == "ifcopenshell" else None

    def fake_express(model, path):
      calls.append(path)
      return []

    with tempfile.TemporaryDirectory() as tmp:
      big = os.path.join(tmp, "big.ifc")
      with open(big, "wb") as fh:
        fh.truncate(de.IFC_EXPRESS_MAX_BYTES + 1)
      small = os.path.join(tmp, "small.ifc")
      with open(small, "wb") as fh:
        fh.write(b"ISO-10303-21;\nEND-ISO-10303-21;\n")
      with mock.patch.object(de, "_opt_import", side_effect=fake_import):
        with mock.patch.object(
            de, "_ifc_express_errors", side_effect=fake_express
        ):
          self.assertEqual(de.sanity_check_deliverables([big]), [])
          de.sanity_check_deliverables([small])
    self.assertEqual(calls, [small])


class MetricsConsistencyTest(unittest.TestCase):
  """Self-reported metrics are recomputed from the deliverables that hold them."""

  def setUp(self):
    self.tmp = tempfile.TemporaryDirectory()
    self.addCleanup(self.tmp.cleanup)

  def write_json(self, name, data):
    path = os.path.join(self.tmp.name, name)
    with open(path, "w", encoding="utf-8") as fh:
      json.dump(data, fh)
    return path

  def test_direct_source_ref_matches_or_fails(self):
    data = self.write_json("out.json", {"strength": 4500})
    metrics = self.write_json("metrics.json", {
        "strength": {
            "value": 4500,
            "unit": "psi",
            "source_ref": f"json://{data}#strength",
        },
    })
    self.assertEqual(de.check_metrics_consistency(metrics), [])
    self.write_json("metrics.json", {
        "strength": {
            "value": 3000,
            "unit": "psi",
            "source_ref": f"json://{data}#strength",
        },
    })
    errors = de.check_metrics_consistency(metrics)
    self.assertEqual(len(errors), 1)
    self.assertIn("METRIC MISMATCH", errors[0])

  def test_sum_reduce_recomputes_from_rows(self):
    csv_path = os.path.join(self.tmp.name, "schedule.csv")
    with open(csv_path, "w", encoding="utf-8") as fh:
      fh.write("item,cost\nsteel,100\nconcrete,250\n")
    good = self.write_json("metrics.json", {
        "installed_cost": {
            "value": 350,
            "unit": "USD",
            "reduce": "sum",
            "inputs": [
                f"csv://{csv_path}?row=steel&col=cost",
                f"csv://{csv_path}?row=concrete&col=cost",
            ],
        },
    })
    self.assertEqual(de.check_metrics_consistency(good), [])
    self.write_json("metrics.json", {
        "installed_cost": {
            "value": 300,
            "unit": "USD",
            "reduce": "sum",
            "inputs": [
                f"csv://{csv_path}?row=steel&col=cost",
                f"csv://{csv_path}?row=concrete&col=cost",
            ],
        },
    })
    errors = de.check_metrics_consistency(good)
    self.assertEqual(len(errors), 1)
    self.assertIn("sum of 2 value(s) from 2 input(s) is 350", errors[0])

  def test_column_ref_reduces_every_row(self):
    csv_path = os.path.join(self.tmp.name, "strengths.csv")
    with open(csv_path, "w", encoding="utf-8") as fh:
      fh.write("case,strength_psi\nA,4200\nB,4500\nC,3900\n")
    metrics = self.write_json("metrics.json", {
        "compressive_strength": {
            "value": 3900,
            "unit": "psi",
            "reduce": "min",
            "inputs": [f"csv://{csv_path}?column=strength_psi"],
        },
    })
    self.assertEqual(de.check_metrics_consistency(metrics), [])
    self.write_json("metrics.json", {
        "compressive_strength": {
            "value": 4200,
            "unit": "psi",
            "reduce": "min",
            "inputs": [f"csv://{csv_path}?column=strength_psi"],
        },
    })
    errors = de.check_metrics_consistency(metrics)
    self.assertEqual(len(errors), 1)
    self.assertIn("min of 3 value(s) from 1 input(s) is 3900", errors[0])

  def test_relative_source_ref_resolves_against_base_dir(self):
    os.makedirs(os.path.join(self.tmp.name, "output"), exist_ok=True)
    csv_path = os.path.join(self.tmp.name, "output", "strengths.csv")
    with open(csv_path, "w", encoding="utf-8") as fh:
      fh.write("case,strength_psi\nA,4200\nB,3900\n")
    metrics = self.write_json("metrics.json", {
        "compressive_strength": {
            "value": 3900,
            "unit": "psi",
            "reduce": "min",
            "inputs": ["csv://output/strengths.csv?column=strength_psi"],
        },
    })
    self.assertEqual(
        de.check_metrics_consistency(metrics, base_dir=self.tmp.name), []
    )

  def test_max_reduce_and_unit_mismatch(self):
    csv_path = os.path.join(self.tmp.name, "loads.csv")
    with open(csv_path, "w", encoding="utf-8") as fh:
      fh.write("case,load\nA,10\nB,25\n")
    metrics = self.write_json("metrics.json", {
        "governing_load": {
            "value": 25,
            "unit": "kN",
            "reduce": "max",
            "inputs": [
                f"csv://{csv_path}?row=A&col=load",
                f"csv://{csv_path}?row=B&col=load",
            ],
        },
    })
    self.assertEqual(de.check_metrics_consistency(metrics), [])
    data = self.write_json("load.json", {"load": {"value": 25, "unit": "kN"}})
    self.write_json("metrics.json", {
        "governing_load": {
            "value": 25,
            "unit": "N",
            "source_ref": f"json://{data}#load",
        },
    })
    errors = de.check_metrics_consistency(metrics)
    self.assertEqual(len(errors), 1)
    self.assertIn("METRIC UNIT MISMATCH", errors[0])

  def test_invalid_declarations_are_reported(self):
    metrics = self.write_json("metrics.json", {
        "bad_op": {"value": 1, "reduce": "median", "inputs": ["csv://x"]},
        "no_inputs": {"value": 1, "reduce": "sum", "inputs": []},
        "both": {"value": 1, "source_ref": "json://x#a", "reduce": "sum",
                 "inputs": ["json://x#a"]},
    })
    errors = de.check_metrics_consistency(metrics)
    self.assertEqual(len(errors), 3)

  def test_cross_check_value_agrees_or_fails(self):
    metrics = self.write_json("metrics.json", {
        "strength": {
            "value": 3900,
            "unit": "psi",
            "cross_check": {"value": 3900, "unit": "psi"},
        },
    })
    self.assertEqual(de.check_metrics_consistency(metrics), [])
    self.write_json("metrics.json", {
        "strength": {
            "value": 3900,
            "unit": "psi",
            "cross_check": {"value": 3920, "unit": "psi"},
        },
    })
    errors = de.check_metrics_consistency(metrics)
    self.assertEqual(len(errors), 1)
    self.assertIn("METRIC CROSS-CHECK MISMATCH", errors[0])

  def test_cross_check_second_source_ref_is_recomputed(self):
    csv_path = os.path.join(self.tmp.name, "cases.csv")
    with open(csv_path, "w", encoding="utf-8") as fh:
      fh.write("case,strength_psi\nA,4200\nB,3900\n")
    data = self.write_json("summary.json", {"strength": 3900})
    metrics = self.write_json("metrics.json", {
        "strength": {
            "value": 3900,
            "unit": "psi",
            "reduce": "min",
            "inputs": [f"csv://{csv_path}?column=strength_psi"],
            "cross_check": {
                "value": 3900,
                "unit": "psi",
                "source_ref": f"json://{data}#strength",
            },
        },
    })
    self.assertEqual(de.check_metrics_consistency(metrics), [])
    # The alternate source says 4100, so the cross-check must fail even
    # though the primary value still matches its own derivation.
    self.write_json("summary.json", {"strength": 4100})
    errors = de.check_metrics_consistency(metrics)
    # The alternate source now disagrees with both its declared value and the
    # primary derivation.
    self.assertEqual(len(errors), 2, errors)
    self.assertTrue(all("CROSS-CHECK MISMATCH" in e for e in errors), errors)

  def test_cross_check_tolerance_and_unit_rules(self):
    data = self.write_json("approx.json", {"strength": 3905})
    metrics = self.write_json("metrics.json", {
        "strength": {
            "value": 3900,
            "unit": "psi",
            "rtol": 0.01,
            "cross_check": {
                "value": 3905,
                "unit": "psi",
                "source_ref": f"json://{data}#strength",
            },
        },
    })
    self.assertEqual(de.check_metrics_consistency(metrics), [])

    metrics = self.write_json("metrics.json", {
        "strength": {
            "value": 3900,
            "unit": "psi",
            "cross_check": {"value": 3900, "unit": "kPa"},
        },
    })
    errors = de.check_metrics_consistency(metrics)
    self.assertEqual(len(errors), 1)
    self.assertIn("CROSS-CHECK UNIT MISMATCH", errors[0])

    metrics = self.write_json("metrics.json", {
        "strength": {
            "value": 3900,
            "unit": "psi",
            "cross_check": {"value": 3910, "unit": "psi", "atol": 0.5},
        },
    })
    errors = de.check_metrics_consistency(metrics)
    self.assertEqual(len(errors), 1)
    self.assertIn("METRIC CROSS-CHECK MISMATCH", errors[0])

  def test_cross_check_invalid_declarations(self):
    metrics = self.write_json("metrics.json", {
        "not_object": {"value": 1, "cross_check": 2},
        "no_primary": {"cross_check": {"value": 2}},
        "empty": {"value": 1, "cross_check": {}},
        "bad_tol": {
            "value": 1,
            "cross_check": {"value": 1, "rtol": -1},
        },
        "bad_both": {
            "value": 1,
            "cross_check": {
                "value": 1,
                "source_ref": "json://x#a",
                "reduce": "sum",
                "inputs": ["json://x#a"],
            },
        },
    })
    errors = de.check_metrics_consistency(metrics)
    self.assertEqual(len(errors), 5, errors)
    self.assertTrue(any("cross_check must be an object" in e for e in errors))
    self.assertTrue(any("cross_check requires a primary value" in e
                        for e in errors))
    self.assertTrue(any("requires value, source_ref, or reduce" in e
                        for e in errors))
    self.assertTrue(any("rtol/atol must be finite" in e for e in errors))
    self.assertTrue(any("not both" in e for e in errors))


if __name__ == "__main__":
  unittest.main()
