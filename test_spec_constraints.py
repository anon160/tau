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

"""Tests for the deterministic spec-constraint module."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest

import spec_constraints as sc


def make_constraint(**overrides):
  """Builds a normalized constraint for tests."""
  item = {
      "source_doc": "spec.pdf",
      "clause": "4.1",
      "quantity": "compressive strength",
      "unit": "psi",
      "operator": ">=",
      "threshold": 4000,
      "applies_to": "compressive_strength",
  }
  item.update(overrides)
  return sc.normalize_constraint(item)


def run_generated_script(script_text, metrics, metrics_missing=False):
  """Runs a generated script in a temp dir with isolated metric paths."""
  with tempfile.TemporaryDirectory() as tmp:
    script_path = os.path.join(tmp, "verify_spec.py")
    metrics_path = os.path.join(tmp, "metrics.json")
    template_path = os.path.join(tmp, "template.json")
    with open(script_path, "w", encoding="utf-8") as fh:
      fh.write(script_text)
    if not metrics_missing:
      with open(metrics_path, "w", encoding="utf-8") as fh:
        json.dump(metrics, fh)
    env = dict(os.environ)
    env["VERIFY_METRICS_PATH"] = metrics_path
    env["VERIFY_METRICS_TEMPLATE"] = template_path
    proc = subprocess.run(
        [sys.executable, script_path],
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
    )
    payload = None
    for line in reversed(proc.stdout.splitlines()):
      try:
        payload = json.loads(line)
        break
      except Exception:
        continue
    template = None
    if os.path.isfile(template_path):
      with open(template_path, "r", encoding="utf-8") as fh:
        template = json.load(fh)
    return proc, payload, template


class UnitAliasTest(unittest.TestCase):
  def test_case_insensitive_aliases(self):
    self.assertEqual(sc.canonical_unit("KPA"), "kPa")
    self.assertEqual(sc.canonical_unit("PSI"), "psi")
    self.assertEqual(sc.canonical_unit("GPM"), "gpm")
    self.assertEqual(sc.canonical_unit("DEGC"), "degC")
    self.assertEqual(sc.canonical_unit("DEGF"), "degF")
    self.assertEqual(sc.canonical_unit("PSF"), "psf")

  def test_unknown_unit_is_preserved(self):
    self.assertEqual(sc.canonical_unit("furlong"), "furlong")

  def test_affine_temperature(self):
    scale, offset = sc.conversion_affine("degC", "kelvin")
    self.assertAlmostEqual(scale, 1.0)
    self.assertAlmostEqual(offset, 273.15)
    self.assertAlmostEqual(30 * scale + offset, 303.15)

    scale, offset = sc.conversion_affine("degF", "kelvin")
    self.assertAlmostEqual(scale, 5.0 / 9.0, places=9)
    self.assertAlmostEqual(offset, 255.3722222222, places=6)
    self.assertAlmostEqual(32 * scale + offset, 273.15, places=6)

  def test_linear_factor(self):
    self.assertAlmostEqual(
        sc.conversion_factor("psf", "Pa"), 47.88025898, places=6
    )
    self.assertAlmostEqual(sc.conversion_factor("kPa", "Pa"), 1000.0)


class NormalizationTest(unittest.TestCase):
  def test_percent_normalizes_to_dimensionless_fraction(self):
    c = make_constraint(unit="%", threshold=5)
    self.assertAlmostEqual(c.normalized_value, 0.05)
    self.assertEqual(c.normalized_unit, "dimensionless")

  def test_case_insensitive_pressure_unit_normalizes(self):
    c = make_constraint(unit="KPA", threshold=101.325)
    self.assertAlmostEqual(c.normalized_value, 101325.0, places=3)

  def test_operator_aliases(self):
    self.assertEqual(sc.canonical_op("at most"), "<=")
    self.assertEqual(sc.canonical_op("no less than"), ">=")
    self.assertEqual(sc.canonical_op("not exceed"), "<=")
    with self.assertRaises(ValueError):
      sc.canonical_op("roughly")

  def test_missing_required_field_raises(self):
    with self.assertRaises(ValueError):
      make_constraint(applies_to="")
    with self.assertRaises(ValueError):
      make_constraint(clause="")


class DeterministicExtractionTest(unittest.TestCase):
  def test_in_prose_is_not_a_constraint(self):
    # "2 in the report" must not become a 2-inch requirement.
    self.assertEqual(
        sc.parse_constraints_from_text(
            "Clearance shall be at least 2 in the report."
        ),
        [],
    )

  def test_noun_first_constraint(self):
    found = sc.parse_constraints_from_text(
        "Concrete shall have a minimum compressive strength of 4000 psi."
    )
    self.assertEqual(len(found), 1)
    self.assertEqual(found[0].quantity, "compressive strength")
    self.assertEqual(found[0].operator, ">=")
    self.assertEqual(found[0].threshold, 4000.0)
    self.assertEqual(found[0].unit, "psi")
    self.assertEqual(found[0].applies_to, "compressive_strength")

  def test_overlapping_matches_are_deduplicated(self):
    found = sc.parse_constraints_from_text(
        "The footing shall be at least 3 ft below grade."
    )
    self.assertEqual(len(found), 1)
    self.assertEqual(found[0].applies_to, "footing")

  def test_conjunction_keeps_both_bounds_without_a_junk_key(self):
    found = sc.parse_constraints_from_text(
        "The wall thickness shall be at least 8 in. and no more than 12 in."
    )
    self.assertEqual(len(found), 2)
    self.assertEqual({c.applies_to for c in found}, {"wall_thickness"})
    self.assertEqual(
        {(c.operator, c.threshold) for c in found}, {(">=", 8.0), ("<=", 12.0)}
    )

  def test_clause_is_preserved(self):
    found = sc.parse_constraints_from_text(
        "Section 4.1 - minimum 2 in clearance."
    )
    self.assertEqual(len(found), 1)
    self.assertEqual(found[0].clause, "Section 4.1")
    self.assertEqual(found[0].applies_to, "clearance")

  def test_empty_text(self):
    self.assertEqual(sc.parse_constraints_from_text(""), [])


class UnitCaseTest(unittest.TestCase):
  def test_milliwatt_is_not_read_as_megawatt(self):
    self.assertEqual(
        sc.parse_constraints_from_text("Output shall be at most 5 mW."), []
    )
    found = sc.parse_constraints_from_text("Output shall be at most 5 MW.")
    self.assertEqual([c.unit for c in found], ["MW"])

  def test_lone_lowercase_letters_are_prose_not_units(self):
    self.assertEqual(
        sc.parse_constraints_from_text("Provide at least 2 a day."), []
    )
    # An uppercase unit with meaning still parses; lowercase "k" does not.
    self.assertEqual(
        sc.parse_constraints_from_text("Tolerance is at most 5 k"), []
    )

  def test_uppercase_spellings_of_safe_units_still_parse(self):
    found = sc.parse_constraints_from_text("Flow shall be at most 50 GPM.")
    self.assertEqual(len(found), 1)
    self.assertEqual(sc.canonical_unit(found[0].unit), "gpm")

  def test_exact_case_aliases(self):
    self.assertEqual(sc.canonical_unit("mW"), "milliwatt")
    self.assertEqual(sc.canonical_unit("MW"), "megawatt")
    self.assertEqual(sc.canonical_unit("mPa"), "millipascal")
    self.assertEqual(sc.canonical_unit("MPa"), "MPa")

  def test_si_is_not_square_inches(self):
    self.assertEqual(sc.canonical_unit("SI"), "SI")


class MergeTest(unittest.TestCase):
  def test_no_constraints_is_empty_not_an_error(self):
    merged, skipped = sc.load_and_merge_constraints("")
    self.assertEqual(merged, [])
    self.assertEqual(skipped, [])

  def test_planner_json_wins_over_line_derived_guesses(self):
    planner = json.dumps({
        "constraints": [{
            "source_doc": "spec.pdf",
            "clause": "4.1",
            "quantity": "compressive strength",
            "unit": "psi",
            "operator": ">=",
            "threshold": 4000,
            "applies_to": "compressive_strength",
        }]
    })
    line_derived = sc.parse_constraints_from_text(
        "Voltage drop shall not exceed 3 %."
    )
    explicit = sc.parse_constraints_from_text(
        "Clause 9.9: minimum 2 in clearance."
    )
    self.assertEqual(len(line_derived), 1)
    self.assertEqual(len(explicit), 1)

    merged, skipped = sc.load_and_merge_constraints(
        planner, deterministic=line_derived + explicit
    )
    self.assertEqual(skipped, [])
    keys = {c.applies_to for c in merged}
    self.assertEqual(keys, {"compressive_strength", "clearance"})

  def test_deterministic_used_when_planner_is_empty(self):
    deterministic = sc.parse_constraints_from_text(
        "Voltage drop shall not exceed 3 %."
    )
    merged, skipped = sc.load_and_merge_constraints(
        "", deterministic=deterministic
    )
    self.assertEqual(skipped, [])
    self.assertEqual([c.applies_to for c in merged], ["voltage_drop"])

  def test_invalid_planner_items_are_skipped_individually(self):
    planner = json.dumps({
        "constraints": [
            {
                "source_doc": "spec.pdf",
                "clause": "4.1",
                "quantity": "compressive strength",
                "unit": "psi",
                "operator": ">=",
                "threshold": 4000,
                "applies_to": "compressive_strength",
            },
            {
                "source_doc": "spec.pdf",
                "clause": "4.2",
                "quantity": "bad unit",
                "unit": "not_a_unit",
                "operator": ">=",
                "threshold": 1,
                "applies_to": "bad",
            },
            {
                "source_doc": "spec.pdf",
                "clause": "4.3",
                "quantity": "missing threshold",
                "unit": "psi",
                "operator": ">=",
                "applies_to": "missing",
            },
        ]
    })
    merged, skipped = sc.load_and_merge_constraints(planner)
    self.assertEqual([c.applies_to for c in merged], ["compressive_strength"])
    self.assertEqual(len(skipped), 2)

  def test_multiple_deterministic_bounds_on_one_line_are_kept(self):
    low = make_constraint(
        clause="task_and_plan:L1",
        quantity="clearance",
        operator=">=",
        threshold=2,
        applies_to="clearance_min",
    )
    high = make_constraint(
        clause="task_and_plan:L1",
        quantity="clearance",
        operator="<=",
        threshold=4,
        applies_to="clearance_max",
    )
    merged, skipped = sc.load_and_merge_constraints(
        "", deterministic=[low, high]
    )
    self.assertEqual(skipped, [])
    self.assertEqual(
        {c.applies_to for c in merged}, {"clearance_min", "clearance_max"}
    )

  def test_code_fenced_json_is_accepted(self):
    planner = "```json\n" + json.dumps({
        "constraints": [{
            "source_doc": "spec.pdf",
            "clause": "4.1",
            "quantity": "clearance",
            "unit": "in",
            "operator": ">=",
            "threshold": 2,
            "applies_to": "clearance",
        }]
    }) + "\n```"
    merged, skipped = sc.load_and_merge_constraints(planner)
    self.assertEqual(skipped, [])
    self.assertEqual([c.applies_to for c in merged], ["clearance"])


class GeneratedScriptTest(unittest.TestCase):
  def setUp(self):
    self.constraints = [
        make_constraint(),
        make_constraint(
            clause="5.2",
            quantity="voltage drop",
            unit="%",
            operator="<=",
            threshold=3,
            applies_to="voltage_drop",
        ),
    ]

  def test_passing_metrics_exit_zero(self):
    script = sc.generate_verify_script(self.constraints, [])
    proc, payload, _ = run_generated_script(
        script,
        {
            "compressive_strength": {"value": 4500, "unit": "psi"},
            "voltage_drop": {"value": 2, "unit": "%"},
        },
    )
    self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
    self.assertTrue(payload["passed"])
    self.assertEqual(payload["errors"], [])

  def test_failing_metrics_exit_nonzero_with_both_errors(self):
    script = sc.generate_verify_script(self.constraints, [])
    proc, payload, _ = run_generated_script(
        script,
        {
            "compressive_strength": {"value": 3000, "unit": "psi"},
            "voltage_drop": {"value": 4, "unit": "%"},
        },
    )
    self.assertEqual(proc.returncode, 1)
    self.assertFalse(payload["passed"])
    joined = "\n".join(payload["errors"])
    self.assertIn("compressive_strength", joined)
    self.assertIn("voltage_drop", joined)

  def test_missing_metrics_writes_template_and_fails(self):
    script = sc.generate_verify_script(self.constraints, [])
    proc, payload, template = run_generated_script(
        script, {}, metrics_missing=True
    )
    self.assertEqual(proc.returncode, 1)
    self.assertFalse(payload["passed"])
    self.assertEqual(
        set(template), {"compressive_strength", "voltage_drop"}
    )
    self.assertTrue(all(v["value"] is None for v in template.values()))

  def test_null_metric_is_rejected(self):
    script = sc.generate_verify_script(self.constraints, [])
    proc, payload, _ = run_generated_script(
        script,
        {
            "compressive_strength": {"value": None, "unit": "psi"},
            "voltage_drop": {"value": 2, "unit": "%"},
        },
    )
    self.assertEqual(proc.returncode, 1)
    self.assertIn("null", "\n".join(payload["errors"]))

  def test_affine_temperature_in_generated_script(self):
    constraint = make_constraint(
        clause="6.1",
        quantity="operating temperature",
        unit="degC",
        operator="<=",
        threshold=30,
        applies_to="operating_temperature",
    )
    script = sc.generate_verify_script([constraint], [])
    # 86 degF == 30 degC, so the boundary must pass.
    proc, payload, _ = run_generated_script(
        script,
        {"operating_temperature": {"value": 86, "unit": "degF"}},
    )
    self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
    self.assertTrue(payload["passed"])

    proc, payload, _ = run_generated_script(
        script,
        {"operating_temperature": {"value": 100, "unit": "degF"}},
    )
    self.assertEqual(proc.returncode, 1)
    self.assertIn("operating_temperature", "\n".join(payload["errors"]))

  def test_value_on_the_limit_passes_despite_float_noise(self):
    constraint = make_constraint(
        clause="7.1",
        quantity="deflection",
        unit="psi",
        operator="<=",
        threshold=0.3,
        applies_to="deflection",
    )
    script = sc.generate_verify_script([constraint], [])
    proc, payload, _ = run_generated_script(
        script, {"deflection": {"value": 0.1 + 0.2, "unit": "psi"}}
    )
    self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
    self.assertTrue(payload["passed"])

  def test_clearly_over_the_limit_still_fails(self):
    constraint = make_constraint(
        clause="7.1",
        quantity="deflection",
        unit="psi",
        operator="<=",
        threshold=0.3,
        applies_to="deflection",
    )
    script = sc.generate_verify_script([constraint], [])
    proc, payload, _ = run_generated_script(
        script, {"deflection": {"value": 0.3001, "unit": "psi"}}
    )
    self.assertEqual(proc.returncode, 1)

  def test_two_bounds_in_one_clause_are_reported_separately(self):
    lo = make_constraint(
        clause="8.1", quantity="wall thickness", unit="in", operator=">=",
        threshold=8, applies_to="wall_thickness",
    )
    hi = make_constraint(
        clause="8.1", quantity="wall thickness", unit="in", operator="<=",
        threshold=12, applies_to="wall_thickness",
    )
    script = sc.generate_verify_script([lo, hi], [])
    proc, payload, _ = run_generated_script(
        script, {"wall_thickness": {"value": 20, "unit": "in"}}
    )
    self.assertEqual(proc.returncode, 1)
    self.assertEqual(
        payload["coverage"],
        {"8.1 [>= 8]": "PASS", "8.1 [<= 12]": "FAIL"},
    )
    self.assertEqual(len(payload["errors"]), 1)

  @unittest.skipIf(sc.UREG is None, "Pint not installed")
  def test_ambiguous_lowercase_prefix_is_rejected_not_misread(self):
    constraint = make_constraint(
        clause="9.1", quantity="output", unit="W", operator="<=",
        threshold=5, applies_to="output",
    )
    script = sc.generate_verify_script([constraint], [])
    # "mw" could be milliwatt or megawatt: must error rather than guess.
    proc, payload, _ = run_generated_script(
        script, {"output": {"value": 1, "unit": "mw"}}
    )
    self.assertEqual(proc.returncode, 1)
    self.assertIn("Cannot convert", "\n".join(payload["errors"]))
    # Exact case is unambiguous: 4000 mW = 4 W <= 5 W.
    proc, payload, _ = run_generated_script(
        script, {"output": {"value": 4000, "unit": "mW"}}
    )
    self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)

  def test_missing_deliverable_is_reported(self):
    script = sc.generate_verify_script(self.constraints, ["/no/such/file.pdf"])
    proc, payload, _ = run_generated_script(
        script,
        {
            "compressive_strength": {"value": 4500, "unit": "psi"},
            "voltage_drop": {"value": 2, "unit": "%"},
        },
    )
    self.assertEqual(proc.returncode, 1)
    self.assertIn("Missing deliverable", "\n".join(payload["errors"]))


class QuoteVerificationTest(unittest.TestCase):
  CORPUS = {
      "spec.pdf": (
          "4.1  Concrete shall have a minimum compressive strength of\n"
          "4,000 psi at 28 days.\n"
          "5.2  Cover shall be at least 1 1/2 in. for exposed bars."
      )
  }

  def test_real_quote_with_matching_number_is_kept(self):
    c = make_constraint(
        source_quote="minimum compressive strength of 4,000 psi at 28 days"
    )
    kept, rejected = sc.verify_quotes([c], self.CORPUS)
    self.assertEqual(kept, [c])
    self.assertEqual(rejected, [])

  def test_whitespace_and_case_differences_are_tolerated(self):
    c = make_constraint(source_quote="MINIMUM   compressive strength of 4000 psi")
    kept, _ = sc.verify_quotes([c], {"spec.pdf": "Minimum compressive strength of\n4000 psi"})
    self.assertEqual(kept, [c])

  def test_invented_quote_is_rejected(self):
    c = make_constraint(source_quote="compressive strength of 5000 psi")
    kept, rejected = sc.verify_quotes([c], self.CORPUS)
    self.assertEqual(kept, [])
    self.assertIn("quote not found", rejected[0])

  def test_quote_from_an_uncollected_source_is_kept(self):
    c = make_constraint(
        source_doc="A-101.png",
        source_quote="minimum 2 in clearance above the tray",
    )
    kept, rejected = sc.verify_quotes([c], self.CORPUS)
    self.assertEqual(kept, [c])
    self.assertEqual(rejected, [])

  def test_quote_whose_number_disagrees_with_threshold_is_rejected(self):
    c = make_constraint(
        threshold=3000,
        source_quote="minimum compressive strength of 4,000 psi at 28 days",
    )
    kept, rejected = sc.verify_quotes([c], self.CORPUS)
    self.assertEqual(kept, [])
    self.assertIn("does not contain threshold", rejected[0])

  def test_mixed_fraction_threshold_matches(self):
    c = make_constraint(
        clause="5.2", quantity="cover", unit="in", threshold=1.5,
        applies_to="cover", source_quote="at least 1 1/2 in. for exposed bars",
    )
    kept, _ = sc.verify_quotes([c], self.CORPUS)
    self.assertEqual(kept, [c])

  def test_missing_quote_kept_unless_required(self):
    c = make_constraint()
    self.assertEqual(sc.verify_quotes([c], self.CORPUS)[0], [c])
    kept, rejected = sc.verify_quotes([c], self.CORPUS, require_quote=True)
    self.assertEqual(kept, [])
    self.assertIn("no source_quote", rejected[0])

  def test_quote_survives_normalization(self):
    c = make_constraint(source_quote="x 4000")
    self.assertEqual(c.source_quote, "x 4000")


class AuditAndPromptTest(unittest.TestCase):
  def test_audit_accepts_generated_script(self):
    constraints = [make_constraint()]
    script = sc.generate_verify_script(constraints, ["/tmp/out.pdf"])
    ok, issues = sc.audit_generated_script(constraints, script)
    self.assertTrue(ok, issues)

  def test_audit_rejects_empty_script(self):
    ok, issues = sc.audit_generated_script([make_constraint()], "")
    self.assertFalse(ok)
    self.assertTrue(issues)

  def test_audit_rejects_no_constraints(self):
    ok, issues = sc.audit_generated_script([], "print('ok')")
    self.assertFalse(ok)
    self.assertTrue(issues)

  def test_prompt_section_lists_every_key(self):
    constraints = [make_constraint()]
    section = sc.spec_prompt_section(constraints)
    self.assertIn("compressive_strength", section)
    self.assertIn("4.1", section)
    self.assertIn("deliverable_metrics.json", section)

  def test_prompt_section_empty_without_constraints(self):
    self.assertEqual(sc.spec_prompt_section([]), "")

  def test_sha256_is_stable(self):
    self.assertEqual(
        sc.sha256_bytes(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
    )


class WorkspaceExtractionTest(unittest.TestCase):

  def test_json_spec_keys_and_schema_skipping(self):
    raw = json.dumps({
        "site": {"setback_m": 18.0, "wetland_buffer_m": 8.0},
        "objective": {"max_weighted_utility_m": 473.0, "max_noise_dba": 42.35},
        "output_schema": {"max_items": 999},
    })
    items = sc.parse_constraints_from_json(raw, source_doc="agent_view.json")
    by_key = {c.applies_to: c for c in items}
    self.assertEqual(by_key["setback"].operator, ">=")
    self.assertEqual(by_key["setback"].normalized_value, 18.0)
    self.assertEqual(by_key["wetland_buffer"].normalized_value, 8.0)
    self.assertEqual(by_key["max_weighted_utility"].operator, "<=")
    self.assertEqual(by_key["max_weighted_utility"].threshold, 473.0)
    self.assertEqual(by_key["max_noise"].operator, "<=")
    self.assertEqual(by_key["max_noise"].unit, "dBA")
    self.assertNotIn("max_items", by_key)

  def test_json_config_denylist_directions_and_mw(self):
    raw = json.dumps({
        "config": {
            "max_iterations": 100,
            "max_runtime_s": 300,
            "min_samples": 10,
            "cap": 5,
        },
        "bounds": {
            "lower_limit_m": 2.5,
            "upper_limit_m": 9.5,
            "floor_clearance_m": 3.0,
            "max_power_mw": 12.0,
        },
    })
    items = sc.parse_constraints_from_json(raw, source_doc="cfg.json")
    by_key = {c.applies_to: c for c in items}
    for ignored in ("max_iterations", "max_runtime", "min_samples", "cap"):
      self.assertNotIn(ignored, by_key)
    self.assertEqual(by_key["lower_limit"].operator, ">=")
    self.assertEqual(by_key["lower_limit"].normalized_value, 2.5)
    self.assertEqual(by_key["upper_limit"].operator, "<=")
    self.assertEqual(by_key["upper_limit"].normalized_value, 9.5)
    self.assertEqual(by_key["floor_clearance"].operator, ">=")
    self.assertNotIn("max_power", by_key)
    if "max_power_mw" in by_key:
      self.assertNotEqual(by_key["max_power_mw"].unit, "MW")

  def test_parse_workspace_corpus_combines_text_and_json(self):
    corpus = {
        "Task.md": "Concrete compressive strength >= 4000 psi.",
        "agent_view.json": json.dumps({"constraints": {"min_clearance_m": 28.0}}),
    }
    items = sc.parse_workspace_corpus(corpus)
    keys = {c.applies_to for c in items}
    self.assertIn("concrete_compressive_strength", keys)
    self.assertIn("min_clearance", keys)
    self.assertTrue(all(c.source == "corpus" for c in items))

  def test_corpus_constraints_advisory_in_verify_script(self):
    corpus = {"notes.md": "Concrete compressive strength >= 4000 psi."}
    items = sc.parse_workspace_corpus(corpus)
    script = sc.generate_verify_script(items, [])
    ns: dict = {}
    exec(script, ns)
    ns["METRICS_PATH"] = "/nonexistent/deliverable_metrics.json"
    errors, _checked = ns["check_constraints"]()
    self.assertEqual(errors, [])
    warnings = ns["check_warnings"]()
    self.assertTrue(any("concrete_compressive_strength" in w for w in warnings), warnings)

  def test_verify_quotes_respects_truncated_docs(self):
    c = sc.normalize_constraint({
        "applies_to": "beam_depth",
        "operator": ">=",
        "threshold": 1.5,
        "unit": "in",
        "clause": "1",
        "quantity": "beam depth",
        "source_doc": "spec.pdf",
        "source_quote": "minimum beam depth shall be 1.5 inches",
        "source": "llm",
    })
    corpus = {"spec.pdf": "short header only"}
    kept, dropped = sc.verify_quotes([c], corpus, require_quote=True, truncated_docs={"spec.pdf"})
    self.assertEqual(len(kept), 1)
    self.assertEqual(dropped, [])
    kept2, dropped2 = sc.verify_quotes([c], corpus, require_quote=True, truncated_docs=set())
    self.assertEqual(kept2, [])
    self.assertEqual(len(dropped2), 1)


if __name__ == "__main__":
  unittest.main()
