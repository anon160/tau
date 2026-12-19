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

"""Integration tests for the serve.py spec gate using a fake session."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import unittest
import zipfile

import serve


class FakeSession:
  """Runs harness commands on the local filesystem for integration tests."""

  def __init__(self, workdir: str):
    self.workdir = workdir
    self.instruction = ""
    self.final_message = ""
    self.logs: list[str] = []

  def time_left(self) -> float | None:
    return None

  async def log(self, message: str) -> None:
    self.logs.append(str(message))

  async def exec(self, command: str, timeout: float = 120) -> dict:
    proc = subprocess.run(
        ["bash", "-lc", command],
        cwd=self.workdir,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    return {
        "exit_code": proc.returncode,
        "output": proc.stdout + proc.stderr,
    }


PLANNER_JSON = json.dumps({
    "deliverables": [],
    "constraints": [{
        "source_doc": "spec.pdf",
        "clause": "4.1",
        "quantity": "compressive strength",
        "unit": "psi",
        "operator": ">=",
        "threshold": 4000,
        "applies_to": "compressive_strength",
    }],
})


class DeliverablePathExtractionTest(unittest.TestCase):
  def setUp(self):
    self.tmp = tempfile.TemporaryDirectory()
    self.addCleanup(self.tmp.cleanup)
    self.workdir = self.tmp.name
    self.taskdir = os.path.join(self.workdir, "final_batch4__task__blind")
    os.makedirs(os.path.join(self.taskdir, "output"))
    self.zip_path = os.path.join(self.taskdir, "output", "submission.zip")
    with zipfile.ZipFile(self.zip_path, "w") as zf:
      zf.writestr("lateral_schedule.xlsx", "x")
      zf.writestr("notes/design_basis.md", "x")

  def test_relative_paths_resolve_against_task_workspace(self):
    task = (
        f"You are working in `{self.taskdir}`. Read `task.md` there. "
        f"Write your deliverable to `{self.zip_path}`."
    )
    summary = (
        "Created `output/submission.zip` containing `lateral_schedule.xlsx` "
        "and `design_basis.md`. Ran `python3 /tmp/verify_spec.py`."
    )
    roots = serve.extract_task_workspace_dirs(task)
    self.assertEqual(roots, [self.taskdir])
    paths = serve.extract_deliverable_paths(
        summary, "", self.workdir, roots=roots
    )
    self.assertEqual(paths, [self.zip_path])

  def test_relative_paths_without_task_root_keep_workdir_behavior(self):
    summary = "Wrote `output/submission.zip` and `memo.docx`."
    paths = serve.extract_deliverable_paths(summary, "", self.workdir)
    self.assertEqual(
        paths,
        [
            os.path.join(self.workdir, "output", "submission.zip"),
            os.path.join(self.workdir, "memo.docx"),
        ],
    )

  def test_workspace_root_inferred_from_output_deliverable(self):
    task = f"Write your deliverable to `{self.zip_path}`."
    self.assertEqual(
        serve.extract_task_workspace_dirs(task), [self.taskdir]
    )


class SpecGateIntegrationTest(unittest.IsolatedAsyncioTestCase):
  def setUp(self):
    self.tmp = tempfile.TemporaryDirectory()
    self.addCleanup(self.tmp.cleanup)
    self.workdir = self.tmp.name
    self.spec_path = os.path.join(self.workdir, "spec_constraints.json")
    self.script_path = os.path.join(self.workdir, "verify_spec.py")
    self.metrics_path = os.path.join(self.workdir, "deliverable_metrics.json")
    self.template_path = os.path.join(
        self.workdir, "deliverable_metrics.template.json"
    )
    self._old = {
        "SPEC_CONSTRAINTS_PATH": serve.SPEC_CONSTRAINTS_PATH,
        "VERIFY_SPEC_PATH": serve.VERIFY_SPEC_PATH,
        "VERIFY_METRICS_PATH": os.environ.get("VERIFY_METRICS_PATH"),
        "VERIFY_METRICS_TEMPLATE": os.environ.get("VERIFY_METRICS_TEMPLATE"),
    }
    serve.SPEC_CONSTRAINTS_PATH = self.spec_path
    serve.VERIFY_SPEC_PATH = self.script_path
    os.environ["VERIFY_METRICS_PATH"] = self.metrics_path
    os.environ["VERIFY_METRICS_TEMPLATE"] = self.template_path
    self.session = FakeSession(self.workdir)
    self.agent = serve.Agent(self.session)

  def tearDown(self):
    serve.SPEC_CONSTRAINTS_PATH = self._old["SPEC_CONSTRAINTS_PATH"]
    serve.VERIFY_SPEC_PATH = self._old["VERIFY_SPEC_PATH"]
    for key in ("VERIFY_METRICS_PATH", "VERIFY_METRICS_TEMPLATE"):
      old = self._old[key]
      if old is None:
        os.environ.pop(key, None)
      else:
        os.environ[key] = old

  def write_metrics(self, value: float, unit: str = "psi"):
    with open(self.metrics_path, "w", encoding="utf-8") as fh:
      json.dump({"compressive_strength": {"value": value, "unit": unit}}, fh)

  async def test_no_constraints_is_a_skip_not_a_failure(self):
    note = await self.agent.build_and_freeze_spec_suite(
        "Write a short memo. No numeric limits.", ""
    )
    self.assertIn("skipped", note.lower())
    self.assertEqual(self.agent.verify_spec_sha256, "")
    report, failures = await self.agent.run_verify_spec_gate()
    self.assertEqual(report, "")
    self.assertEqual(failures, [])

  async def test_build_installs_frozen_script_and_prompt(self):
    with open(self.spec_path, "w", encoding="utf-8") as fh:
      fh.write(PLANNER_JSON)
    note = await self.agent.build_and_freeze_spec_suite("task", "plan")
    self.assertIn("generated and locked", note)
    self.assertTrue(os.path.isfile(self.script_path))
    self.assertEqual(len(self.agent.verify_spec_sha256), 64)
    self.assertIn("compressive_strength", self.agent.spec_prompt)
    with open(self.script_path, "rb") as fh:
      self.assertEqual(fh.read(), self.agent.verify_spec_bytes)

  async def test_gate_passes_with_passing_metrics(self):
    with open(self.spec_path, "w", encoding="utf-8") as fh:
      fh.write(PLANNER_JSON)
    await self.agent.build_and_freeze_spec_suite("task", "plan")
    self.write_metrics(4500)
    report, failures = await self.agent.run_verify_spec_gate()
    self.assertIn("SPEC GATE PASSED", report)
    self.assertEqual(failures, [])

  async def test_gate_fails_on_metric_violation(self):
    with open(self.spec_path, "w", encoding="utf-8") as fh:
      fh.write(PLANNER_JSON)
    await self.agent.build_and_freeze_spec_suite("task", "plan")
    self.write_metrics(3000)
    report, failures = await self.agent.run_verify_spec_gate()
    self.assertIn("SPEC GATE FAILED", report)
    self.assertEqual(len(failures), 1)
    self.assertIn("compressive_strength", failures[0])

  async def test_missing_metrics_is_a_hard_failure_with_template(self):
    with open(self.spec_path, "w", encoding="utf-8") as fh:
      fh.write(PLANNER_JSON)
    await self.agent.build_and_freeze_spec_suite("task", "plan")
    report, failures = await self.agent.run_verify_spec_gate()
    self.assertIn("SPEC GATE FAILED", report)
    self.assertEqual(len(failures), 1)
    self.assertTrue(os.path.isfile(self.template_path))
    with open(self.template_path, "r", encoding="utf-8") as fh:
      template = json.load(fh)
    self.assertEqual(set(template), {"compressive_strength"})

  async def test_tampered_script_is_repaired_then_passes(self):
    with open(self.spec_path, "w", encoding="utf-8") as fh:
      fh.write(PLANNER_JSON)
    await self.agent.build_and_freeze_spec_suite("task", "plan")
    os.chmod(self.script_path, 0o644)
    with open(self.script_path, "a", encoding="utf-8") as fh:
      fh.write("\n# tampered\n")
    self.write_metrics(4500)
    report, failures = await self.agent.run_verify_spec_gate()
    self.assertIn("SPEC GATE PASSED", report)
    self.assertEqual(failures, [])
    with open(self.script_path, "rb") as fh:
      self.assertEqual(fh.read(), self.agent.verify_spec_bytes)

  async def test_deleted_script_is_repaired_then_passes(self):
    with open(self.spec_path, "w", encoding="utf-8") as fh:
      fh.write(PLANNER_JSON)
    await self.agent.build_and_freeze_spec_suite("task", "plan")
    os.remove(self.script_path)
    self.write_metrics(4500)
    report, failures = await self.agent.run_verify_spec_gate()
    self.assertIn("SPEC GATE PASSED", report)
    self.assertEqual(failures, [])
    self.assertTrue(os.path.isfile(self.script_path))

  async def test_invalid_planner_json_falls_back_to_deterministic(self):
    with open(self.spec_path, "w", encoding="utf-8") as fh:
      fh.write("{not valid json")
    note = await self.agent.build_and_freeze_spec_suite(
        "Voltage drop shall not exceed 3 %.", ""
    )
    self.assertIn("generated and locked", note)
    self.assertIn("voltage_drop", self.agent.spec_prompt)
    with open(self.metrics_path, "w", encoding="utf-8") as fh:
      json.dump({"voltage_drop": {"value": 2, "unit": "%"}}, fh)
    report, failures = await self.agent.run_verify_spec_gate()
    self.assertIn("SPEC GATE PASSED", report)
    self.assertEqual(failures, [])

  def write_planner(self, **overrides):
    item = {
        "source_doc": "spec.pdf",
        "clause": "4.1",
        "quantity": "voltage drop",
        "unit": "%",
        "operator": "<=",
        "threshold": 3,
        "applies_to": "voltage_drop",
    }
    item.update(overrides)
    with open(self.spec_path, "w", encoding="utf-8") as fh:
      json.dump({"deliverables": [], "constraints": [item]}, fh)

  async def test_worker_cannot_drop_a_task_constraint(self):
    task = "Voltage drop shall not exceed 3 %."
    await self.agent.build_and_freeze_spec_suite(task, "")
    # The worker now writes planner JSON that mentions only something else.
    with open(self.spec_path, "w", encoding="utf-8") as fh:
      fh.write(PLANNER_JSON)
    await self.agent.build_and_freeze_spec_suite(task, "plan")
    self.assertIn("voltage_drop", self.agent.spec_prompt)
    self.assertIn("compressive_strength", self.agent.spec_prompt)
    with open(self.metrics_path, "w", encoding="utf-8") as fh:
      json.dump({
          "compressive_strength": {"value": 4500, "unit": "psi"},
          "voltage_drop": {"value": 5, "unit": "%"},
      }, fh)
    report, failures = await self.agent.run_verify_spec_gate()
    self.assertIn("SPEC GATE FAILED", report)
    self.assertEqual(len(failures), 1)
    self.assertIn("voltage_drop", failures[0])

  async def test_worker_cannot_loosen_a_task_constraint(self):
    task = "Voltage drop shall not exceed 3 %."
    await self.agent.build_and_freeze_spec_suite(task, "")
    self.write_planner(threshold=10)
    await self.agent.build_and_freeze_spec_suite(task, "plan")
    with open(self.metrics_path, "w", encoding="utf-8") as fh:
      json.dump({"voltage_drop": {"value": 5, "unit": "%"}}, fh)
    report, failures = await self.agent.run_verify_spec_gate()
    self.assertIn("SPEC GATE FAILED", report)
    self.assertEqual(len(failures), 1)

  async def test_worker_may_tighten_a_task_constraint(self):
    task = "Voltage drop shall not exceed 3 %."
    await self.agent.build_and_freeze_spec_suite(task, "")
    self.write_planner(threshold=2)
    await self.agent.build_and_freeze_spec_suite(task, "plan")
    with open(self.metrics_path, "w", encoding="utf-8") as fh:
      json.dump({"voltage_drop": {"value": 2.5, "unit": "%"}}, fh)
    report, failures = await self.agent.run_verify_spec_gate()
    self.assertIn("SPEC GATE FAILED", report)
    with open(self.metrics_path, "w", encoding="utf-8") as fh:
      json.dump({"voltage_drop": {"value": 1.5, "unit": "%"}}, fh)
    report, failures = await self.agent.run_verify_spec_gate()
    self.assertIn("SPEC GATE PASSED", report)

  async def test_precheck_uses_task_workspace_and_ignores_harness_files(self):
    taskdir = os.path.join(self.workdir, "final_batch4__task__blind")
    out_dir = os.path.join(taskdir, "output")
    os.makedirs(out_dir, exist_ok=True)
    zip_path = os.path.join(out_dir, "submission.zip")
    report_csv = os.path.join(out_dir, "report.csv")
    with open(report_csv, "w", encoding="utf-8") as fh:
      fh.write("item,total\nsteel,12.5\n")
    with zipfile.ZipFile(zip_path, "w") as zf:
      zf.write(report_csv, "report.csv")
    with open(self.spec_path, "w", encoding="utf-8") as fh:
      json.dump({
          "deliverables": [report_csv],
          "constraints": [{
              "source_doc": "spec.pdf",
              "clause": "4.1",
              "quantity": "compressive strength",
              "unit": "psi",
              "operator": ">=",
              "threshold": 4000,
              "applies_to": "compressive_strength",
          }],
      }, fh)
    task = (
        f"You are working in `{taskdir}`. "
        f"Write your deliverable to `{zip_path}`."
    )
    self.session.instruction = task
    summary = (
        "Created `output/submission.zip` containing `report.csv`. "
        "Ran `python3 /tmp/verify_spec.py`."
    )
    await self.agent.build_and_freeze_spec_suite(task, summary)
    self.assertIn(zip_path, self.agent.spec_deliverables)
    self.assertIn(report_csv, self.agent.spec_deliverables)
    self.assertNotIn(
        os.path.join(self.workdir, "output", "submission.zip"),
        self.agent.spec_deliverables,
    )
    self.assertNotIn(
        os.path.join(self.workdir, "report.csv"),
        self.agent.spec_deliverables,
    )
    self.assertNotIn(
        os.path.join(self.workdir, "verify_spec.py"),
        self.agent.spec_deliverables,
    )
    self.write_metrics(4500)
    report, failures = await self.agent.precheck_deliverables("", summary)
    self.assertEqual(failures, [], report)
    self.assertNotIn("MISSING", report)
    self.assertIn(zip_path, report)

  async def test_precheck_expands_zip_deliverables(self):
    out_dir = os.path.join(self.workdir, "output")
    os.makedirs(out_dir, exist_ok=True)
    bundle = os.path.join(out_dir, "submission.zip")
    with zipfile.ZipFile(bundle, "w") as zf:
      zf.writestr("costs.csv", "item,total\nsteel,inf\n")
    report, failures = await self.agent.precheck_deliverables(
        "", f"Wrote {bundle}"
    )
    self.assertTrue(any("Non-finite" in f for f in failures), report)
    self.assertIn("FAILED CHECKS", report)

  async def test_precheck_accepts_a_clean_bundle(self):
    out_dir = os.path.join(self.workdir, "output")
    os.makedirs(out_dir, exist_ok=True)
    bundle = os.path.join(out_dir, "submission.zip")
    with zipfile.ZipFile(bundle, "w") as zf:
      zf.writestr("costs.csv", "item,total\nsteel,12.5\n")
    report, failures = await self.agent.precheck_deliverables(
        "", f"Wrote {bundle}"
    )
    self.assertEqual([f for f in failures if "submission" in f or "costs" in f], [], report)

  async def test_precheck_still_runs_spec_gate_without_paths(self):
    with open(self.spec_path, "w", encoding="utf-8") as fh:
      fh.write(PLANNER_JSON)
    await self.agent.build_and_freeze_spec_suite("task", "plan")
    self.write_metrics(3000)
    report, failures = await self.agent.precheck_deliverables("", "")
    self.assertIn("No candidate deliverable paths", report)
    self.assertIn("SPEC GATE FAILED", report)
    self.assertEqual(len(failures), 1)

  async def test_spec_gate_recomputes_metric_even_when_limit_passes(self):
    with open(self.spec_path, "w", encoding="utf-8") as fh:
      json.dump({
          "deliverables": [],
          "constraints": [{
              "source_doc": "spec.pdf",
              "clause": "5.1",
              "quantity": "compressive strength",
              "unit": "psi",
              "operator": "<=",
              "threshold": 1000,
              "applies_to": "compressive_strength",
          }],
      }, fh)
    await self.agent.build_and_freeze_spec_suite("task", "plan")
    csv_path = os.path.join(self.workdir, "costs.csv")
    with open(csv_path, "w", encoding="utf-8") as fh:
      fh.write("item,total\nsteel,400\nconcrete,600\n")
    with open(self.metrics_path, "w", encoding="utf-8") as fh:
      json.dump({
          "compressive_strength": {
              "value": 900,
              "unit": "psi",
              "reduce": "sum",
              "inputs": [
                  f"csv://{csv_path}?row=steel&col=total",
                  f"csv://{csv_path}?row=concrete&col=total",
              ],
          },
      }, fh)
    report, failures = await self.agent.run_verify_spec_gate()
    self.assertIn("SPEC GATE FAILED", report)
    self.assertTrue(any("METRIC MISMATCH" in f for f in failures), failures)

  async def test_precheck_recomputes_declared_metric_from_deliverable(self):
    out_dir = os.path.join(self.workdir, "output")
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, "costs.csv")
    with open(csv_path, "w", encoding="utf-8") as fh:
      fh.write("item,total\nsteel,100\nconcrete,250\n")
    with open(self.metrics_path, "w", encoding="utf-8") as fh:
      json.dump({
          "installed_cost": {
              "value": 300,
              "unit": "USD",
              "reduce": "sum",
              "inputs": [
                  f"csv://{csv_path}?row=steel&col=total",
                  f"csv://{csv_path}?row=concrete&col=total",
              ],
          },
      }, fh)
    report, failures = await self.agent.precheck_deliverables(
        "", f"Wrote {csv_path}"
    )
    self.assertTrue(any("METRIC MISMATCH" in f for f in failures), report)
    with open(self.metrics_path, "w", encoding="utf-8") as fh:
      json.dump({
          "installed_cost": {
              "value": 350,
              "unit": "USD",
              "reduce": "sum",
              "inputs": [
                  f"csv://{csv_path}?row=steel&col=total",
                  f"csv://{csv_path}?row=concrete&col=total",
              ],
          },
      }, fh)
    report, failures = await self.agent.precheck_deliverables(
        "", f"Wrote {csv_path}"
    )
    self.assertFalse(any("METRIC" in f for f in failures), report)

  async def test_precheck_does_not_duplicate_spec_gate_failures(self):
    with open(self.spec_path, "w", encoding="utf-8") as fh:
      json.dump({
          "deliverables": [],
          "constraints": [{
              "source_doc": "spec.pdf",
              "clause": "5.1",
              "quantity": "compressive strength",
              "unit": "psi",
              "operator": ">=",
              "threshold": 1000,
              "applies_to": "compressive_strength",
          }],
      }, fh)
    await self.agent.build_and_freeze_spec_suite("task", "plan")
    out_dir = os.path.join(self.workdir, "output")
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, "strengths.csv")
    with open(csv_path, "w", encoding="utf-8") as fh:
      fh.write("case,strength_psi\nA,3900\nB,4200\n")
    with open(self.metrics_path, "w", encoding="utf-8") as fh:
      json.dump({
          "compressive_strength": {
              "value": 9999,
              "unit": "psi",
              "reduce": "min",
              "inputs": [f"csv://{csv_path}?column=strength_psi"],
          },
      }, fh)
    report, failures = await self.agent.precheck_deliverables(
        "", f"Wrote {csv_path}"
    )
    self.assertTrue(any("METRIC MISMATCH" in f for f in failures), report)
    self.assertEqual(len(failures), len(set(failures)), failures)

  async def test_corpus_constraints_excluded_from_baseline_lock(self):
    with open(os.path.join(self.workdir, "config.json"), "w", encoding="utf-8") as fh:
      json.dump({"max_iterations": 100, "cap": 5}, fh)
    with open(os.path.join(self.workdir, "notes.md"), "w", encoding="utf-8") as fh:
      fh.write("Concrete compressive strength >= 4000 psi.\n")
    await self.agent.build_and_freeze_spec_suite(
        "Voltage drop shall not exceed 3 %.", "plan"
    )
    baseline_keys = {c.applies_to for c in self.agent.baseline_constraints}
    self.assertIn("voltage_drop", baseline_keys)
    self.assertNotIn("concrete_compressive_strength", baseline_keys)
    self.assertNotIn("max_iterations", baseline_keys)
    self.assertNotIn("cap", baseline_keys)
    with open(self.metrics_path, "w", encoding="utf-8") as fh:
      json.dump({"voltage_drop": {"value": 2.0, "unit": "%"}}, fh)
    report, failures = await self.agent.run_verify_spec_gate()
    self.assertIn("SPEC GATE PASSED", report)
    self.assertEqual(failures, [])

  async def test_superseded_document_skipped_by_collect_spec_corpus(self):
    with open(os.path.join(self.workdir, "spec_rev_a_superseded.md"), "w", encoding="utf-8") as fh:
      fh.write("Beam depth >= 2 in.\n")
    with open(os.path.join(self.workdir, "spec_rev_b.md"), "w", encoding="utf-8") as fh:
      fh.write("Beam depth >= 1.5 in.\n")
    with open(os.path.join(self.workdir, "drawing_rev1.md"), "w", encoding="utf-8") as fh:
      fh.write("Old drawing.\n")
    with open(os.path.join(self.workdir, "drawing_rev2.md"), "w", encoding="utf-8") as fh:
      fh.write("Current drawing.\n")
    corpus = await self.agent.collect_spec_corpus()
    self.assertNotIn("spec_rev_a_superseded.md", corpus)
    self.assertIn("spec_rev_b.md", corpus)
    self.assertNotIn("drawing_rev1.md", corpus)
    self.assertIn("drawing_rev2.md", corpus)

  async def test_solution_py_precheck_caches_by_sha256(self):
    sol_path = os.path.join(self.workdir, "solution.py")
    log_path = os.path.join(self.workdir, "runs.txt")
    with open(sol_path, "w", encoding="utf-8") as fh:
      fh.write(
          "import sys\n_ = sys.argv\n"
          f"with open({log_path!r}, 'a') as f:\n    f.write('run\\n')\n"
      )
    summary = f"Implemented {sol_path}"
    await self.agent.precheck_deliverables("", summary)
    await self.agent.precheck_deliverables("", summary)
    with open(log_path, "r", encoding="utf-8") as fh:
      self.assertEqual(len(fh.readlines()), 1)
    with open(sol_path, "a", encoding="utf-8") as fh:
      fh.write("# changed\n")
    await self.agent.precheck_deliverables("", summary)
    with open(log_path, "r", encoding="utf-8") as fh:
      self.assertEqual(len(fh.readlines()), 2)

  async def test_solution_py_precheck_uses_configured_timeout(self):
    sol_path = os.path.join(self.workdir, "solution.py")
    with open(sol_path, "w", encoding="utf-8") as fh:
      fh.write("import sys, time\n_ = sys.argv\ntime.sleep(2)\n")
    old = serve.PRECHECK_SOLUTION_TIMEOUT_SEC
    serve.PRECHECK_SOLUTION_TIMEOUT_SEC = 0.5
    self.addCleanup(
        setattr, serve, "PRECHECK_SOLUTION_TIMEOUT_SEC", old
    )
    report, failures = await self.agent.precheck_deliverables(
        "", f"Implemented {sol_path}"
    )
    self.assertIn("timed out after 0.5s", report)
    self.assertEqual(failures, [])


class UnresolvedFailureNoteTest(unittest.TestCase):
  def test_no_failures_leaves_summary_untouched(self):
    self.assertEqual(serve.append_unresolved_failures("done", []), "done")

  def test_failures_are_listed_and_capped(self):
    out = serve.append_unresolved_failures(
        "done\n", [f"check {i}" for i in range(12)]
    )
    self.assertTrue(out.startswith("done\n\n## Unresolved"))
    self.assertIn("- check 9", out)
    self.assertNotIn("- check 10", out)
    self.assertIn("and 2 more", out)

  def test_empty_summary_still_reports(self):
    self.assertIn("check a", serve.append_unresolved_failures("", ["check a"]))


if __name__ == "__main__":
  unittest.main()
