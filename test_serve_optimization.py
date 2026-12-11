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


"""Integration tests for the optimization round's snapshot and keep/revert flow."""

from __future__ import annotations

import json
import os
import tempfile
import unittest

import serve
from test_serve_spec_gate import FakeSession, PLANNER_JSON


class OptimizationFlowTest(unittest.IsolatedAsyncioTestCase):
  def setUp(self):
    self.tmp = tempfile.TemporaryDirectory()
    self.addCleanup(self.tmp.cleanup)
    self.workdir = self.tmp.name
    p = lambda name: os.path.join(self.workdir, name)  # pylint: disable=g-long-lambda
    self.spec_path = p("spec_constraints.json")
    self.metrics_path = p("deliverable_metrics.json")
    self.report_path = p("objective.json")
    self.snap_dir = p("snapshot")
    self.design = p("design.txt")
    self.second = p("schedule.txt")

    self._old = {
        name: getattr(serve, name)
        for name in (
            "SPEC_CONSTRAINTS_PATH", "VERIFY_SPEC_PATH",
            "OBJECTIVE_REPORT_PATH", "OPT_SNAPSHOT_DIR",
        )
    }
    self._old_env = {
        k: os.environ.get(k)
        for k in ("VERIFY_METRICS_PATH", "VERIFY_METRICS_TEMPLATE")
    }
    serve.SPEC_CONSTRAINTS_PATH = self.spec_path
    serve.VERIFY_SPEC_PATH = p("verify_spec.py")
    serve.OBJECTIVE_REPORT_PATH = self.report_path
    serve.PARAM_MODEL_PATH = p("design_model.py")
    serve.MODEL_SOLVE_RESULT_PATH = p("model_solve_result.json")
    serve.OPT_SNAPSHOT_DIR = self.snap_dir
    os.environ["VERIFY_METRICS_PATH"] = self.metrics_path
    os.environ["VERIFY_METRICS_TEMPLATE"] = p("template.json")
    self.addCleanup(self._restore_globals)

    self.session = FakeSession(self.workdir)
    self.agent = serve.Agent(self.session)

  def _restore_globals(self):
    for name, value in self._old.items():
      setattr(serve, name, value)
    for key, value in self._old_env.items():
      if value is None:
        os.environ.pop(key, None)
      else:
        os.environ[key] = value

  def write(self, path, text):
    with open(path, "w", encoding="utf-8") as fh:
      fh.write(text)

  def read(self, path):
    with open(path, "r", encoding="utf-8") as fh:
      return fh.read()

  def write_metrics(self, value):
    self.write(
        self.metrics_path,
        json.dumps({"compressive_strength": {"value": value, "unit": "psi"}}),
    )

  def write_report(self, **fields):
    data = {"direction": "min", "before": 100, "after": 80, "unit": "USD"}
    data.update(fields)
    self.write(self.report_path, json.dumps(data))

  async def start(self):
    """Freezes the gate, writes a compliant v1 design and snapshots it."""
    self.write(self.spec_path, PLANNER_JSON)
    await self.agent.build_and_freeze_spec_suite("task", "plan")
    self.write(self.design, "design v1")
    self.write(self.second, "schedule v1")
    self.write_metrics(4500)
    snapped = await self.agent.snapshot_deliverables([self.design, self.second])
    self.assertEqual(snapped, [self.design, self.second])
    return snapped

  def summary(self, label):
    return f"{label}: delivered {self.design} and {self.second}"

  async def test_snapshot_and_restore_round_trip(self):
    snapped = await self.start()
    self.write(self.design, "design v2")
    os.remove(self.second)
    self.assertTrue(await self.agent.restore_deliverables(snapped))
    self.assertEqual(self.read(self.design), "design v1")
    self.assertEqual(self.read(self.second), "schedule v1")

  async def test_snapshot_skips_missing_paths(self):
    self.write(self.design, "x")
    snapped = await self.agent.snapshot_deliverables(
        [self.design, os.path.join(self.workdir, "nope.txt")]
    )
    self.assertEqual(snapped, [self.design])

  async def test_snapshot_handles_awkward_filenames(self):
    awkward = os.path.join(self.workdir, "my design (final) $1.txt")
    self.write(awkward, "keep me")
    snapped = await self.agent.snapshot_deliverables([awkward])
    self.assertEqual(snapped, [awkward])
    self.write(awkward, "changed")
    await self.agent.restore_deliverables(snapped)
    self.assertEqual(self.read(awkward), "keep me")

  def write_metrics_pair(self, cost):
    self.write(
        self.metrics_path,
        json.dumps({
            "compressive_strength": {"value": 4500, "unit": "psi"},
            "installed_cost": {"value": cost, "unit": "USD"},
        }),
    )

  async def test_verified_metric_rejects_a_false_improvement(self):
    await self.start()
    self.write_metrics_pair(5000)
    snapped = await self.agent.snapshot_deliverables(
        [self.design, self.second, self.metrics_path]
    )
    self.write(self.design, "design v2 (more expensive)")
    self.write_metrics_pair(6000)
    # The report claims 5000 -> 10, but the measured metric got worse.
    self.write_report(before=5000, after=10, metric="installed_cost")
    summary, kept, reason = await self.agent.finish_optimization(
        snapped, self.summary("pre"), self.summary("post")
    )
    self.assertFalse(kept)
    self.assertIn("did not improve", reason)
    self.assertTrue(summary.startswith("pre"))
    self.assertEqual(self.read(self.design), "design v1")

  async def test_verified_metric_keeps_a_real_improvement(self):
    await self.start()
    self.write_metrics_pair(5000)
    snapped = await self.agent.snapshot_deliverables(
        [self.design, self.second, self.metrics_path]
    )
    self.write(self.design, "design v2 (cheaper)")
    self.write_metrics_pair(4000)
    self.write_report(before=5000, after=10, metric="installed_cost")
    summary, kept, reason = await self.agent.finish_optimization(
        snapped, self.summary("pre"), self.summary("post")
    )
    self.assertTrue(kept, reason)
    self.assertTrue(summary.startswith("post"))
    self.assertEqual(self.read(self.design), "design v2 (cheaper)")
    self.assertTrue(
        any("objective verified from metric" in m for m in self.session.logs)
    )

  async def test_improved_and_compliant_design_is_kept(self):
    snapped = await self.start()
    self.write(self.design, "design v2")
    self.write_metrics(4200)  # cheaper but still >= 4000 psi
    self.write_report(before=100, after=80)
    summary, kept, reason = await self.agent.finish_optimization(
        snapped, self.summary("pre"), self.summary("post")
    )
    self.assertTrue(kept, reason)
    self.assertTrue(summary.startswith("post"))
    self.assertEqual(self.read(self.design), "design v2")

  async def test_gate_failure_reverts_even_if_objective_improved(self):
    snapped = await self.start()
    self.write(self.design, "design v2 (too weak)")
    self.write_metrics(3000)  # violates the >= 4000 psi requirement
    self.write_report(before=100, after=50)
    summary, kept, reason = await self.agent.finish_optimization(
        snapped, self.summary("pre"), self.summary("post")
    )
    self.assertFalse(kept)
    self.assertIn("gate failed", reason)
    self.assertTrue(summary.startswith("pre"))
    self.assertEqual(self.read(self.design), "design v1")

  async def test_no_improvement_reverts(self):
    snapped = await self.start()
    self.write(self.design, "design v2 (worse)")
    self.write_report(before=100, after=130)
    summary, kept, reason = await self.agent.finish_optimization(
        snapped, self.summary("pre"), self.summary("post")
    )
    self.assertFalse(kept)
    self.assertIn("did not improve", reason)
    self.assertEqual(self.read(self.design), "design v1")

  async def test_missing_report_reverts(self):
    snapped = await self.start()
    self.write(self.design, "design v2")
    summary, kept, reason = await self.agent.finish_optimization(
        snapped, self.summary("pre"), self.summary("post")
    )
    self.assertFalse(kept)
    self.assertIn("no usable objective report", reason)
    self.assertEqual(self.read(self.design), "design v1")

  async def test_corrupt_report_reverts(self):
    snapped = await self.start()
    self.write(self.design, "design v2")
    self.write(self.report_path, "{not json")
    _, kept, _ = await self.agent.finish_optimization(
        snapped, self.summary("pre"), self.summary("post")
    )
    self.assertFalse(kept)

  async def test_parametric_model_solve_uses_frozen_gate_and_sanity_checks(self):
    self.write(self.spec_path, PLANNER_JSON)
    await self.agent.build_and_freeze_spec_suite("Minimise cost.", "plan")
    model_path = os.path.join(self.workdir, "design_model.py")
    old_model = serve.PARAM_MODEL_PATH
    old_res = serve.MODEL_SOLVE_RESULT_PATH
    serve.PARAM_MODEL_PATH = model_path
    serve.MODEL_SOLVE_RESULT_PATH = os.path.join(self.workdir, "solve_res.json")
    self.addCleanup(setattr, serve, "PARAM_MODEL_PATH", old_model)
    self.addCleanup(setattr, serve, "MODEL_SOLVE_RESULT_PATH", old_res)
    self.write(
        model_path,
        "\n".join([
            "VARIABLES = {'thickness': {'type': 'float', 'low': 1.0, 'high': 10.0, 'baseline': 8.0}}",
            "DIRECTION = 'min'",
            "MONOTONICITY = [{'var': 'thickness', 'relation': 'non_decreasing', 'target': 'objective'}]",
            "def evaluate(x):",
            "  t = x['thickness']",
            "  return {",
            "      'objective': 100.0 * t,",
            "      'metrics': {'compressive_strength': {'value': 1000.0 * t, 'unit': 'psi'}},",
            "  }",
        ]),
    )
    res = await self.agent.run_parametric_model_solve(
        expected_baseline=800.0, direction="min"
    )
    self.assertIsNotNone(res)
    self.assertTrue(res["sanity_ok"], res.get("sanity_errors"))
    self.assertTrue(res["improved"])
    self.assertGreaterEqual(res["best_x"]["thickness"], 4.0)
    self.assertLess(res["best_obj"], 430.0)

    bad = await self.agent.run_parametric_model_solve(
        expected_baseline=999.0, direction="min"
    )
    self.assertIsNotNone(bad)
    self.assertFalse(bad["sanity_ok"])
    self.assertTrue(any("expected baseline" in e for e in bad["sanity_errors"]))
    self.assertEqual(self.read(self.design), "design v1")

  async def run_round(self, worker):
    """Runs optimization_round with `worker` standing in for the model."""
    self.write(self.spec_path, PLANNER_JSON)
    await self.agent.build_and_freeze_spec_suite("task", "plan")
    self.write(self.design, "design v1")
    self.write(self.second, "schedule v1")
    self.write_metrics(4500)
    calls = []

    async def fake_run_loop(msgs, tools, margin, **kwargs):
      calls.append({"msgs": list(msgs), "kwargs": kwargs})
      return await worker()

    self.agent.run_loop = fake_run_loop
    msgs = [{"role": "user", "content": "original task"}]
    out = await self.agent.optimization_round(
        "Size the feeder. Minimise the total installed cost.",
        msgs, self.summary("pre"), 0,
    )
    return out, msgs, calls

  async def test_round_keeps_a_compliant_improvement(self):
    async def worker():
      self.write(self.design, "design v2")
      self.write_metrics(4100)
      self.write_report(before=100, after=70)
      return self.summary("post")

    out, msgs, calls = await self.run_round(worker)
    self.assertTrue(out.startswith("post"))
    self.assertEqual(self.read(self.design), "design v2")
    self.assertEqual(len(calls), 1)
    self.assertEqual(calls[0]["kwargs"]["max_turns"], serve.OPT_MAX_TURNS)
    prompt = msgs[-1]["content"]
    self.assertIn("Minimise the total installed cost.", prompt)
    self.assertIn(self.report_path, prompt)
    self.assertIn(serve.VERIFY_SPEC_PATH, prompt)
    self.assertEqual(len(msgs), 2)  # prompt only, no restore note
    self.assertTrue(any("KEPT" in m for m in self.session.logs))

  async def test_round_reverts_and_tells_the_worker(self):
    async def worker():
      self.write(self.design, "design v2 (non-compliant)")
      self.write_metrics(2500)
      self.write_report(before=100, after=40)
      return self.summary("post")

    out, msgs, _ = await self.run_round(worker)
    self.assertTrue(out.startswith("pre"))
    self.assertEqual(self.read(self.design), "design v1")
    self.assertIn("restored", msgs[-1]["content"])
    self.assertIn("gate failed", msgs[-1]["content"])
    self.assertTrue(any("REVERTED" in m for m in self.session.logs))

  async def test_round_clears_a_stale_report_before_the_worker_runs(self):
    self.write_report(before=100, after=1)  # left over from some earlier run

    async def worker():
      self.write(self.design, "design v2")
      return self.summary("post")  # worker never writes a new report

    out, _, _ = await self.run_round(worker)
    self.assertTrue(out.startswith("pre"))
    self.assertEqual(self.read(self.design), "design v1")

  async def test_round_nudges_for_parametric_model_when_unimproved(self):
    turn = 0

    async def worker():
      nonlocal turn
      turn += 1
      if turn == 1:
        self.write_report(before=800, after=800)
        return self.summary("no-change")
      if turn == 2:
        self.write(
            serve.PARAM_MODEL_PATH,
            "\n".join([
                "VARIABLES = {'thickness': {'type': 'float', 'low': 1.0, 'high': 10.0, 'baseline': 8.0}}",
                "DIRECTION = 'min'",
                "def evaluate(x):",
                "  t = x['thickness']",
                "  return {'objective': 100.0 * t, 'metrics': {'compressive_strength': {'value': 1000.0 * t, 'unit': 'psi'}}}",
            ]),
        )
        return self.summary("modeled")
      self.write(self.design, "design v2 optimized")
      self.write_metrics(4200)
      self.write_report(before=800, after=420)
      return self.summary("optimized")

    out, _, calls = await self.run_round(worker)
    self.assertTrue(out.startswith("optimized"))
    self.assertEqual(len(calls), 3)
    self.assertEqual(self.read(self.design), "design v2 optimized")
    self.assertTrue(any("KEPT" in m for m in self.session.logs))

  async def test_round_skipped_while_deliverables_are_noncompliant(self):
    async def worker():
      raise AssertionError("worker must not run")

    self.write(self.spec_path, PLANNER_JSON)
    await self.agent.build_and_freeze_spec_suite("task", "plan")
    self.write(self.design, "design v1")
    self.write_metrics(3000)  # already failing the gate
    self.agent.run_loop = lambda *a, **k: worker()
    out = await self.agent.optimization_round(
        "Minimise the total installed cost.", [], self.summary("pre"), 0
    )
    self.assertTrue(out.startswith("pre"))
    self.assertTrue(any("not yet compliant" in m for m in self.session.logs))

  async def test_stale_report_cannot_justify_a_new_design(self):
    # optimization_round deletes any old report before the worker runs; this
    # checks that a report left from an earlier run would otherwise count.
    snapped = await self.start()
    self.write_report(before=100, after=10)
    await self.session.exec(f"rm -f {self.report_path}")
    self.write(self.design, "design v2")
    _, kept, _ = await self.agent.finish_optimization(
        snapped, self.summary("pre"), self.summary("post")
    )
    self.assertFalse(kept)

  async def test_parametric_model_solve_uses_frozen_gate_and_sanity_checks(self):
    self.write(self.spec_path, PLANNER_JSON)
    await self.agent.build_and_freeze_spec_suite("Minimise cost.", "plan")
    model_path = os.path.join(self.workdir, "design_model.py")
    old_model = serve.PARAM_MODEL_PATH
    old_res = serve.MODEL_SOLVE_RESULT_PATH
    serve.PARAM_MODEL_PATH = model_path
    serve.MODEL_SOLVE_RESULT_PATH = os.path.join(self.workdir, "solve_res.json")
    self.addCleanup(setattr, serve, "PARAM_MODEL_PATH", old_model)
    self.addCleanup(setattr, serve, "MODEL_SOLVE_RESULT_PATH", old_res)
    self.write(
        model_path,
        "\n".join([
            "VARIABLES = {'thickness': {'type': 'float', 'low': 1.0, 'high': 10.0, 'baseline': 8.0}}",
            "DIRECTION = 'min'",
            "MONOTONICITY = [{'var': 'thickness', 'relation': 'non_decreasing', 'target': 'objective'}]",
            "def evaluate(x):",
            "  t = x['thickness']",
            "  return {",
            "      'objective': 100.0 * t,",
            "      'metrics': {'compressive_strength': {'value': 1000.0 * t, 'unit': 'psi'}},",
            "  }",
        ]),
    )
    res = await self.agent.run_parametric_model_solve(
        expected_baseline=800.0, direction="min"
    )
    self.assertIsNotNone(res)
    self.assertTrue(res["sanity_ok"], res.get("sanity_errors"))
    self.assertTrue(res["improved"])
    self.assertGreaterEqual(res["best_x"]["thickness"], 4.0)
    self.assertLess(res["best_obj"], 430.0)

    bad = await self.agent.run_parametric_model_solve(
        expected_baseline=999.0, direction="min"
    )
    self.assertIsNotNone(bad)
    self.assertFalse(bad["sanity_ok"])
    self.assertTrue(any("expected baseline" in e for e in bad["sanity_errors"]))


class OptimizationRoundGatingTest(unittest.IsolatedAsyncioTestCase):
  """optimization_round must skip, without touching the worker, when it should."""

  def setUp(self):
    self.tmp = tempfile.TemporaryDirectory()
    self.addCleanup(self.tmp.cleanup)
    self.session = FakeSession(self.tmp.name)
    self.agent = serve.Agent(self.session)

    async def fail_run_loop(*args, **kwargs):  # pylint: disable=unused-argument
      raise AssertionError("worker must not run")

    self.agent.run_loop = fail_run_loop

  async def test_skips_without_an_objective(self):
    msgs = []
    out = await self.agent.optimization_round(
        "Give me the corrected subtotal in a memo.", msgs, "summary", 0
    )
    self.assertEqual(out, "summary")
    self.assertEqual(msgs, [])
    self.assertTrue(any("skipped" in m for m in self.session.logs))

  async def test_skips_when_time_is_short(self):
    self.session.time_left = lambda: 100.0
    out = await self.agent.optimization_round(
        "Minimise the total cost.", [], "summary", 50
    )
    self.assertEqual(out, "summary")
    self.assertTrue(any("not enough time" in m for m in self.session.logs))

  async def test_skips_when_disabled(self):
    old = serve.OPTIMIZE_ROUND
    serve.OPTIMIZE_ROUND = False
    self.addCleanup(setattr, serve, "OPTIMIZE_ROUND", old)
    out = await self.agent.optimization_round(
        "Minimise the total cost.", [], "summary", 0
    )
    self.assertEqual(out, "summary")


if __name__ == "__main__":
  unittest.main()
