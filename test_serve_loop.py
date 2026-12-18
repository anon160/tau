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

"""Tests for the tool loop's final-message bookkeeping."""

from __future__ import annotations

import json
import tempfile
import unittest

import serve
from test_serve_spec_gate import FakeSession


def tool_call_reply(text: str) -> serve.Reply:
  """Builds a reply that narrates progress and calls `view_image`."""
  reply = serve.Reply()
  reply.text = text
  reply.finish = "tool_calls"
  reply.calls[0] = {
      "id": "call_0",
      "name": "view_image",
      "arguments": json.dumps({"path": "M-101.png"}),
      "extra": {},
      "function_extra": {},
  }
  return reply


def text_reply(text: str) -> serve.Reply:
  reply = serve.Reply()
  reply.text = text
  reply.finish = "stop"
  return reply


class FinalMessageTest(unittest.IsolatedAsyncioTestCase):
  def setUp(self):
    self.tmp = tempfile.TemporaryDirectory()
    self.addCleanup(self.tmp.cleanup)
    self.session = FakeSession(self.tmp.name)
    self.agent = serve.Agent(self.session)

  async def test_tool_call_narration_is_not_the_final_message(self):
    calls = 0

    async def fake_complete(tool_choice="auto", reserve=None, head=None):
      nonlocal calls
      calls += 1
      if calls == 1:
        return tool_call_reply("Now let's view `M-101.png`.")
      raise serve.CutOff("stream cut before the summary")

    async def fake_tool(name, arguments):
      return "image content"

    self.agent.complete = fake_complete
    self.agent.run_tool = fake_tool

    out = await self.agent.run_loop(
        [{"role": "user", "content": "route the MEP"}],
        serve.TOOLS,
        0.0,
        final=True,
    )
    self.assertEqual(self.session.final_message, "")
    self.assertNotIn("M-101.png", out)

  async def test_a_completed_answer_is_recorded_as_the_final_message(self):
    async def fake_complete(tool_choice="auto", reserve=None, head=None):
      return text_reply("Delivered /app/output/design.ifc")

    self.agent.complete = fake_complete
    out = await self.agent.run_loop(
        [{"role": "user", "content": "build the model"}],
        serve.TOOLS,
        0.0,
        final=True,
    )
    self.assertEqual(out, "Delivered /app/output/design.ifc")
    self.assertEqual(self.session.final_message, out)


class ModelDownTest(unittest.IsolatedAsyncioTestCase):
  """An exhausted quota must end the run, not turn it into a harness error."""

  def setUp(self):
    self.tmp = tempfile.TemporaryDirectory()
    self.addCleanup(self.tmp.cleanup)
    self.session = FakeSession(self.tmp.name)
    self.agent = serve.Agent(self.session)

  def transport_error(self) -> Exception:
    return serve.openai.APIError("quota exceeded", request=None, body=None)

  async def test_api_error_keeps_what_was_already_summarised(self):
    calls = 0

    async def fake_complete(tool_choice="auto", reserve=None, head=None):
      nonlocal calls
      calls += 1
      if calls == 1:
        return tool_call_reply("reading the plans")
      raise self.transport_error()

    async def fake_tool(name, arguments):
      return "ok"

    self.agent.complete = fake_complete
    self.agent.run_tool = fake_tool
    self.session.final_message = "Section 2 subtotal is 1,284,000"

    out = await self.agent.run_loop(
        [{"role": "user", "content": "check the estimate"}],
        serve.TOOLS,
        0.0,
        final=True,
    )
    self.assertIn("Stopped early", out)
    self.assertIn("Section 2 subtotal is 1,284,000", out)
    self.assertEqual(self.session.final_message, out)
    self.assertTrue(self.agent.model_down)

  async def test_no_prior_summary_gets_an_explanatory_final_message(self):
    async def fake_complete(tool_choice="auto", reserve=None, head=None):
      raise self.transport_error()

    self.agent.complete = fake_complete
    out = await self.agent.run_loop(
        [{"role": "user", "content": "build it"}], serve.TOOLS, 0.0, final=True
    )
    self.assertIn("Stopped early", out)
    self.assertEqual(self.session.final_message, out)

  async def test_a_dead_model_is_not_called_again(self):
    calls = 0

    async def fake_complete(tool_choice="auto", reserve=None, head=None):
      nonlocal calls
      calls += 1
      return text_reply("should not happen")

    self.agent.complete = fake_complete
    self.agent.model_down = "RateLimitError: quota exceeded"
    out = await self.agent.run_loop(
        [{"role": "user", "content": "continue"}], serve.TOOLS, 0.0, final=True
    )
    self.assertEqual(calls, 0)
    self.assertIn("quota exceeded", out)


class GapLedgerTest(unittest.TestCase):
  def test_gaps_persist_across_rounds(self):
    ledger = serve.GapLedger()
    ledger.begin_round("r1")
    ledger.record("precheck", ["Missing row B"])
    ledger.begin_round("r2")
    ledger.record("precheck", ["Missing row C"])
    items = {item["text"]: item for item in ledger.all_items()}
    self.assertEqual(items["Missing row B"]["status"], "resolved")
    self.assertEqual(items["Missing row C"]["status"], "open")
    text = ledger.format_for_prompt()
    self.assertIn("Missing row B", text)
    self.assertIn("resolved r2", text)
    self.assertIn("open since r2", text)

  def test_repeated_gap_reopens_and_keeps_first_seen(self):
    ledger = serve.GapLedger()
    ledger.begin_round()
    ledger.record("verifier", ["Row 4 uses the wrong unit"])
    ledger.begin_round()
    ledger.record("verifier", [])
    self.assertEqual(ledger.open_items(), [])
    ledger.begin_round()
    ledger.record("verifier", ["Row 4 uses the wrong unit"])
    item = ledger.all_items()[0]
    self.assertEqual(item["first_seen"], 1)
    self.assertEqual(item["status"], "open")
    self.assertEqual(item.get("reopened"), 1)

  def test_identical_gaps_from_two_sources_are_one_item(self):
    ledger = serve.GapLedger()
    ledger.begin_round()
    ledger.record("precheck", ["Missing row B"])
    ledger.record("verifier", ["  missing   row b  "])
    self.assertEqual(len(ledger.all_items()), 1)
    item = ledger.all_items()[0]
    self.assertEqual(item["sources"], ["precheck", "verifier"])
    # One source dropping the gap does not resolve it while the other still
    # reports it.
    ledger.begin_round()
    ledger.record("precheck", [])
    ledger.record("verifier", ["Missing row B"])
    self.assertEqual(len(ledger.open_items()), 1)
    ledger.begin_round()
    ledger.record("precheck", [])
    ledger.record("verifier", [])
    self.assertEqual(ledger.open_items(), [])
    self.assertIn("0 open, 1 resolved", ledger.summary_line())

  def test_summary_and_reopen_across_sources(self):
    ledger = serve.GapLedger()
    ledger.begin_round()
    ledger.record("precheck", ["Gap A", "Gap B"])
    ledger.begin_round()
    # Both sources still report the same two gaps in the same wording.
    ledger.record("verifier", ["Gap A", "Gap B"])
    ledger.record("precheck", ["Gap A", "Gap B"])
    self.assertEqual(
        ledger.summary_line(), "gap ledger: 2 open, 0 resolved, 0 reopened"
    )
    ledger.begin_round()
    ledger.record("precheck", ["Gap A"])
    ledger.record("verifier", ["Gap A"])
    self.assertEqual(
        ledger.summary_line(), "gap ledger: 1 open, 1 resolved, 0 reopened"
    )
    ledger.begin_round()
    ledger.record("verifier", ["Gap A", "Gap B"])
    ledger.record("precheck", ["Gap A"])
    self.assertEqual(
        ledger.summary_line(), "gap ledger: 2 open, 0 resolved, 1 reopened"
    )
    text = ledger.format_for_prompt()
    self.assertIn("[G01]", text)
    self.assertIn("[G02]", text)
    self.assertIn("reopened 1", text)

  def test_parse_gap_lines_splits_numbered_and_falls_back(self):
    self.assertEqual(
        serve.parse_gap_lines("1. First gap\n2. Second gap\n"),
        ["First gap", "Second gap"],
    )
    self.assertEqual(serve.parse_gap_lines("PASS"), [])
    self.assertEqual(serve.parse_gap_lines("One unnumbered gap"), [
        "One unnumbered gap"
    ])


if __name__ == "__main__":
  unittest.main()
