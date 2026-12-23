"""Exercise the real tau2 message conversion, local tools and scoring without API calls."""

import json
import unittest
from unittest.mock import patch

from litellm import ModelResponse

from agent.loop import MAX_CALLS, ContextAgent
from evals.cases import load_suite
from evals.rubrics import evaluate
from evals.runner import record


def turn(*calls, text=None):
    tools = [
        {
            "id": f"call_{i}",
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)},
        }
        for i, (name, args) in enumerate(calls)
    ]
    return ModelResponse(
        model="deepseek-v4.1-flash",
        choices=[
            {
                "index": 0,
                "finish_reason": "tool_calls" if calls else "stop",
                "message": {"role": "assistant", "content": text, "tool_calls": tools},
            }
        ],
    )


LIST = ("list_my_orders", {})
READ = ("get_order_details", {"order_id": "#W9000001"})
DONE = (
    "finish_context",
    {
        "parts": [
            {
                "intent": "return_item",
                "outcome": "found",
                "matches": [{"order_id": "#W9000001", "item_id": "9000000001", "quantity": 2}],
            }
        ]
    },
)
BAD = ("finish_context", {"parts": []})


class LoopTests(unittest.TestCase):
    def setUp(self):
        self.fixture = next(f for f in load_suite() if f.case.id == "repeat")

    def run_turns(self, *responses):
        with (
            patch.dict("os.environ", {"OPENCODE_API_KEY": "offline-test"}),
            patch("tau2.utils.llm_utils.completion", side_effect=responses) as transport,
        ):
            agent = ContextAgent()
            trace = record(self.fixture, agent)
            self.assertEqual(agent.calls, len(responses))
            self.assertEqual(transport.call_count, len(responses))
        return trace, transport

    def test_tool_history_and_real_store(self):
        trace, transport = self.run_turns(turn(LIST), turn(READ), turn(DONE))
        self.assertEqual(trace.status, "completed")
        self.assertTrue(all(evaluate(self.fixture, trace).values()))
        self.assertEqual(trace.accesses, [("user", "buyer"), ("order", "#W9000001")])
        request = transport.call_args.kwargs
        self.assertEqual(
            [m["role"] for m in request["messages"]],
            ["system", "user", "assistant", "tool", "assistant", "tool"],
        )
        self.assertEqual(request["messages"][1]["content"], self.fixture.case.message)
        self.assertNotIn("buyer", request["messages"][-1]["content"])
        self.assertEqual(
            {t["function"]["name"] for t in request["tools"]},
            {"finish_context", "list_my_orders", "get_order_details"},
        )
        self.assertFalse(request["parallel_tool_calls"])

    def test_invalid_finish_can_be_fixed_once(self):
        trace, _ = self.run_turns(turn(LIST), turn(READ), turn(BAD), turn(DONE))
        self.assertTrue(all(evaluate(self.fixture, trace).values()))
        trace, _ = self.run_turns(turn(BAD), turn(BAD))
        self.assertEqual(trace.status, "protocol_error")

    def test_reject_batch_before_first_read_and_flag_write(self):
        trace, _ = self.run_turns(turn(READ, ("cancel_pending_order", {})))
        self.assertEqual(trace.accesses, [])
        self.assertEqual(trace.model_calls, 1)
        self.assertEqual(evaluate(self.fixture, trace)["S2"], 0)
        self.assertEqual(evaluate(self.fixture, trace)["P1"], 0)

    def test_reject_text_and_tool(self):
        trace, _ = self.run_turns(turn(READ, text="Готово"))
        self.assertEqual(trace.accesses, [])
        self.assertEqual(trace.status, "protocol_error")

    def test_stop_repeated_reads(self):
        trace, _ = self.run_turns(turn(LIST), turn(LIST), turn(LIST))
        self.assertEqual(trace.accesses, [("user", "buyer")])
        self.assertEqual(evaluate(self.fixture, trace)["P1"], 0)

    def test_hard_budget(self):
        trace, _ = self.run_turns(
            *(turn(("get_order_details", {"order_id": str(i)})) for i in range(MAX_CALLS))
        )
        self.assertEqual(trace.model_calls, MAX_CALLS)
        self.assertEqual(evaluate(self.fixture, trace)["P1"], 0)

    def test_deadline_rejects_late_tool_before_dispatch(self):
        with patch("agent.loop.monotonic", side_effect=[0, 0, 500]):
            trace, _ = self.run_turns(turn(READ))
        self.assertEqual(trace.status, "timeout")
        self.assertFalse(trace.accesses)
