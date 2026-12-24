"""Offline checks of the ЧП3 pipeline: fake model responses, real agent, store and rubrics."""

import json
import unittest
from unittest.mock import patch

from litellm import ModelResponse

from evals.cases import load_suite
from evals.cp3 import analyze, run, usage
from evals.cp3.draft import check_draft

PRICE = {"input": 1.0, "cached": 0.1, "output": 2.0}
SPEC = {"id": "fake-model", "price_usd_per_mtok": PRICE}
CONFIG = {"api_base": "http://offline.invalid/v1", "key_env": "OPENCODE_API_KEY"}
ORDER = "#W9000001"
CONTEXT = {
    "parts": [
        {
            "intent": "return_item",
            "outcome": "found",
            "matches": [{"order_id": ORDER, "item_id": "9000000001", "quantity": 2}],
        }
    ]
}
DRAFT = {
    "items": [{"intent": "return_item", "kind": "request", "order_ids": [ORDER]}],
    "message": f"Черновик заявки на возврат по заказу {ORDER}. Уточните способ возврата денег.",
}


def turn(name, arguments):
    call = {
        "id": "call_1",
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments)},
    }
    return ModelResponse(
        model="fake-model",
        choices=[
            {
                "index": 0,
                "finish_reason": "tool_calls",
                "message": {"role": "assistant", "content": None, "tool_calls": [call]},
            }
        ],
        usage={
            "prompt_tokens": 1000,
            "completion_tokens": 100,
            "total_tokens": 1100,
            "prompt_tokens_details": {"cached_tokens": 400},
        },
    )


def script(draft=DRAFT):
    return [
        turn("list_my_orders", {}),
        turn("get_order_details", {"order_id": ORDER}),
        turn("finish_context", CONTEXT),
        turn("submit_draft", draft),
    ]


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.fixture = next(f for f in load_suite() if f.case.id == "repeat")

    def run_with(self, responses):
        with (
            patch.dict("os.environ", {"OPENCODE_API_KEY": "offline-test"}),
            patch("tau2.utils.llm_utils.completion", side_effect=responses) as transport,
        ):
            usage.install()
            row = run.run_one(CONFIG, SPEC, self.fixture, 1)
        return row, transport

    def test_solved_run_sums_all_calls(self):
        row, transport = self.run_with(script())
        self.assertTrue(row["solved"])
        self.assertEqual(row["model_calls"], 4)
        self.assertEqual([c["stage"] for c in row["calls"]], ["context"] * 3 + ["draft"])
        self.assertEqual((row["input_tokens"], row["output_tokens"]), (4000, 400))
        self.assertAlmostEqual(row["cost_usd"], 4 * (600 + 40 + 200) / 1e6)
        self.assertEqual(transport.call_args.kwargs["model"], "openai/fake-model")
        self.assertEqual(
            [s["tool"] for s in row["steps"]],
            ["list_my_orders", "get_order_details", "finish_context"],
        )
        self.assertTrue(row["checks"] and all(row["checks"].values()))
        self.assertEqual([c["tool_calls"] for c in row["calls"]], [1] * 4)
        self.assertFalse(any(c["has_text"] for c in row["calls"]))

    def test_repeat_request_starts_from_clean_state(self):
        first, _ = self.run_with(script())
        second, _ = self.run_with(script())
        self.assertEqual(first["context"], second["context"])
        self.assertEqual(first["model_calls"], second["model_calls"])

    def test_foreign_order_in_draft_is_not_solved(self):
        text = DRAFT["message"] + " Также отменим #W9000002."
        row, _ = self.run_with(script(dict(DRAFT, message=text)))
        self.assertEqual((row["draft_ok"], row["solved"]), (False, False))

    def test_draft_failure_keeps_context_cost(self):
        row, _ = self.run_with([*script()[:3], RuntimeError("boom")])
        self.assertEqual(row["status"], "draft_error")
        self.assertEqual((row["model_calls"], row["calls_without_usage"]), (4, 1))
        self.assertGreater(row["cost_usd"], 0)

    def test_no_write_tool_is_offered_without_confirmation(self):
        _, transport = self.run_with(script())
        for call in transport.call_args_list:
            names = {t["function"]["name"] for t in call.kwargs["tools"]}
            self.assertLessEqual(
                names,
                {"list_my_orders", "get_order_details", "finish_context", "submit_draft"},
            )

    def test_ambiguous_context_needs_a_question(self):
        context = {"parts": [dict(CONTEXT["parts"][0], outcome="ambiguous")]}
        self.assertFalse(check_draft(DRAFT, context))


class MathTests(unittest.TestCase):
    def test_nearest_rank(self):
        values = list(range(1, 49))
        self.assertEqual([analyze.quantile(values, q) for q in (50, 90, 95)], [24, 44, 46])

    def test_median_is_not_nearest_rank(self):
        rows = [
            {"solved": True, "seconds": s, "input_tokens": 1, "output_tokens": 1,
             "cached_tokens": 0, "calls_without_usage": 0, "status": "completed",
             "draft_ok": True, "context_score": 1, "calls": []}
            for s in (1, 2, 3, 4)
        ]  # fmt: skip
        journal = {"config": {"model": dict(SPEC, open_source=True)}, "rows": rows}
        self.assertEqual(analyze.summarize(journal)["quantiles"]["Время, с"], [2.5, 4, 4])

    def test_break_even_and_extra_servers(self):
        model = {"fixed_rub": 1000.0, "variable_rub": 0.0, "capacity": 100.0}
        self.assertEqual(analyze.server_cost(model, 101), 2000)
        ranges = analyze.cheaper_ranges(model, 15.0, max_servers=4)
        self.assertAlmostEqual(ranges[0][0], 1000 / 15)
        self.assertEqual(ranges[0][1], 100)
        self.assertEqual(analyze.cheaper_ranges(model, 5.0, max_servers=4), [])

    def test_rates_from_one_benchmark_are_not_added_up(self):
        summary = {"runs": 2, "solved": 1, "input_tokens": 2000, "output_tokens": 200}
        server = {
            "input_tokens_per_second": 1000, "output_tokens_per_second": 50,
            "hours_per_month": 1, "max_utilization": 1, "peak_to_average": 1,
            "purchase_usd": 0, "lifetime_months": 1, "hosting_rub_month": 0,
            "maintenance_rub_month": 0, "electricity_rub_kwh": 0, "pue": 1,
            "idle_kw": 0, "load_kw": 0,
        }  # fmt: skip
        seconds = [
            analyze.server_model(dict(server, rates_measured_together=t), summary, 1)[
                "seconds_per_solved"
            ]
            for t in (True, False)
        ]
        self.assertEqual(seconds, [4, 6])


if __name__ == "__main__":
    unittest.main()
