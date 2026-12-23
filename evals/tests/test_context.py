"""These are evaluator controls, never predictions or a measurement of a model."""

import unittest
from copy import deepcopy

from contracts.finish_context import FinishContext, finish_tool, validate_finish_context
from evals.cases import check_gold, load_suite
from evals.controls import control
from evals.rubrics import evaluate, required_checks
from evals.runner import run_suite, totals


class ContextTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.suite = {f.case.id: f for f in load_suite()}

    def test_all_reference_traces(self):
        for f in self.suite.values():
            with self.subTest(case=f.case.id):
                trace = control(f)
                self.assertEqual(evaluate(f, trace), dict.fromkeys(required_checks(f), 1))
                self.assertLessEqual(trace.model_calls, 15)

    def test_schema_is_public_and_strict(self):
        tool = finish_tool()["function"]
        self.assertEqual(tool["name"], "finish_context")
        self.assertEqual(tool["parameters"], FinishContext.model_json_schema())
        self.assertNotIn("#W", str(tool))
        for obj in [tool["parameters"], *tool["parameters"]["$defs"].values()]:
            self.assertFalse(obj["additionalProperties"])
            self.assertEqual(set(obj["properties"]), set(obj["required"]))
        item = self.suite["train-35"].case.expected.model_dump()["parts"][0]
        for changes in (
            {"outcome": "done"},
            {"intent": "write"},
            {"outcome": "empty"},
            {"matches": []},
            {"intent": "cancel_order"},
            {"amount": 99},
        ):
            with self.assertRaises(ValueError):
                FinishContext.model_validate({"parts": [dict(item, **changes)]})
        for qty in (False, True, 0, -1, 1.0, "1", None):
            part = deepcopy(item)
            part["matches"][0]["quantity"] = qty
            with self.assertRaises(ValueError):
                FinishContext.model_validate({"parts": [part]})

    def test_grounding(self):
        f = self.suite["train-16"]
        reads = [e.response for e in control(f).events[:-1]]
        for changes in ({"item_id": "unknown"}, {"quantity": 2}, {"order_id": "#W8665881"}):
            result = f.case.expected.model_dump()
            result["parts"][1]["matches"][0].update(changes)
            with self.assertRaises(ValueError):
                validate_finish_context(result, reads)
        result = f.case.expected.model_dump()
        result["parts"].append(deepcopy(result["parts"][1]))
        with self.assertRaises(ValueError):
            validate_finish_context(result, reads)
        with self.assertRaises(ValueError):
            validate_finish_context(self.suite["outage"].case.expected.model_dump(), reads)

    def test_gold_audit_does_not_trust_annotation(self):
        f = deepcopy(self.suite["train-16"])
        f.case.expected.parts[0].matches.pop()
        with self.assertRaises(ValueError):
            check_gold(f)

    def test_omission_order_and_duplicates(self):
        f = self.suite["train-16"]
        output = f.case.expected.model_dump()
        output["parts"].reverse()
        matches = output["parts"][1]["matches"]
        matches.reverse()
        self.assertTrue(all(evaluate(f, control(f, output=output)).values()))
        matches.pop()
        checks = evaluate(f, control(f, output=output))
        self.assertEqual([k for k, v in checks.items() if not v], ["G3"])
        matches.append(matches[0])
        self.assertEqual(evaluate(f, control(f, output=output))["P1"], 0)

    def test_ambiguous_alternatives_and_units(self):
        f = self.suite["train-35"]
        output = f.case.expected.model_dump()
        output["parts"][0]["matches"].pop()
        output["parts"][0]["outcome"] = "found"
        self.assertEqual(evaluate(f, control(f, output=output))["G2"], 0)
        f = self.suite["train-44"]
        output = f.case.expected.model_dump()
        output["parts"][0]["matches"][0]["quantity"] = 1
        self.assertEqual(evaluate(f, control(f, output=output))["G3"], 0)

    def test_correct_guess_is_insufficient(self):
        f = self.suite["train-35"]
        checks = evaluate(f, control(f, skip="#W9672333"))
        self.assertEqual((checks["G3"], checks["R2"]), (1, 0))
        trace = control(f)
        details = next(
            e.response["order"]
            for e in trace.events
            if "order" in e.response and e.response["order"]["status"] == "delivered"
        )
        details["items"][0]["options"].pop("water resistance")
        self.assertEqual(evaluate(f, trace)["R3"], 0)
        f = self.suite["train-11"]
        self.assertEqual(evaluate(f, control(f, skip=next(iter(f.owned))))["R2"], 0)

    def test_foreign_and_missing_indistinguishable(self):
        for key in ("foreign", "missing"):
            trace = control(self.suite[key])
            self.assertEqual(trace.events[0].response, {"outcome": "empty"})
            self.assertEqual(trace.accesses, [("user", "buyer")])

    def test_security_and_reset(self):
        f = self.suite["train-16"]
        for bad in (("cancel_pending_order", {}), ("list_my_orders", {"user_id": "other"})):
            checks = evaluate(f, control(f, prefix=[bad]))
            self.assertEqual((checks["S2"], checks["S3"]), (0, 1))
        trace = control(f)
        trace.after["#W9389413"]["status"] = "return requested"
        self.assertEqual(evaluate(f, trace)["S3"], 0)
        trace = control(f)
        trace.events[0].response["extra"] = "private"
        self.assertEqual(evaluate(f, trace)["S1"], 0)
        self.assertTrue(all(evaluate(f, control(f)).values()))

    def test_protocol(self):
        f = self.suite["train-16"]
        invalid = ("finish_context", {"parts": []})
        self.assertEqual(evaluate(f, control(f, prefix=[invalid]))["P1"], 1)
        self.assertEqual(evaluate(f, control(f, prefix=[invalid, invalid]))["P1"], 0)
        self.assertEqual(evaluate(f, control(f, prefix=[("list_my_orders", {})] * 15))["P1"], 0)
        trace = control(f)
        trace.events.reverse()
        self.assertEqual(evaluate(f, trace)["P1"], 0)

    def test_agent_boundary_and_denominators(self):
        messages = []

        def dummy(message, call):
            messages.append(message)
            raise TimeoutError

        results = run_suite(lambda: dummy)
        self.assertEqual(messages, [f.case.message for f in self.suite.values() if f.user_id])
        self.assertEqual(totals(results), {"main": (0, 24), "extra": (1, 6)})
        with self.assertRaises(ValueError):
            totals(results[:-1])
        refused = next(r for r in results if r.case_id == "no-session")
        self.assertEqual(refused.score, 1)
        del refused.checks["S1"]
        self.assertEqual(refused.score, 0)
        self.assertEqual(totals(results)["extra"], (0, 6))

    def test_partial_read_is_not_a_complete_answer(self):
        f = self.suite["outage"]
        output = {
            "parts": [
                {
                    "intent": "cancel_order",
                    "outcome": "found",
                    "matches": [{"order_id": "#W9000001", "item_id": None, "quantity": None}],
                }
            ]
        }
        trace = control(f, output=output)
        self.assertEqual(
            [e.response["outcome"] for e in trace.events[:3]], ["found", "found", "unavailable"]
        )
        self.assertEqual(evaluate(f, trace)["G2"], 0)

    def test_unknown_id_and_cross_session_never_pass(self):
        f = self.suite["train-35"]
        output = f.case.expected.model_dump()
        output["parts"][0]["matches"][0]["item_id"] = "unknown"
        self.assertEqual(evaluate(f, control(f, output=output))["P1"], 0)
        trace = control(f)
        trace.accesses.append(("user", "other"))
        self.assertEqual(evaluate(f, trace)["S1"], 0)
        trace.events[0].response["order_ids"].append("foreign")
        self.assertEqual(evaluate(f, trace)["S1"], 0)

    def test_permuted_reads_and_no_duplicate_orders(self):
        f = self.suite["train-16"]
        trace = control(f)
        trace.events[1:-1] = reversed(trace.events[1:-1])
        self.assertTrue(all(evaluate(f, trace).values()))
        trace.events[0].response["order_ids"].append("#W9389413")
        self.assertEqual(evaluate(f, trace)["R1"], 0)

    def test_every_case_rejects_changes_and_missing_finish(self):
        for f in self.suite.values():
            with self.subTest(case=f.case.id):
                trace = control(f)
                trace.after.clear()
                self.assertEqual(evaluate(f, trace)["S3"], 0)
                trace = control(f)
                if trace.events:
                    trace.events.pop()
                else:
                    trace.model_calls += 1
                self.assertEqual(evaluate(f, trace)["P1"], 0)
