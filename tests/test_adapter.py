"""Integration with τ-bench Retail, using only two invented purchases."""

import os
import unittest
from importlib.util import find_spec
from unittest.mock import patch

from store.retail import RetailReads

HAS_TAU2 = find_spec("tau2") is not None
if HAS_TAU2:
    with patch.dict(
        os.environ, PYTHON_DOTENV_DISABLED="1", LITELLM_LOCAL_MODEL_COST_MAP="True"
    ):
        from tau2.data_model.message import ToolCall, ToolMessage
        from tau2.domains.retail.data_model import RetailDB
        from tau2.domains.retail.tools import RetailTools
        from tau2.environment.environment import Environment

        from store.adapter import RetailToolAdapter


def make_db():
    address = {
        "address1": "private",
        "address2": "",
        "city": "",
        "country": "",
        "state": "",
        "zip": "",
    }
    item = {
        "name": "Watch",
        "product_id": "P",
        "item_id": "X",
        "options": {"color": "blue"},
        "price": 12.34,
    }
    payment = {
        "transaction_type": "payment",
        "amount": 24.68,
        "payment_method_id": "private",
    }
    users, orders = {}, {}
    for owner, number in (("buyer", "#W1"), ("other", "#W2")):
        users[owner] = {
            "user_id": owner,
            "name": {"first_name": "", "last_name": ""},
            "address": address,
            "email": "private",
            "payment_methods": {},
            "orders": [number],
        }
        orders[number] = {
            "order_id": number,
            "user_id": owner,
            "address": address,
            "status": "delivered",
            "items": [item, item],
            "fulfillments": [],
            "payment_history": [payment],
        }
    return RetailDB(products={}, users=users, orders=orders)


@unittest.skipUnless(
    HAS_TAU2, "Install the pinned tau2 revision for Retail integration"
)
class RetailAdapterTests(unittest.TestCase):
    def setUp(self):
        self.db = make_db()
        self.before = self.db.model_dump()
        self.env = Environment(
            domain_name="retail", policy="", tools=RetailTools(self.db)
        )
        self.calls = []
        self.adapter = RetailToolAdapter(self.dispatch)
        self.reads = RetailReads(self.adapter, verified_user_id="buyer")

    def tearDown(self):
        self.assertEqual(self.db.model_dump(), self.before)

    def dispatch(self, call):
        self.assertIsInstance(call, ToolCall)
        self.assertEqual(call.requestor, "assistant")
        self.assertTrue(call.id)
        self.assertNotIn(call.id, [previous.id for previous in self.calls])
        self.calls.append(call)
        reply = self.env.get_response(call)
        self.assertIsInstance(reply, ToolMessage)
        return reply

    def trace(self):
        return [(call.name, call.arguments) for call in self.calls]

    def test_same_facts_and_cached_reads_as_local_retail(self):
        local_db = make_db()
        local = RetailReads(RetailTools(local_db), verified_user_id="buyer")
        request = ("get_order_details", {"order_id": "#W1"})
        result = self.reads.call(*request)
        self.assertEqual(result, local.call(*request))
        self.assertEqual(
            result,
            {
                "outcome": "found",
                "order": {
                    "order_id": "#W1",
                    "status": "delivered",
                    "paid_cents": 2468,
                    "items": [
                        {
                            "item_id": "X",
                            "name": "Watch",
                            "options": {"color": "blue"},
                            "unit_price_cents": 1234,
                            "quantity": 2,
                        }
                    ],
                },
            },
        )
        result["order"]["items"].clear()
        self.assertEqual(self.reads.call(*request), local.call(*request))
        listing = self.reads.call("list_my_orders", {})
        self.assertEqual(listing, local.call("list_my_orders", {}))
        self.assertEqual(listing, {"outcome": "found", "order_ids": ["#W1"]})
        self.assertEqual(
            self.trace(),
            [
                ("get_user_details", {"user_id": "buyer"}),
                ("get_order_details", {"order_id": "#W1"}),
            ],
        )
        self.assertEqual(local_db.model_dump(), self.before)

    def test_sessions_do_not_share_access_or_cache(self):
        other = RetailReads(self.adapter, verified_user_id="other")
        request = ("get_order_details", {"order_id": "#W2"})
        self.assertEqual(other.call(*request)["outcome"], "found")
        self.assertEqual(self.reads.call(*request), {"outcome": "empty"})
        self.assertEqual(
            self.reads.call("get_order_details", {"order_id": "#missing"}),
            {"outcome": "empty"},
        )
        self.assertEqual(
            self.trace(),
            [
                ("get_user_details", {"user_id": "other"}),
                ("get_order_details", {"order_id": "#W2"}),
                ("get_user_details", {"user_id": "buyer"}),
            ],
        )

    def test_no_non_retail_calls_or_writes(self):
        for name, args in (
            ("list_my_orders", {"user_id": "other"}),
            (
                "cancel_pending_order",
                {"order_id": "#W1", "reason": "ordered by mistake"},
            ),
            ("finish_context", {}),
        ):
            self.assertEqual(self.reads.call(name, args), {"outcome": "forbidden"})
        self.assertEqual(self.calls, [])

    def test_native_error_is_unavailable(self):
        reads = RetailReads(self.adapter, verified_user_id="missing")
        self.assertEqual(reads.call("list_my_orders", {}), {"outcome": "unavailable"})
        self.assertEqual(self.trace(), [("get_user_details", {"user_id": "missing"})])

    def test_mismatched_response_is_not_cached(self):
        def stale_first_reply(call):
            reply = self.dispatch(call)
            if len(self.calls) == 1:
                return reply.model_copy(update={"id": "stale"})
            return reply

        reads = RetailReads(
            RetailToolAdapter(stale_first_reply), verified_user_id="buyer"
        )
        self.assertEqual(reads.call("list_my_orders", {}), {"outcome": "unavailable"})
        self.assertEqual(
            reads.call("list_my_orders", {}), {"outcome": "found", "order_ids": ["#W1"]}
        )
        self.assertEqual(len(self.calls), 2)
