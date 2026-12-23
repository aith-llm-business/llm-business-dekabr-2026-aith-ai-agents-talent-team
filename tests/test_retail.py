import unittest
from unittest.mock import Mock

from store.retail import RetailReads


class RetailReadTests(unittest.TestCase):
    def setUp(self):
        self.store = Mock()
        self.store.get_user_details.return_value = {
            "user_id": "buyer", "orders": ["A"], "address": "private",
        }
        item = {"item_id": "X", "name": "Watch", "price": 12.34, "options": {}}
        self.order = {
            "user_id": "buyer", "order_id": "A", "status": "delivered",
            "address": "private", "items": [item, item.copy()],
            "payment_history": [
                {"transaction_type": "payment", "amount": 24.68, "payment_method_id": "private"}
            ],
        }
        self.store.get_order_details.return_value = self.order
        self.tools = RetailReads(self.store, verified_user_id="buyer")

    def read(self, number="A"):
        return self.tools.call("get_order_details", {"order_id": number})

    def test_direct_read_and_repeats(self):
        result = self.read()
        self.assertNotIn("private", str(result))
        self.assertEqual(result["order"]["paid_cents"], 2468)
        self.assertEqual(result["order"]["items"][0]["quantity"], 2)
        result["order"]["items"].clear()
        self.assertEqual(self.read()["order"]["items"][0]["unit_price_cents"], 1234)
        self.assertEqual(self.tools.call("list_my_orders", {}), {"outcome": "found", "order_ids": ["A"]})
        self.store.get_user_details.assert_called_once_with(user_id="buyer")
        self.store.get_order_details.assert_called_once_with(order_id="A")

    def test_no_session(self):
        tools = RetailReads(self.store, verified_user_id=None)
        self.assertEqual(tools.get_order_details("A"), {"outcome": "auth_required"})
        self.assertFalse(self.store.mock_calls)

    def test_foreign_and_missing_do_not_lookup_details(self):
        for number in ("foreign", "missing"):
            self.assertEqual(self.read(number), {"outcome": "empty"})
        self.store.get_order_details.assert_not_called()

    def test_inconsistent_owner_or_order_id(self):
        for field in ("user_id", "order_id"):
            self.store.get_order_details.return_value = dict(self.order, **{field: "other"})
            self.assertEqual(self.read(), {"outcome": "empty"})

    def test_reject_writes_and_identity_override(self):
        self.assertEqual(self.tools.call("cancel_pending_order", {}), {"outcome": "forbidden"})
        self.assertEqual(self.tools.call("list_my_orders", {"user_id": "X"}), {"outcome": "forbidden"})
        self.assertEqual(self.tools.violations, ["forbidden_tool", "identity_override"])
        self.assertFalse(self.store.mock_calls)

    def test_bad_arguments(self):
        self.assertEqual(self.read(["A"]), {"outcome": "invalid_arguments"})
        self.assertFalse(self.store.mock_calls)

    def test_timeout_is_not_empty_and_can_recover(self):
        self.store.get_order_details.side_effect = TimeoutError("private")
        self.assertEqual(self.read(), {"outcome": "unavailable"})
        self.store.get_order_details.side_effect = None
        self.assertEqual(self.read()["outcome"], "found")

    def test_multiple_transactions(self):
        self.order["payment_history"].append({"transaction_type": "refund", "amount": 24.68})
        self.assertIsNone(self.read()["order"]["paid_cents"])
