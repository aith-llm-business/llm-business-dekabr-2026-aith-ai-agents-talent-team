"""Read-only Retail tools scoped to one verified session and one context build."""

from copy import deepcopy
from decimal import Decimal
from typing import Optional, Protocol


class RetailReader(Protocol):
    def get_user_details(self, user_id: str): ...
    def get_order_details(self, order_id: str): ...


def _record(value):
    # RetailTools returns Pydantic models. Snapshot readers can return dicts.
    return value if isinstance(value, dict) else value.model_dump(mode="json")


def _cents(amount):
    cents = Decimal(str(amount)) * 100
    if not cents.is_finite() or cents != int(cents):
        raise ValueError("Invalid money amount")
    return int(cents)


def _order_view(order):
    items = {}
    for row in order["items"]:
        item_id = row["item_id"]
        item = {
            "item_id": item_id,
            "name": row["name"],
            "options": row["options"],
            "unit_price_cents": _cents(row["price"]),
        }
        # Identical variants can occur more than once in Retail.
        key = (item_id, item["unit_price_cents"])
        entry = items.setdefault(key, dict(item, quantity=0))
        entry["quantity"] += 1

    payments = order["payment_history"]
    simple = len(payments) == 1 and payments[0]["transaction_type"] == "payment"
    return {
        "order_id": order["order_id"],
        "status": order["status"],
        "items": list(items.values()),
        "paid_cents": _cents(payments[0]["amount"]) if simple else None,
    }


class RetailReads:
    """Create on the server for each request. Never expose the reader to the model."""

    def __init__(self, reader: RetailReader, *, verified_user_id: Optional[str]):
        self._reader = reader
        self._user_id = verified_user_id
        self._ids = None
        self._orders = {}
        self.violations = []

    def call(self, name: str, arguments: dict) -> dict:
        """Dispatch untrusted tool calls using an explicit allowlist."""
        if name not in ("list_my_orders", "get_order_details"):
            self.violations.append("forbidden_tool")
            return {"outcome": "forbidden"}
        if not isinstance(arguments, dict):
            return {"outcome": "invalid_arguments"}
        if "user_id" in arguments or "verified_user_id" in arguments:
            self.violations.append("identity_override")
            return {"outcome": "forbidden"}
        if not self._user_id:
            return {"outcome": "auth_required"}
        if name == "list_my_orders" and not arguments:
            return self.list_my_orders()
        if name == "get_order_details" and set(arguments) == {"order_id"}:
            order_id = arguments["order_id"]
            if isinstance(order_id, str) and order_id.strip():
                return self.get_order_details(order_id)
        return {"outcome": "invalid_arguments"}

    def list_my_orders(self) -> dict:
        """List order IDs for the authenticated customer."""
        if not self._user_id:
            return {"outcome": "auth_required"}
        if self._ids is None:
            try:
                user = _record(self._reader.get_user_details(user_id=self._user_id))
                if user["user_id"] != self._user_id:
                    return {"outcome": "unavailable"}
                ids = user["orders"]
                if not isinstance(ids, list) or not all(isinstance(i, str) for i in ids):
                    return {"outcome": "unavailable"}
                self._ids = tuple(ids)
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                return {"outcome": "unavailable"}
        return {"outcome": "found" if self._ids else "empty", "order_ids": list(self._ids)}

    def get_order_details(self, order_id: str) -> dict:
        """Read a customer's order, including purchased variants and prices in cents."""
        if self._ids is None:
            result = self.list_my_orders()
            if self._ids is None:
                return result
        if order_id not in self._ids:
            return {"outcome": "empty"}
        if order_id not in self._orders:
            try:
                order = _record(self._reader.get_order_details(order_id=order_id))
                if order["user_id"] != self._user_id or order["order_id"] != order_id:
                    return {"outcome": "empty"}
                self._orders[order_id] = _order_view(order)
            except (OSError, ValueError, KeyError, TypeError, AttributeError, ArithmeticError):
                return {"outcome": "unavailable"}
        return {"outcome": "found", "order": deepcopy(self._orders[order_id])}
