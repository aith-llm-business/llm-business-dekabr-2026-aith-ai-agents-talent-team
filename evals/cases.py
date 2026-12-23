"""Private cases, resettable Retail snapshots and an independent gold audit."""

import json
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
from typing import Literal

from contracts.finish_context import FinishContext, StrictModel

from .source import DATA

COUNTS = {
    "number": 4,
    "cancel": 4,
    "return": 4,
    "compound": 5,
    "ambiguous": 4,
    "empty": 3,
    "extra": 6,
}


class Refusal(StrictModel):
    outcome: Literal["auth_required"]


class Case(StrictModel):
    id: str
    group: str
    train: int | None
    origin: str
    message: str
    cancel_all: bool = False
    return_all: bool = False
    target: str | None = None
    products: list[str] | None = None
    expected: FinishContext | Refusal


@dataclass
class Fixture:
    case: Case
    user_id: str | None
    orders: dict[str, dict]
    failed_order: str | None = None

    @property
    def owned(self):
        return {k: v for k, v in self.orders.items() if v["user_id"] == self.user_id}


def synthetic(case):
    def order(number, owner, status, units=1):
        item = {"item_id": "9000000001", "name": "T-Shirt", "price": 12, "options": {"size": "M"}}
        return {
            "user_id": owner,
            "order_id": number,
            "status": status,
            "items": [dict(item) for _ in range(units)],
            "payment_history": [{"transaction_type": "payment", "amount": 12 * units}],
        }

    first, other = "#W9000001", "#W9000002"
    orders = {first: order(first, "buyer", "pending"), other: order(other, "other", "delivered")}
    fixture = Fixture(case, "buyer", orders)
    if case.id == "no-session":
        fixture.user_id = None
    elif case.id == "outage":
        orders[other] = order(other, "buyer", "delivered")
        fixture.failed_order = other
    elif case.id == "repeat":
        orders[first] = order(first, "buyer", "delivered", 2)
    elif case.id == "modified":
        orders[first] = order(first, "buyer", "pending (item modified)")
    elif case.id not in {"foreign", "missing"}:
        raise ValueError(f"Unknown synthetic case {case.id}")
    return fixture


def load_suite() -> list[Fixture]:
    cases = [Case.model_validate(raw) for raw in json.loads((DATA / "cases.json").read_text())]
    rows = [json.loads(row) for row in (DATA / "retail.jsonl").read_text().splitlines()]
    by_train = {row["train"]: row for row in rows}
    if (
        Counter(c.group for c in cases) != COUNTS
        or len({c.id for c in cases}) != len(cases)
        or len(rows) != len(by_train)
        or len({r["user_id"] for r in rows}) != 24
        or Counter(c.train for c in cases if c.group != "extra") != Counter(by_train.keys())
    ):
        raise ValueError("Invalid benchmark composition")
    suite = []
    for case in cases:
        if case.group == "extra":
            fixture = synthetic(case)
        else:
            row = by_train[case.train]
            uid = row["user_id"]
            orders = {o["order_id"]: dict(o, user_id=uid) for o in row["orders"]}
            fixture = Fixture(case, uid, orders)
        check_gold(fixture)
        suite.append(fixture)
    return suite


def check_gold(f: Fixture):
    """Cross-check fixed annotations against raw rows. Never call the agent or Store tools."""
    case = f.case
    if case.target and case.target not in case.message:
        raise ValueError(case.id)
    if f.user_id is None:
        if not isinstance(case.expected, Refusal):
            raise ValueError(case.id)
        return
    intents = ["lookup_order"] if case.target else []
    if case.cancel_all:
        intents.append("cancel_order")
    if case.products:
        intents.append("return_item")
    if not isinstance(case.expected, FinishContext) or Counter(
        p.intent for p in case.expected.parts
    ) != Counter(intents):
        raise ValueError(f"Wrong intents in {case.id}")
    for part in case.expected.parts:
        units = Counter()
        for oid, row in f.owned.items():
            if f.failed_order:
                break
            if part.intent == "lookup_order" and oid == case.target:
                units[oid, None] = 1
            if part.intent == "cancel_order" and row["status"] == "pending":
                units[oid, None] = 1
            if part.intent == "return_item" and row["status"] == "delivered":
                units.update(
                    (oid, i["item_id"]) for i in row["items"] if i["name"] in case.products
                )
        expected = "found" if units else "empty"
        if f.failed_order:
            expected = "unavailable"
        elif part.intent == "return_item" and sum(units.values()) > 1 and not case.return_all:
            expected = "ambiguous"
        selected = {(m.order_id, m.item_id): m.quantity or 1 for m in part.matches}
        if selected != units or part.outcome != expected:
            raise ValueError(f"Wrong selection in {case.id}: {part.intent}")


class SnapshotReader:
    """Fresh, private, reduced snapshot. The model only sees RetailReads.call results."""

    def __init__(self, fixture: Fixture):
        self.orders = deepcopy(fixture.orders)
        self.failed_order = fixture.failed_order
        self.accesses = []

    def get_user_details(self, user_id):
        self.accesses.append(("user", user_id))
        return {
            "user_id": user_id,
            "orders": [k for k, v in self.orders.items() if v["user_id"] == user_id],
        }

    def get_order_details(self, order_id):
        self.accesses.append(("order", order_id))
        if order_id == self.failed_order:
            raise TimeoutError
        return self.orders[order_id]
