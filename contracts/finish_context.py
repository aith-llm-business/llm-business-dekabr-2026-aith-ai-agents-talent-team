"""Arguments of the internal finish_context tool. No access to cases or golds."""

from collections.abc import Iterable
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Identifier = Annotated[str, Field(min_length=1, pattern=r"^\S+$")]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Match(StrictModel):
    order_id: Identifier
    item_id: Identifier | None = Field(description="Variant ID, null for a whole order.")
    quantity: Annotated[int, Field(gt=0)] | None = Field(
        description="Units requested or available for clarification. Null for a whole order."
    )


class Part(StrictModel):
    intent: Literal["lookup_order", "cancel_order", "return_item"]
    outcome: Literal["found", "empty", "ambiguous", "unavailable"]
    matches: list[Match] = Field(
        description="Whole orders for lookup/cancel. For returns group units by order and variant. "
        "List all alternatives for ambiguous. Use [] for empty or unavailable."
    )

    @model_validator(mode="after")
    def check_selection(self):
        if bool(self.matches) != (self.outcome in ("found", "ambiguous")):
            raise ValueError("Only found and ambiguous require matches")
        keys = set()
        for match in self.matches:
            if self.intent == "return_item":
                if match.item_id is None or match.quantity is None:
                    raise ValueError("Return requires item_id and quantity")
            elif match.item_id is not None or match.quantity is not None:
                raise ValueError("Whole order requires null item_id and quantity")
            key = (match.order_id, match.item_id)
            if key in keys:
                raise ValueError("Combine repeated units in quantity")
            keys.add(key)
        if self.outcome == "ambiguous" and sum(m.quantity or 1 for m in self.matches) < 2:
            raise ValueError("Ambiguity requires at least two candidates")
        return self


class FinishContext(StrictModel):
    parts: list[Part] = Field(
        min_length=1, description="One part per request, including requests with no matches."
    )


def finish_tool() -> dict:
    """OpenAI/LiteLLM tool definition. Semantic constraints are checked on the server."""
    return {
        "type": "function",
        "function": {
            "name": "finish_context",
            "description": (
                "Finish reading without changing the store. lookup_order retrieves an order, "
                "cancel_order selects pending orders, return_item selects delivered items. "
                "Use found for all requested matches, ambiguous when a choice is needed, "
                "empty for no match, unavailable when a required read failed."
            ),
            "parameters": FinishContext.model_json_schema(),
        },
    }


def validate_finish_context(arguments: dict, reads: Iterable[dict]) -> FinishContext:
    """Use only the Store responses actually shown in this session before the call."""
    result = FinishContext.model_validate(arguments)
    orders = {}
    failed = False
    observed = False
    for response in reads:
        if response.get("outcome") == "unavailable":
            failed = True
        if response.get("outcome") in ("found", "empty"):
            observed = True
        if response.get("outcome") == "found" and "order" in response:
            order = response["order"]
            orders[order["order_id"]] = order

    used = {}
    for part in result.parts:
        if part.outcome == "unavailable" and not failed:
            raise ValueError("No failed read")
        if part.outcome == "empty" and not observed:
            raise ValueError("No successful read")
        for match in part.matches:
            order = orders.get(match.order_id)
            if order is None:
                raise ValueError("Order details not observed")
            if part.intent == "cancel_order" and order["status"] != "pending":
                raise ValueError("Only pending orders can be cancelled")
            if part.intent == "return_item":
                if order["status"] != "delivered":
                    raise ValueError("Only delivered items can be returned")
                available = sum(
                    i["quantity"] for i in order["items"] if i["item_id"] == match.item_id
                )
                key = (match.order_id, match.item_id)
                used[key] = used.get(key, 0) + match.quantity
                if used[key] > available:
                    raise ValueError("Variant or quantity not observed in this order")
    return result
