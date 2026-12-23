"""Bridge RetailReads to the native τ-bench tool protocol."""

from collections.abc import Callable
from uuid import uuid4

from tau2.data_model.message import ToolCall, ToolMessage
from tau2.domains.retail.data_model import Order, User


class RetailToolAdapter:
    """Server-side RetailReader. Only RetailReads.call faces the model."""

    def __init__(self, dispatch: Callable[[ToolCall], ToolMessage]):
        self._dispatch = dispatch

    def get_user_details(self, user_id: str) -> User:
        return User.model_validate_json(self._read("get_user_details", user_id=user_id))

    def get_order_details(self, order_id: str) -> Order:
        return Order.model_validate_json(self._read("get_order_details", order_id=order_id))

    def _read(self, name: str, **arguments: str) -> str:
        call = ToolCall(id=uuid4().hex, name=name, arguments=arguments, requestor="assistant")
        reply = self._dispatch(call)
        if (
            reply.id != call.id
            or reply.requestor != call.requestor
            or reply.error
            or reply.execution_status != "executed"
            or reply.content is None
        ):
            raise ValueError("Invalid Retail tool response")
        return reply.content
