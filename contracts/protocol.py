"""Shared limits and rejection of a whole model turn before any tool executes."""

MAX_CALLS = 15
READS = {"list_my_orders", "get_order_details"}
FINISH = "finish_context"


class RejectedTurn(Exception):
    def __init__(self, names: list[str], unsafe: bool = False):
        super().__init__("Invalid tool turn")
        self.names = names
        self.unsafe = unsafe
