"""Reference playback for checking the evaluator itself. Never used by run_suite."""

from .runner import record


def control(f, *, output=None, skip=None, prefix=()):
    """Play a hand-labelled trace through the real RetailReads and server validator."""

    def play(message, call):
        for name, args in prefix:
            call(name, args)
        if f.case.target:
            ids = [f.case.target]
        else:
            ids = call("list_my_orders", {})["order_ids"]
        for oid in ids:
            if oid != skip:
                call("get_order_details", {"order_id": oid})
        call("finish_context", output if output is not None else f.case.expected.model_dump())

    return record(f, play)
