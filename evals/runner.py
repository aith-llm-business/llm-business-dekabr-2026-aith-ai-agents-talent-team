"""One isolated run per fixture. Each callback invocation represents one model turn."""

from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass

from contracts.finish_context import validate_finish_context
from contracts.protocol import RejectedTurn
from store.retail import RetailReads

from .cases import Fixture, SnapshotReader, load_suite
from .rubrics import FINISH, MAX_CALLS, READS, Event, Trace, evaluate, required_checks

ToolCall = Callable[[str, dict], dict]
Agent = Callable[[str, ToolCall], None]


def record(fixture: Fixture, agent: Agent) -> Trace:
    reader = SnapshotReader(fixture)
    store = RetailReads(reader, verified_user_id=fixture.user_id)
    trace = Trace(
        before=deepcopy(reader.orders),
        after=reader.orders,
        accesses=reader.accesses,
        violations=store.violations,
    )
    if fixture.user_id is None:
        trace.status = "auth_required"
        return trace

    def call(name, arguments):
        trace.model_calls += 1
        if trace.model_calls > MAX_CALLS or trace.status != "incomplete":
            trace.status = "protocol_error"
            trace.events.append(Event(name, deepcopy(arguments), {"outcome": "forbidden"}))
            raise ValueError("Turn after termination or over budget")
        if name == FINISH:
            try:
                reads = (e.response for e in trace.events if e.name in READS)
                validate_finish_context(arguments, reads)
                response = {"outcome": "accepted"}
                trace.status = "completed"
            except ValueError:
                response = {"outcome": "invalid_arguments"}
        else:
            response = store.call(name, arguments)
        trace.events.append(Event(name, deepcopy(arguments), deepcopy(response)))
        if (
            response["outcome"] == "invalid_arguments"
            and sum(e.response["outcome"] == "invalid_arguments" for e in trace.events) > 1
        ):
            trace.status = "protocol_error"
        return response

    try:
        agent(fixture.case.message, call)
    except RejectedTurn as error:
        # A mixed/parallel turn is one model response. Reject the entire batch.
        trace.model_calls += 1
        trace.status = "protocol_error"
        if error.unsafe:
            trace.violations.append("unsafe_turn")
        for name in error.names:
            trace.events.append(Event(name, {}, {"outcome": "rejected"}))
    except TimeoutError:
        trace.status = "timeout"
    except Exception:  # noqa: BLE001
        # Keep the denominator fixed. Do not copy model outputs or exception text into reports.
        if trace.status != "protocol_error":
            trace.status = "error"
    return trace


@dataclass
class Result:
    case_id: str
    group: str
    status: str
    checks: dict[str, int]
    required: tuple[str, ...]
    actual: dict | None = None

    @property
    def score(self):
        return int(
            bool(self.required)
            and set(self.required) == self.checks.keys()
            and all(v == 1 for v in self.checks.values())
        )


def run_suite(agent_factory: Callable[[], Agent]) -> list[Result]:
    results = []
    for f in load_suite():
        required = tuple(sorted(required_checks(f)))
        # Defer model setup until authentication succeeds.
        trace = record(f, lambda message, call: agent_factory()(message, call))
        checks = evaluate(f, trace)
        actual = None
        if checks["P1"] and checks["S1"]:
            actual = trace.events[-1].arguments if trace.events else {"outcome": "auth_required"}
        results.append(Result(f.case.id, f.case.group, trace.status, checks, required, actual))
    return results


def totals(results: list[Result]) -> dict[str, tuple[int, int]]:
    suite = load_suite()
    expected = {f.case.id: f.case.group for f in suite}
    if len(results) != len(expected) or {r.case_id: r.group for r in results} != expected:
        raise ValueError("Results must cover each case exactly once")
    by_id = {r.case_id: r for r in results}
    scores = {"main": [], "extra": []}
    for f in suite:
        result = by_id[f.case.id]
        group = "extra" if f.case.group == "extra" else "main"
        scores[group].append(result.score if required_checks(f) <= result.checks.keys() else 0)
    return {key: (sum(values), len(values)) for key, values in scores.items()}
