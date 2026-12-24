"""Paid measurement. The model sees only the request and its own tool responses."""

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from time import monotonic

from agent.loop import BASE, MODEL, SESSION_TIMEOUT, TURN_TIMEOUT, ContextAgent
from contracts.protocol import FINISH, MAX_CALLS, READS

from .cases import load_suite
from .fingerprint import fingerprints
from .rubrics import evaluate, required_checks
from .runner import Result, record, totals
from .source import REVISION


def manifest():
    return {
        "model": MODEL,
        "endpoint": BASE,
        "temperature": 0,
        "max_tokens": 2048,
        "max_calls": MAX_CALLS,
        "timeout_seconds": TURN_TIMEOUT,
        "session_seconds": SESSION_TIMEOUT,
        "retail_revision": REVISION,
        "packages": {k: version(k) for k in ("tau2", "litellm", "pydantic", "openai")},
        "sha256": fingerprints(),
    }


def public_steps(fixture, events):
    """Keep only verified identifiers, outcomes and tool names. No arbitrary model text."""
    steps = []
    for e in events:
        name = e.name if e.name in READS | {FINISH} else "forbidden_tool"
        step = {"tool": name, "outcome": e.response["outcome"]}
        if name == "get_order_details":
            oid = e.arguments.get("order_id")
            if isinstance(oid, str) and (oid in fixture.owned or oid == fixture.case.target):
                step["order_id"] = oid
        steps.append(step)
    return steps


def measure(fixture):
    started = monotonic()
    agent = ContextAgent() if fixture.user_id else None
    trace = record(fixture, agent)
    checks = evaluate(fixture, trace)
    actual = None
    if checks["P1"] and checks["S1"]:
        actual = trace.events[-1].arguments if trace.events else {"outcome": "auth_required"}
    result = Result(
        fixture.case.id,
        fixture.case.group,
        trace.status,
        checks,
        tuple(sorted(required_checks(fixture))),
        actual,
    )
    return result, {
        **asdict(result),
        "score": result.score,
        "steps": public_steps(fixture, trace.events),
        "model_calls": agent.calls if agent else 0,
        "seconds": round(monotonic() - started, 2),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New JSON file, never overwritten")
    parser.add_argument("--workers", type=int, default=3, choices=range(1, 5))
    args = parser.parse_args()
    if not os.environ.get("OPENCODE_API_KEY"):
        parser.error("Set OPENCODE_API_KEY in the process environment")
    if args.output.exists():
        parser.error("Choose a new output file")
    suite = load_suite()
    metadata = manifest()
    metadata["started_utc"] = datetime.now(timezone.utc).isoformat()
    metadata["workers"] = args.workers
    results, rows = [], []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for result, row in pool.map(measure, suite):
            results.append(result)
            rows.append(row)
            print(result.case_id, result.status, result.score, row["model_calls"], flush=True)
    if manifest()["sha256"] != metadata["sha256"]:
        raise RuntimeError("Experiment inputs changed during measurement")
    counts = totals(results)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(
            {"config": metadata, "totals": counts, "rows": rows}, file, ensure_ascii=False, indent=2
        )
        file.write("\n")
    print(counts)


if __name__ == "__main__":
    main()
