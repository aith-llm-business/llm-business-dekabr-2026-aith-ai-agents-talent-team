"""Paid ЧП3 measurement: context assembly and employee draft for several models.

python -m evals.cp3.run results/checkpoint-3/runs --repeats 2
"""

import argparse
import hashlib
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from functools import partial
from importlib.metadata import version
from pathlib import Path
from time import monotonic

from tau2.utils import llm_utils

from agent.loop import SESSION_TIMEOUT, TURN_TIMEOUT, ContextAgent
from contracts.protocol import FINISH, MAX_CALLS

from ..cases import load_suite
from ..fingerprint import fingerprints
from ..measure import public_steps
from ..rubrics import evaluate, required_checks
from ..runner import Result, record
from . import usage
from .analyze import cost_usd
from .draft import check_draft, make_draft

CONFIG = Path(__file__).with_name("models.json")
OWN_INPUTS = ("draft.py", "run.py", "usage.py", "models.json")


def own_fingerprints():
    """ЧП3 inputs that the ЧП2 fingerprints do not cover."""
    return {
        name: hashlib.sha256(CONFIG.with_name(name).read_bytes()).hexdigest()
        for name in OWN_INPUTS
    }


def load_config():
    return json.loads(CONFIG.read_text(encoding="utf-8"))


def llm_args(config, spec):
    args = {
        "api_base": spec.get("api_base", config["api_base"]),
        "api_key": os.environ[config["key_env"]],
        "num_retries": 0,
        "max_retries": 0,
        "temperature": 0,
        "max_tokens": 2048,
        "tool_choice": "required",
        "parallel_tool_calls": False,
    }
    args.update(spec.get("args", {}))
    for name in spec.get("drop", []):
        args.pop(name, None)
    return args


def make_agent(config, spec):
    """The ЧП2 agent with another model. Prompts, tools and limits stay the same."""
    os.environ.setdefault("OPENCODE_API_KEY", os.environ[config["key_env"]])
    agent = ContextAgent()
    agent.model.llm = f"openai/{spec['id']}"
    agent.model.llm_args = llm_args(config, spec)
    return agent


def run_one(config, spec, fixture, repeat):
    with usage.capture() as calls:
        started = monotonic()
        agent = make_agent(config, spec) if fixture.user_id else None
        trace = record(fixture, agent)
        seconds = monotonic() - started
        checks = evaluate(fixture, trace)
        required = tuple(sorted(required_checks(fixture)))
        score = Result(
            fixture.case.id, fixture.case.group, trace.status, checks, required
        ).score

        context = draft = None
        status = trace.status
        if trace.status == "completed":
            context = next(e.arguments for e in reversed(trace.events) if e.name == FINISH)
            orders = [
                e.response["order"]
                for e in trace.events
                if e.name == "get_order_details" and e.response["outcome"] == "found"
            ]
            usage.set_stage("draft")
            args = llm_args(config, spec)
            args["timeout"] = TURN_TIMEOUT
            started = monotonic()
            try:
                draft = make_draft(
                    llm_utils.completion,
                    f"openai/{spec['id']}",
                    args,
                    fixture.case.message,
                    context,
                    orders,
                )
            except Exception:  # noqa: BLE001
                status = "draft_error"
            seconds += monotonic() - started

    # Our own pacing is not part of the pipeline latency.
    seconds -= sum(c["throttle_seconds"] for c in calls)
    draft_ok = draft is not None and check_draft(draft, context)
    known = [c for c in calls if c["input_tokens"] is not None]
    return {
        "model": spec["id"],
        "example_id": fixture.case.id,
        "repeat": repeat,
        "status": status,
        "context_score": score,
        "checks": checks,
        "steps": public_steps(fixture, trace.events),
        "draft_ok": draft_ok,
        "solved": bool(score and draft_ok),
        "seconds": round(seconds, 3),
        "model_calls": len(calls),
        "input_tokens": sum(c["input_tokens"] for c in known),
        "output_tokens": sum(c["output_tokens"] for c in known),
        "cached_tokens": sum(c["cached_tokens"] for c in known),
        "calls_without_usage": len(calls) - len(known),
        "cost_usd": cost_usd(calls, spec["price_usd_per_mtok"]),
        "calls": calls,
        "context": context,
        "draft": draft,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Directory for journals, never overwritten")
    parser.add_argument("--models", nargs="*", help="Subset of ids from models.json")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--workers", type=int, default=2, choices=range(1, 5))
    parser.add_argument("--limit", type=int, help="Only the first N cases, for a smoke test")
    args = parser.parse_args(argv)
    if not sys.flags.utf8_mode:
        parser.error("Run with PYTHONUTF8=1")
    config = load_config()
    if not os.environ.get(config["key_env"]):
        parser.error(f"Set {config['key_env']} in the process environment or .env")
    specs = [s for s in config["models"] if not args.models or s["id"] in args.models]
    if not specs or (args.models and len(specs) != len(args.models)):
        parser.error("Unknown model id")

    usage.install()
    suite = [f for f in load_suite() if f.case.group != "extra"][: args.limit]
    hashes, own_hashes = fingerprints(), own_fingerprints()
    args.output.mkdir(parents=True, exist_ok=True)
    for spec in specs:
        path = args.output / f"{spec['id'].replace('/', '_')}.json"
        if path.exists():
            parser.error(f"{path} already exists")
        settings = llm_args(config, spec)
        settings.pop("api_key")
        header = {
            "model": spec,
            "llm_args": settings,
            "priced_on": config["priced_on"],
            "max_calls": MAX_CALLS,
            "turn_timeout": TURN_TIMEOUT,
            "session_timeout": SESSION_TIMEOUT,
            "repeats": args.repeats,
            "workers": args.workers,
            "requests_per_minute": usage.REQUESTS_PER_MINUTE,
            "packages": {k: version(k) for k in ("tau2", "litellm", "openai")},
            "sha256": hashes,
            "cp3_sha256": own_hashes,
            "started_utc": datetime.now(timezone.utc).isoformat(),
        }
        jobs = [(f, r) for r in range(1, args.repeats + 1) for f in suite]
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            rows = []
            run = partial(run_one, config, spec)
            for row in pool.map(run, *zip(*jobs)):
                rows.append(row)
                errors = sorted({c["error"] for c in row["calls"] if c["error"]})
                print(
                    spec["id"],
                    row["example_id"],
                    row["status"],
                    "solved" if row["solved"] else "failed",
                    f"{row['seconds']}s",
                    *errors,
                    flush=True,
                )
        if (fingerprints(), own_fingerprints()) != (hashes, own_hashes):
            raise RuntimeError("Experiment inputs changed during measurement")
        with path.open("x", encoding="utf-8", newline="\n") as file:
            json.dump({"config": header, "rows": rows}, file, ensure_ascii=False, indent=1)
            file.write("\n")


if __name__ == "__main__":
    main()
