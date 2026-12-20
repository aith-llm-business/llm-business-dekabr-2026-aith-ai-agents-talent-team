"""Content hashes for the fixed measurement inputs."""

import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def fingerprints():
    files = (
        "agent/instructions.txt",
        "agent/policy.md",
        "agent/loop.py",
        "contracts/finish_context.py",
        "contracts/protocol.py",
        "store/retail.py",
        "evals/cases.py",
        "evals/rubrics.py",
        "evals/runner.py",
        "evals/data/cases.json",
        "evals/data/retail.jsonl",
    )
    return {k: hashlib.sha256((ROOT / k).read_bytes()).hexdigest() for k in files}
