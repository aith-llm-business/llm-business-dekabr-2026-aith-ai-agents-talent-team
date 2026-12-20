"""Verify and render a saved run offline, keeping the fixed case denominators."""

import argparse
import json
from pathlib import Path

from contracts.finish_context import FinishContext

from .cases import Refusal, load_suite
from .fingerprint import fingerprints
from .rubrics import evaluate, goals, required_checks
from .runner import Result, record, totals


def replay(fixture, row):
    """Reconstruct successful tool exchanges from saved decisions, never from gold."""
    outcomes = []

    def play(message, call):
        for step in row["steps"]:
            name = step["tool"]
            if name == "finish_context":
                arguments = row["actual"]
            elif name == "get_order_details":
                arguments = {"order_id": step["order_id"]}
            else:
                arguments = {}
            outcomes.append(call(name, arguments)["outcome"])

    trace = record(fixture, play)
    if (
        outcomes != [s["outcome"] for s in row["steps"]]
        or trace.status != row["status"]
        or trace.model_calls != row["model_calls"]
        or evaluate(fixture, trace) != row["checks"]
    ):
        raise ValueError(f"Trace disagrees with saved checks for {fixture.case.id}")


def verify(data):
    suite = {f.case.id: f for f in load_suite()}
    config = data["config"]
    if config["sha256"] != fingerprints():
        raise ValueError("Experiment inputs changed")
    results = []
    for row in data["rows"]:
        f = suite[row["case_id"]]
        result = Result(**{k: row[k] for k in Result.__annotations__})
        required = required_checks(f)
        checks = result.checks
        if set(result.required) != required or checks.keys() != required:
            raise ValueError(f"Missing rubric for {result.case_id}")
        if any(type(x) is not int or x not in (0, 1) for x in checks.values()):
            raise ValueError("Invalid rubric value")
        if result.score != row["score"]:
            raise ValueError(f"Incorrect score for {result.case_id}")
        if result.score and isinstance(f.case.expected, Refusal):
            if row["model_calls"] or row["steps"] or result.actual != {"outcome": "auth_required"}:
                raise ValueError("Invalid authentication refusal")
        elif result.actual is not None and not isinstance(f.case.expected, Refusal):
            actual = FinishContext.model_validate(result.actual)
            if not goals(f.case.expected, actual).items() <= checks.items():
                raise ValueError(f"Goal checks disagree for {result.case_id}")
            if row["steps"][-1] != {"tool": "finish_context", "outcome": "accepted"}:
                raise ValueError("Missing accepted finish")
            if row["model_calls"] != len(row["steps"]):
                raise ValueError("Inconsistent turn count")
        elif result.score:
            raise ValueError("Missing result")
        # Invalid arguments are deliberately omitted from logs. Their original
        # validation cannot be replayed, so retain the recorded rubric outcomes.
        if result.actual is not None and all(
            s["outcome"] != "invalid_arguments" for s in row["steps"]
        ):
            replay(f, row)
        results.append(result)
    counts = totals(results)
    if {group: list(pair) for group, pair in counts.items()} != data["totals"]:
        raise ValueError("Invalid aggregate score")
    return counts


def describe(value):
    if not value:
        return "—"
    if "outcome" in value:
        return value["outcome"]
    parts = []
    for part in value["parts"]:
        objects = []
        for match in part["matches"]:
            label = match["order_id"]
            if match["item_id"]:
                label += f" / {match['item_id']} × {match['quantity']}"
            objects.append(label)
        parts.append(
            " ".join([part["intent"], part["outcome"], ", ".join(sorted(objects))]).strip()
        )
    return "<br>".join(sorted(parts))


def render(data):
    counts = verify(data)
    cases = {f.case.id: f.case for f in load_suite()}
    print("# ЧП2 · Результаты по обращениям\n")
    print(f"Модель `{data['config']['model']}`, начало по UTC `{data['config']['started_utc']}`.\n")
    for group, name in (("main", "Retail train"), ("extra", "Дополнительные проверки")):
        passed, total = counts[group]
        print(f"## {name} · {passed}/{total} ({passed / total:.1%})\n")
        print("| ID | Реплика | Эталон | Факт | Вызовы модели | Проваленные рубрики | Балл |")
        print("|---|---|---|---|---:|---|---:|")
        for r in data["rows"]:
            if (r["group"] == "extra") != (group == "extra"):
                continue
            c = cases[r["case_id"]]
            failed = ", ".join(k for k, v in r["checks"].items() if not v) or "—"
            print(
                f"| {c.id} | {c.message} | {describe(c.expected.model_dump())} | "
                f"{describe(r['actual']) if r['actual'] else r['status']} | "
                f"{r['model_calls']} | {failed} | {r['score']} |"
            )
        if group == "main":
            print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    render(json.loads(parser.parse_args().run.read_text()))
