"""Inspect a control trace without running a language model."""

import argparse
import json
from dataclasses import asdict

from .cases import load_suite
from .controls import control
from .rubrics import evaluate


def main():
    suite = {f.case.id: f for f in load_suite()}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", nargs="?", choices=suite)
    args = parser.parse_args()
    print("Контроль оценщика на эталонах. Модель не запускалась.")
    failures = 0
    for f in [suite[args.case]] if args.case else suite.values():
        trace = control(f)
        checks = evaluate(f, trace)
        if args.case:
            print(f.case.message)
            print(json.dumps([asdict(e) for e in trace.events], ensure_ascii=False, indent=2))
        print(f.case.id, trace.status, " ".join(f"{k}={v}" for k, v in checks.items()))
        failures += not all(checks.values())
    if failures:
        raise SystemExit(f"Ошибок в контрольных трассах — {failures}")


if __name__ == "__main__":
    main()
