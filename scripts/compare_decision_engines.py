#!/usr/bin/env python3
"""Compares decision engines on the distinct test cases. Results come only from live runs of each engine."""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from cdm.inference.engines import create_decision_engine
from scripts.evaluate_cognition import distinct_cases


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engines", default="rule_fallback,tabular", help="Comma-separated: neural, tabular, llm, rule_fallback")
    parser.add_argument("--test-data", default="research/datasets/test.jsonl")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--yes", action="store_true", help="Required for the llm engine: sends test texts to the provider")
    args = parser.parse_args()

    names = [n.strip() for n in args.engines.split(",") if n.strip()]
    if "llm" in names and not args.yes:
        print("The llm engine sends test texts to the configured provider. Re-run with --yes.", file=sys.stderr)
        return 1
    cases = distinct_cases(args.test_data, args.limit)
    majority = max(
        sum(e.target_decision.selected_candidate_id == t for e in cases)
        for t in {e.target_decision.selected_candidate_id for e in cases}
    )
    report = {"cases": len(cases), "always_most_common_answer": round(majority / len(cases), 4), "engines": {}}
    for name in names:
        engine = create_decision_engine(name)
        started, answered, correct, confident_wrong = time.time(), 0, 0, 0
        for ex in cases:
            res = engine.decide(
                text=ex.input_text, structured_features=ex.structured_features, task="choice",
                candidates=[c.action_id for c in ex.candidate_actions],
            )
            if res.abstain:
                continue
            answered += 1
            ok = res.decision == ex.target_decision.selected_candidate_id
            correct += ok
            confident_wrong += (not ok) and (res.confidence or 0.0) > 0.9
        report["engines"][name] = {
            "answered": answered,
            "abstained": len(cases) - answered,
            "correct": correct,
            "accuracy_when_answered": round(correct / answered, 4) if answered else None,
            "correct_of_all": round(correct / len(cases), 4),
            "wrong_above_0.9": confident_wrong,
            "seconds": round(time.time() - started, 1),
        }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
