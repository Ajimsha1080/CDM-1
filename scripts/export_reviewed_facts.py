#!/usr/bin/env python3
"""Exports reviewers' answers on a workflow's real cases, as labelled messages for measuring.

Only decided cases whose tenant allowed it, with no attack signal and with the reviewer's answers to the questions.
For any workflow: --workflow loan_hardship (default: the built-in refund workflow). The output feeds
scripts/measure_text_encoders.py --train ... --test ... . Keep a test file for measuring only: once something is
trained on it, it no longer shows accuracy on unseen messages.
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from cdm.learning.human_decisions import HumanDecisionStore
from cdm.workflows.refund import FACT_QUESTIONS


def reviewed_rows(cases, workflow: str = "refund"):
    for case in cases:
        facts = case.reviewed_facts or {}
        if case.workflow != workflow or not facts:
            continue
        if workflow == "refund" and not set(facts) >= set(FACT_QUESTIONS):
            continue  # a pack's decision endpoint already takes every question or none
        names = FACT_QUESTIONS if workflow == "refund" else sorted(facts)
        yield {"id": case.case_id, "text": case.text, **{q: facts[q] for q in names},
               "synthetic": False, "reviewer": case.reviewer}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    default_db = os.environ.get("CDM_MEMORY_DB", os.path.join(os.environ.get("CDM_DATA_DIR", "experiments"), "cognitive_memory.db"))
    parser.add_argument("--db", default=default_db)
    parser.add_argument("--tenant", default=None, help="Only this tenant")
    parser.add_argument("--workflow", default="refund", help="A pack name, or 'refund' for the built-in workflow")
    parser.add_argument("--output", default=None, help="Default: research/datasets/real_reviewed_<workflow>_facts.jsonl")
    args = parser.parse_args()
    if not os.path.isfile(args.db):
        print(f"No database at {args.db}.", file=sys.stderr)
        return 1
    output = args.output or f"research/datasets/real_reviewed_{args.workflow}_facts.jsonl"
    cases = HumanDecisionStore(args.db).trainable(args.tenant, workflow=args.workflow)
    rows = list(reviewed_rows(cases, args.workflow))
    if not rows:
        print(f"No decided {args.workflow} cases with reviewed answers that allow this use.", file=sys.stderr)
        return 1
    with open(output, "w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    print(f"Wrote {len(rows)} reviewed cases to {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
