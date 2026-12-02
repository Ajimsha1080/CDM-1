#!/usr/bin/env python3
"""Exports the reviewers' answers on real refund cases as a test set for the refund reader.

Only decided cases whose tenant allowed it, with no attack signal and with all three answers reviewed. Keep this
file for measuring only: once the reader is trained on it, it no longer shows accuracy on unseen customers.
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from cdm.learning.human_decisions import HumanDecisionStore
from cdm.workflows.refund import FACT_QUESTIONS


def reviewed_rows(cases):
    for case in cases:
        facts = case.reviewed_facts or {}
        if case.workflow == "refund" and set(facts) >= set(FACT_QUESTIONS):
            yield {"id": case.case_id, "text": case.text, **{q: facts[q] for q in FACT_QUESTIONS},
                   "synthetic": False, "reviewer": case.reviewer}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    default_db = os.environ.get("CDM_MEMORY_DB", os.path.join(os.environ.get("CDM_DATA_DIR", "experiments"), "cognitive_memory.db"))
    parser.add_argument("--db", default=default_db)
    parser.add_argument("--tenant", default=None, help="Only this tenant")
    parser.add_argument("--output", default="research/datasets/real_reviewed_refund_facts.jsonl")
    args = parser.parse_args()
    if not os.path.isfile(args.db):
        print(f"No database at {args.db}.", file=sys.stderr)
        return 1
    rows = list(reviewed_rows(HumanDecisionStore(args.db).trainable(args.tenant)))
    if not rows:
        print("No decided refund cases with reviewed answers that allow this use.", file=sys.stderr)
        return 1
    with open(args.output, "w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    print(f"Wrote {len(rows)} reviewed cases to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
