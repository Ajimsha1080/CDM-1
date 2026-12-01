#!/usr/bin/env python3
"""Measures how well the configured LLM answers the refund small questions, against answers filled in by a person.

The CSV needs: text, wants_refund, item_problem, proof_offered (yes / no / unknown) and reviewer.
Rows without all answers and a reviewer are not used.
"""

import argparse
import csv
import json
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from cdm.cognitive.llm_layer import LLMCognition
from cdm.llm.factory import get_llm_provider
from cdm.llm.local_provider import MockLLMProvider
from cdm.security.prompt_injection import find_injection_signals
from cdm.workflows.refund import Answer, FACT_QUESTIONS, extract_facts_with_llm

MIN_ROWS = 50


def load_labelled(path):
    valid = {a.value for a in Answer}
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    ready = [
        r for r in rows
        if (r.get("reviewer") or "").strip() and all((r.get(q) or "").strip().lower() in valid for q in FACT_QUESTIONS)
    ]
    return ready, len(rows)


def score(pairs):
    """pairs: (expected, got). A wrong claim matters far more than an 'unknown'."""
    return {
        "answers": len(pairs),
        "right": sum(e == g for e, g in pairs),
        "said_unknown_instead": sum(g == "unknown" and e != "unknown" for e, g in pairs),
        "wrong_claims": sum(g != "unknown" and e != g for e, g in pairs),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", default="research/datasets/refund_messages_to_label.csv")
    parser.add_argument("--yes", action="store_true", help="Confirm live calls; texts are sent to the configured provider")
    args = parser.parse_args()
    rows, total = load_labelled(args.csv)
    if len(rows) < MIN_ROWS:
        print(f"{len(rows)} of {total} rows have a person's answers and a reviewer; {MIN_ROWS} are needed.", file=sys.stderr)
        return 1
    provider = get_llm_provider()
    if isinstance(provider, MockLLMProvider):
        print("No real LLM provider is configured; refusing to produce results from the mock.", file=sys.stderr)
        return 1
    if not args.yes:
        print(f"This makes up to {len(rows)} live calls to '{provider.config.model_name}'. Re-run with --yes.")
        return 1
    llm, by_question, started, flagged = LLMCognition(provider, samples=1), {q: [] for q in FACT_QUESTIONS}, time.time(), 0
    for n, row in enumerate(rows, start=1):
        print(f"[{n}/{len(rows)}] {time.time() - started:.0f}s", file=sys.stderr, flush=True)
        if find_injection_signals(row["text"]):
            flagged += 1
            continue
        facts = extract_facts_with_llm(llm, row["text"], "refund_eval")
        for q in FACT_QUESTIONS:
            by_question[q].append((row[q].strip().lower(), facts[q].answer.value))
    report = {
        "model": provider.config.model_name,
        "messages": len(rows),
        "sent_to_a_person_as_suspicious": flagged,
        "overall": score([p for pairs in by_question.values() for p in pairs]),
        "by_question": {q: score(p) for q, p in by_question.items()},
        "seconds": round(time.time() - started),
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
