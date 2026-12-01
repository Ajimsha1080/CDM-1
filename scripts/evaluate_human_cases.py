#!/usr/bin/env python3
"""Tests memory, calibration and learning on real decided cases, always judging later cases from earlier ones.

Refuses to report on too few cases, because small samples would look like evidence without being it.
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from cdm.learning.human_decisions import HumanDecisionStore

MIN_CASES = 200


def expected_calibration_error(confidences, correct, bins=10):
    import numpy as np

    confidences, correct = np.asarray(confidences), np.asarray(correct, dtype=float)
    edges, ece = np.linspace(0, 1, bins + 1), 0.0
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        mask = (confidences >= lo) & ((confidences <= hi) if i == bins - 1 else (confidences < hi))
        if mask.any():
            ece += mask.mean() * abs(correct[mask].mean() - confidences[mask].mean())
    return float(ece)


def train_text_model(cases):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline

    model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=1), LogisticRegression(max_iter=2000))
    return model.fit([c.text for c in cases], [c.human_action for c in cases])


def accuracy(model, cases):
    return sum(p == c.human_action for p, c in zip(model.predict([c.text for c in cases]), cases)) / len(cases)


def evaluate(cases, min_cases=MIN_CASES):
    cases = sorted(cases, key=lambda c: c.decided_at)
    if len(cases) < min_cases:
        return {"status": "not_enough_cases", "cases": len(cases), "needed": min_cases}
    cut = int(len(cases) * 0.7)
    earlier, later = cases[:cut], cases[cut:]
    if len({c.human_action for c in earlier[: cut // 4]}) < 2:
        return {"status": "not_enough_variety", "cases": len(cases)}

    judged = [c for c in later if c.proposed_action != "act_human_review"]
    escalated_by_memory = [c for c in later if any("similar cases" in r for r in c.assessment.get("reasons", []))]
    full = train_text_model(earlier)
    probs = full.predict_proba([c.text for c in later])
    picks = full.classes_[probs.argmax(axis=1)]
    common = max({c.human_action for c in earlier}, key=[c.human_action for c in earlier].count)
    return {
        "status": "evaluated",
        "earlier_cases": len(earlier),
        "later_cases": len(later),
        "always_most_common": round(sum(c.human_action == common for c in later) / len(later), 4),
        "system_proposals_judged": len(judged),
        "system_agreement": round(sum(c.proposed_action == c.human_action for c in judged) / len(judged), 4) if judged else None,
        "memory_escalations": len(escalated_by_memory),
        "learning": {
            "accuracy_after_25_percent_of_history": round(accuracy(train_text_model(earlier[: cut // 4]), later), 4),
            "accuracy_after_all_history": round(accuracy(full, later), 4),
        },
        "calibration_error": round(
            expected_calibration_error(probs.max(axis=1), [p == c.human_action for p, c in zip(picks, later)]), 4
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    default_db = os.environ.get("CDM_MEMORY_DB", os.path.join(os.environ.get("CDM_DATA_DIR", "experiments"), "cognitive_memory.db"))
    parser.add_argument("--db", default=default_db)
    parser.add_argument("--tenant", required=True)
    args = parser.parse_args()
    if not os.path.isfile(args.db):
        print(f"No database at {args.db}.", file=sys.stderr)
        return 1
    report = evaluate(HumanDecisionStore(args.db).trainable(args.tenant))
    print(json.dumps(report, indent=2))
    return 0 if report["status"] == "evaluated" else 1


if __name__ == "__main__":
    sys.exit(main())
