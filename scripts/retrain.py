#!/usr/bin/env python3
"""Controlled CDM-1 learning loop: stage feedback -> retrain -> regression gate -> promote."""

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from cdm.data.curated_corpus import load_dataset_from_disk
from cdm.learning.feedback import FeedbackCollector
from research.training.train_decision import (
    evaluate_regression_gate,
    promote_model_if_better,
    train_decision_heads,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Retrain CDM-1 decision heads from verified feedback with regression gate.")
    parser.add_argument("--feedback-db", default=os.environ.get("CDM_MEMORY_DB", "experiments/cognitive_memory.db"))
    parser.add_argument("--staged-out", default="experiments/staged_feedback.jsonl")
    parser.add_argument("--val-data", default="research/datasets/val.jsonl")
    parser.add_argument("--current-model", default="experiments/release/cdm-1-general")
    parser.add_argument("--candidate-out", default="experiments/candidate_model")
    parser.add_argument("--min-events", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=2)
    args = parser.parse_args()

    collector = FeedbackCollector(db_path=args.feedback_db)
    staged = collector.stage_feedback_dataset(output_path=args.staged_out, min_events=args.min_events)
    if not staged["staged"]:
        print(f"Skipping retrain: {staged['reason']}")
        return

    print(f"Staged {staged['count']} verified feedback records to {staged['output_path']}.")
    candidate_model = train_decision_heads(epochs=args.epochs)
    val_examples = load_dataset_from_disk(args.val_data)

    from cdm.models.cdm_model import CDMModel

    baseline_model = CDMModel.from_pretrained(args.current_model)
    promoted, details = promote_model_if_better(
        candidate_model=candidate_model,
        baseline_model=baseline_model,
        eval_examples=val_examples,
        target_dir=args.candidate_out,
    )
    print(json.dumps({"promoted": promoted, **details}, indent=2))
    if not promoted:
        sys.exit(0)


if __name__ == "__main__":
    main()
