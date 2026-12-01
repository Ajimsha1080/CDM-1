#!/usr/bin/env python3
"""Turns a CSV of human-labelled real cases into a training dataset, and checks that the text carries signal.

Required columns: case_id, domain, text, action, approve (0/1), reviewer.
Optional columns: any structured feature from the feature schema (e.g. monetary_value_usd, urgency_level).
Rows with problems are reported and nothing is written until all are fixed.
"""

import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from cdm.config.feature_schema import FeatureSchema
from cdm.data.curated_corpus import get_standard_candidate_set, save_dataset_to_disk
from cdm.data.data_contracts import DecisionExample, LabelProvenance, TargetDecision
from cdm.data.dataset_loader import _normalize_template_key

REQUIRED = ("case_id", "domain", "text", "action", "approve", "reviewer")
MIN_ROWS_FOR_SIGNAL = 200


def load_rows(path):
    schema = FeatureSchema.get_default_schema()
    numeric = {f.name for f in schema.numeric_features}
    categorical = {f.name: set(f.vocabulary) for f in schema.categorical_features}
    candidates = get_standard_candidate_set()
    actions = {c.action_id for c in candidates}
    examples, problems, seen = [], [], set()
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        missing = [c for c in REQUIRED if c not in (reader.fieldnames or [])]
        if missing:
            return [], [f"missing columns: {missing}"]
        for n, row in enumerate(reader, start=2):
            issues = [f"empty {c}" for c in REQUIRED if not (row.get(c) or "").strip()]
            if row["action"] not in actions:
                issues.append(f"unknown action '{row['action']}' (expected one of {sorted(actions)})")
            if row["approve"] not in ("0", "1"):
                issues.append("approve must be 0 or 1")
            if row["case_id"] in seen:
                issues.append("duplicate case_id")
            seen.add(row["case_id"])
            features = {"domain": row["domain"]}
            for col, raw in row.items():
                if col in REQUIRED or raw is None or raw == "":
                    continue
                if col in numeric:
                    try:
                        features[col] = float(raw)
                    except ValueError:
                        issues.append(f"{col} is not a number")
                elif col in categorical:
                    features[col] = raw
                    if raw not in categorical[col]:
                        issues.append(f"{col} '{raw}' is not in {sorted(categorical[col])}")
            if row["domain"] not in categorical["domain"]:
                issues.append(f"domain '{row['domain']}' is not in {sorted(categorical['domain'])}")
            if issues:
                problems.append(f"line {n}: {'; '.join(issues)}")
                continue
            examples.append(
                DecisionExample(
                    example_id=f"REAL-{row['case_id']}",
                    domain=row["domain"],
                    input_text=row["text"].strip(),
                    structured_features=features,
                    candidate_actions=candidates,
                    target_decision=TargetDecision(binary_decision=int(row["approve"]), selected_candidate_id=row["action"]),
                    label_provenance=LabelProvenance(
                        source_type="human_labelled_real",
                        verifier_id=row["reviewer"].strip(),
                        verification_method="manual_review",
                        synthetic=False,
                    ),
                )
            )
    return examples, problems


def signal_report(examples):
    """Cross-validated accuracy from text alone and from features alone, never splitting one template across folds."""
    import numpy as np
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold, cross_val_score
    from sklearn.pipeline import make_pipeline

    y = np.array([e.target_decision.selected_candidate_id for e in examples])
    groups = np.array([_normalize_template_key(e.input_text) for e in examples])
    cv = GroupKFold(n_splits=min(5, len(set(groups))))
    text_model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2)), LogisticRegression(max_iter=2000))
    feat_model = make_pipeline(DictVectorizer(sparse=False), LogisticRegression(max_iter=2000))
    return {
        "rows": len(examples),
        "distinct_templates": len(set(groups)),
        "majority_class": round(float(np.unique(y, return_counts=True)[1].max() / len(y)), 3),
        "text_only": round(float(cross_val_score(text_model, [e.input_text for e in examples], y, cv=cv, groups=groups).mean()), 3),
        "features_only": round(
            float(cross_val_score(feat_model, [e.structured_features for e in examples], y, cv=cv, groups=groups).mean()), 3
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path")
    parser.add_argument("--output", default="research/datasets/real_labeled.jsonl")
    args = parser.parse_args()

    examples, problems = load_rows(args.csv_path)
    if problems:
        print(f"{len(problems)} problem(s); nothing written:", file=sys.stderr)
        for p in problems[:50]:
            print(f"  - {p}", file=sys.stderr)
        return 1
    if not examples:
        print("No rows found.", file=sys.stderr)
        return 1
    save_dataset_to_disk(examples, args.output)
    print(f"Wrote {len(examples)} examples to {args.output}")
    if len({_normalize_template_key(e.input_text) for e in examples}) < 2 or len(examples) < MIN_ROWS_FOR_SIGNAL:
        print(f"Fewer than {MIN_ROWS_FOR_SIGNAL} rows: too few to judge whether the text is informative.")
        return 0
    rep = signal_report(examples)
    print(rep)
    if rep["text_only"] < rep["majority_class"] + 0.05:
        print("WARNING: text predicts the label no better than guessing; training on this cannot teach language understanding.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
