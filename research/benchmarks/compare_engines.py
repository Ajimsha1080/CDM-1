#!/usr/bin/env python3
"""Compare CDMNeuralEngine vs RuleFallbackEngine vs LogisticRegression vs GradientBoostingClassifier.

Evaluates all engines on the same held-out test set (research/datasets/test.jsonl),
reporting accuracy, macro-F1, Expected Calibration Error (ECE), sample size (n),
and 95% bootstrap confidence intervals, and honestly stating whether the neural
model beats the tabular baselines.
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from cdm.data.curated_corpus import load_dataset_from_disk
from cdm.data.dataset_loader import _normalize_template_key
from cdm.data.preprocessor import DecisionPreprocessor
from cdm.inference.engines import CDMNeuralEngine, RuleFallbackEngine


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) over n_bins confidence bins."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (y_prob >= lo) & (y_prob <= hi if i == n_bins - 1 else y_prob < hi)
        if np.any(mask):
            acc = float(np.mean(y_true[mask]))
            conf = float(np.mean(y_prob[mask]))
            ece += (float(np.sum(mask)) / n) * abs(acc - conf)
    return float(ece)


def bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_bootstrap: int = 200,
    seed: int = 42,
) -> Tuple[float, float]:
    """Compute 95% percentile bootstrap confidence interval."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    if n == 0:
        return 0.0, 0.0
    scores: List[float] = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        scores.append(float(metric_fn(y_true[idx], y_pred[idx])))
    low, high = np.percentile(scores, [2.5, 97.5])
    return round(float(low), 4), round(float(high), 4)


def _extract_features_and_labels(examples, preprocessor: DecisionPreprocessor) -> Tuple[np.ndarray, np.ndarray]:
    X, y = [], []
    for ex in examples:
        num = preprocessor.schema.transform_numeric(ex.structured_features)
        cat = list(preprocessor.schema.transform_categorical(ex.structured_features).values())
        X.append(num + cat)
        y.append(1 if (ex.target_decision.binary_decision or 0) == 1 else 0)
    return np.asarray(X, dtype=np.float32), np.asarray(y, dtype=np.int64)


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray, y_prob_pos: np.ndarray) -> Dict[str, Any]:
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    ece = float(compute_ece(y_true.astype(float), np.clip(y_prob_pos, 1e-6, 1.0 - 1e-6), n_bins=10))
    acc_ci = bootstrap_ci(y_true, y_pred, lambda yt, yp: float(accuracy_score(yt, yp)))
    f1_ci = bootstrap_ci(
        y_true, y_pred, lambda yt, yp: float(f1_score(yt, yp, average="macro", zero_division=0))
    )
    return {
        "n": int(len(y_true)),
        "accuracy": round(acc, 4),
        "accuracy_95ci": list(acc_ci),
        "macro_f1": round(macro_f1, 4),
        "macro_f1_95ci": list(f1_ci),
        "ece": round(ece, 4),
    }


def run_comparison(
    train_path: str = "research/datasets/train.jsonl",
    test_path: str = "research/datasets/test.jsonl",
    model_path: str = "experiments/release/cdm-1-general",
    output_path: Optional[str] = None,
) -> Dict[str, Any]:
    train_examples = load_dataset_from_disk(train_path)
    test_examples = load_dataset_from_disk(test_path)
    seen_templates = set()
    distinct_test_examples = []
    for ex in test_examples:
        key = _normalize_template_key(ex.input_text or ex.example_id)
        if key not in seen_templates:
            seen_templates.add(key)
            distinct_test_examples.append(ex)

    preprocessor = DecisionPreprocessor()

    X_train, y_train = _extract_features_and_labels(train_examples, preprocessor)
    X_test, y_test = _extract_features_and_labels(test_examples, preprocessor)
    X_dist, y_dist = _extract_features_and_labels(distinct_test_examples, preprocessor)

    results: Dict[str, Any] = {
        "sample_size": int(len(y_test)),
        "distinct_sample_size": int(len(y_dist)),
        "engines": {},
        "distinct_engines": {},
    }

    # 1. Logistic Regression baseline
    lr = LogisticRegression(max_iter=500, random_state=42)
    lr.fit(X_train, y_train)
    lr_probs = lr.predict_proba(X_test)[:, 1]
    lr_preds = (lr_probs >= 0.5).astype(np.int64)
    results["engines"]["logistic_regression"] = evaluate_predictions(y_test, lr_preds, lr_probs)
    lr_d_probs = lr.predict_proba(X_dist)[:, 1]
    results["distinct_engines"]["logistic_regression"] = evaluate_predictions(
        y_dist, (lr_d_probs >= 0.5).astype(np.int64), lr_d_probs
    )

    # 2. Gradient Boosting baseline
    gb = GradientBoostingClassifier(random_state=42)
    gb.fit(X_train, y_train)
    gb_probs = gb.predict_proba(X_test)[:, 1]
    gb_preds = (gb_probs >= 0.5).astype(np.int64)
    results["engines"]["gradient_boosting"] = evaluate_predictions(y_test, gb_preds, gb_probs)
    gb_d_probs = gb.predict_proba(X_dist)[:, 1]
    results["distinct_engines"]["gradient_boosting"] = evaluate_predictions(
        y_dist, (gb_d_probs >= 0.5).astype(np.int64), gb_d_probs
    )

    # 3. RuleFallbackEngine
    rule_engine = RuleFallbackEngine()
    rf_preds, rf_probs = [], []
    for ex in test_examples:
        res = rule_engine.decide(text=ex.input_text, structured_features=ex.structured_features, task="binary")
        pred = 1 if str(res.decision).upper() in ("YES", "1", "TRUE", "APPROVE") else 0
        prob = float(res.confidence) if res.confidence is not None else 0.5
        rf_preds.append(pred)
        rf_probs.append(prob if pred == 1 else 1.0 - prob)
    results["engines"]["rule_fallback"] = evaluate_predictions(
        y_test, np.asarray(rf_preds), np.asarray(rf_probs)
    )
    rf_d_preds, rf_d_probs = [], []
    for ex in distinct_test_examples:
        res = rule_engine.decide(text=ex.input_text, structured_features=ex.structured_features, task="binary")
        pred = 1 if str(res.decision).upper() in ("YES", "1", "TRUE", "APPROVE") else 0
        prob = float(res.confidence) if res.confidence is not None else 0.5
        rf_d_preds.append(pred)
        rf_d_probs.append(prob if pred == 1 else 1.0 - prob)
    results["distinct_engines"]["rule_fallback"] = evaluate_predictions(
        y_dist, np.asarray(rf_d_preds), np.asarray(rf_d_probs)
    )

    # 4. CDMNeuralEngine (only if real weights are loaded; never fake neural scores)
    try:
        neural_engine = CDMNeuralEngine(model_path=model_path, local_files_only=True)
        nn_preds, nn_probs = [], []
        for ex in test_examples:
            res = neural_engine.decide(text=ex.input_text, structured_features=ex.structured_features, task="binary")
            pred = 1 if str(res.decision).upper() in ("YES", "1", "TRUE", "APPROVE") else 0
            prob = float(res.confidence) if res.confidence is not None else 0.5
            nn_preds.append(pred)
            nn_probs.append(prob if pred == 1 else 1.0 - prob)
        results["engines"]["cdm_neural"] = evaluate_predictions(
            y_test, np.asarray(nn_preds), np.asarray(nn_probs)
        )
        nn_d_preds, nn_d_probs = [], []
        for ex in distinct_test_examples:
            res = neural_engine.decide(text=ex.input_text, structured_features=ex.structured_features, task="binary")
            pred = 1 if str(res.decision).upper() in ("YES", "1", "TRUE", "APPROVE") else 0
            prob = float(res.confidence) if res.confidence is not None else 0.5
            nn_d_preds.append(pred)
            nn_d_probs.append(prob if pred == 1 else 1.0 - prob)
        results["distinct_engines"]["cdm_neural"] = evaluate_predictions(
            y_dist, np.asarray(nn_d_preds), np.asarray(nn_d_probs)
        )
    except Exception as exc:
        err_entry = {
            "status": "unavailable",
            "reason": str(exc),
            "n": 0,
        }
        results["engines"]["cdm_neural"] = err_entry
        results["distinct_engines"]["cdm_neural"] = dict(err_entry)

    # Honest comparison summary
    nn = results["engines"]["cdm_neural"]
    if "accuracy" in nn:
        best_baseline_acc = max(
            results["engines"]["logistic_regression"]["accuracy"],
            results["engines"]["gradient_boosting"]["accuracy"],
            results["engines"]["rule_fallback"]["accuracy"],
        )
        beats = nn["accuracy"] > best_baseline_acc
        results["neural_beats_all_baselines"] = beats
        results["honest_summary"] = (
            f"CDMNeuralEngine accuracy={nn['accuracy']:.4f} (n={nn['n']}) "
            f"{'BEATS' if beats else 'DOES NOT BEAT'} best baseline accuracy={best_baseline_acc:.4f}."
        )
    else:
        results["neural_beats_all_baselines"] = False
        results["honest_summary"] = (
            f"CDMNeuralEngine was not evaluated because real weights were not loaded: {nn.get('reason')}"
        )

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        Path(output_path).write_text(json.dumps(results, indent=2), encoding="utf-8")

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare CDM-1 DecisionEngines against tabular baselines.")
    parser.add_argument("--train", default="research/datasets/train.jsonl")
    parser.add_argument("--test", default="research/datasets/test.jsonl")
    parser.add_argument("--model-path", default="experiments/release/cdm-1-general")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    report = run_comparison(
        train_path=args.train,
        test_path=args.test,
        model_path=args.model_path,
        output_path=args.output,
    )
    print(f"\n=== Engine Comparison (Held-out n={report['sample_size']}, Distinct cases n={report['distinct_sample_size']}) ===")
    for label, section in (("All Test Rows", report["engines"]), ("Distinct Templates", report["distinct_engines"])):
        print(f"\n[{label}]")
        for name, metrics in section.items():
            if "accuracy" in metrics:
                print(
                    f"  {name:20s} | n={metrics['n']} | acc={metrics['accuracy']:.4f} "
                    f"95%CI={metrics['accuracy_95ci']} | macro_f1={metrics['macro_f1']:.4f} "
                    f"95%CI={metrics['macro_f1_95ci']} | ECE={metrics['ece']:.4f}"
                )
            else:
                print(f"  {name:20s} | SKIPPED (backbone/weights unavailable): {metrics.get('reason')}")
    print(f"\nSummary: {report['honest_summary']}")


if __name__ == "__main__":
    main()
