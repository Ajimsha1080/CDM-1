"""STAGES 4 & 5: Multi-Head Decision Network & Candidate Ranking Training.
Trains binary, continuous score, priority, risk, and candidate ranking heads.
"""

import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import torch
from torch.utils.data import DataLoader
from cdm.models.cdm_model import CDMModel
from cdm.data.dataset_loader import DecisionDataset, collate_decision_batch
from cdm.data.curated_corpus import load_dataset_from_disk
from cdm.data.preprocessor import DecisionPreprocessor
from cdm.utils.training_utils import set_seed


from typing import List, Optional
import json
from cdm.data.data_contracts import DecisionExample, TargetDecision


def load_and_merge_training_data(
    train_path: str = "research/datasets/train.jsonl",
    staged_feedback_path: Optional[str] = None,
) -> List[DecisionExample]:
    """Load base training dataset and merge any staged human-verified feedback records."""
    train_data = load_dataset_from_disk(train_path)
    if staged_feedback_path and os.path.isfile(staged_feedback_path):
        with open(staged_feedback_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                raw = json.loads(line)
                try:
                    ex = DecisionExample.model_validate(raw)
                except Exception:
                    td = raw.get("target_decision") or {}
                    ex = DecisionExample(
                        example_id=str(raw.get("example_id", "FB-0")),
                        domain=str(raw.get("domain", "customer_support")),
                        input_text=str(raw.get("input_text", "")),
                        structured_features=raw.get("structured_features") or {},
                        target_decision=TargetDecision(
                            binary_decision=td.get("binary_decision"),
                            selected_candidate_id=td.get("selected_candidate_id"),
                        ),
                    )
                train_data.append(ex)
    return train_data


def train_decision_heads(
    epochs: int = 10,
    lr: float = 1e-3,
    batch_size: int = 16,
    train_path: str = "research/datasets/train.jsonl",
    val_path: str = "research/datasets/val.jsonl",
    staged_feedback_path: Optional[str] = None,
    base_model_path: Optional[str] = None,
):
    """Trains decision heads, fine-tuning from base_model_path when given (otherwise from fresh heads)."""
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== STAGES 4 & 5: Training Decision Heads & Candidate Selection on {device} ===")

    train_data = load_and_merge_training_data(
        train_path=train_path,
        staged_feedback_path=staged_feedback_path,
    )
    val_data = load_dataset_from_disk(val_path)

    preprocessor = DecisionPreprocessor()
    train_ds = DecisionDataset(train_data, preprocessor)
    val_ds = DecisionDataset(val_data, preprocessor)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_decision_batch)

    model = (CDMModel.from_pretrained(base_model_path) if base_model_path else CDMModel()).to(device)
    model.language_encoder.freeze_backbone()

    # Optimize decision network and candidate scorer
    optimizer = torch.optim.AdamW(
        list(model.structured_encoder.parameters())
        + list(model.fusion.parameters())
        + list(model.decision_network.parameters())
        + list(model.candidate_scorer.parameters()),
        lr=lr,
    )

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0

        for batch in train_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            num_vals = batch["numeric_values"].to(device)
            missing = batch["missing_indicators"].to(device)
            cat_idx = {k: v.to(device) for k, v in batch["categorical_indices"].items()}
            targets = {k: v.to(device) for k, v in batch["targets"].items()}

            cand_ids = batch.get("candidate_input_ids")
            cand_att = batch.get("candidate_attention_mask")
            constraint_mask = batch.get("constraint_mask")
            existence_mask = batch.get("existence_mask")
            if cand_ids is not None:
                cand_ids = cand_ids.to(device)
            if cand_att is not None:
                cand_att = cand_att.to(device)
            if constraint_mask is not None:
                constraint_mask = constraint_mask.to(device)
            if existence_mask is not None:
                existence_mask = existence_mask.to(device)

            optimizer.zero_grad()
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                numeric_values=num_vals,
                missing_indicators=missing,
                categorical_indices=cat_idx,
                candidate_input_ids=cand_ids,
                candidate_attention_mask=cand_att,
                constraint_mask=constraint_mask,
                existence_mask=existence_mask,
            )
            loss, _ = model.compute_multitask_loss(outputs, targets)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        print(f"Epoch {epoch+1}/{epochs} | Decision Heads Loss: {avg_loss:.4f}")

    print("Stages 4 & 5 decision heads trained successfully.")
    return model


def _evaluate_model_accuracy(model: CDMModel, eval_examples, preprocessor: DecisionPreprocessor) -> float:
    """Compute held-out binary accuracy for regression gating."""
    if not eval_examples:
        return 0.0
    device = next(model.parameters()).device
    ds = DecisionDataset(eval_examples, preprocessor)
    loader = DataLoader(ds, batch_size=16, shuffle=False, collate_fn=collate_decision_batch)
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for batch in loader:
            outputs = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                numeric_values=batch["numeric_values"].to(device),
                missing_indicators=batch["missing_indicators"].to(device),
                categorical_indices={k: v.to(device) for k, v in batch["categorical_indices"].items()},
            )
            preds = outputs["decision"]["binary_logits"].argmax(dim=-1).cpu()
            targets = batch["targets"]["binary_target"].cpu()
            correct += int((preds == targets).sum().item())
            total += int(targets.numel())
    return correct / max(total, 1)


def evaluate_regression_gate(
    candidate_model: CDMModel,
    baseline_model: CDMModel,
    eval_examples,
    preprocessor: DecisionPreprocessor = None,
):
    """Promote candidate_model only if it beats baseline_model on held-out eval_examples."""
    prep = preprocessor or DecisionPreprocessor()
    cand_acc = _evaluate_model_accuracy(candidate_model, eval_examples, prep)
    base_acc = _evaluate_model_accuracy(baseline_model, eval_examples, prep)
    beats = cand_acc > base_acc
    reason = (
        f"Candidate accuracy {cand_acc:.4f} beats baseline {base_acc:.4f} (n={len(eval_examples)})."
        if beats
        else f"Candidate accuracy {cand_acc:.4f} did not beat baseline {base_acc:.4f} (n={len(eval_examples)}); keeping existing model."
    )
    return beats, {
        "candidate_accuracy": round(cand_acc, 4),
        "baseline_accuracy": round(base_acc, 4),
        "n": len(eval_examples),
        "reason": reason,
    }


def promote_model_if_better(
    candidate_model: CDMModel,
    baseline_model: CDMModel,
    eval_examples,
    target_dir: str,
    preprocessor: DecisionPreprocessor = None,
):
    """Run regression gate and save candidate_model only if it beats baseline_model."""
    import logging

    logger = logging.getLogger("cdm.training.retrain")
    passed, details = evaluate_regression_gate(
        candidate_model=candidate_model,
        baseline_model=baseline_model,
        eval_examples=eval_examples,
        preprocessor=preprocessor,
    )
    if passed:
        os.makedirs(target_dir, exist_ok=True)
        candidate_model.save_pretrained(target_dir)
        logger.info("Promoted new model to %s: %s", target_dir, details["reason"])
    else:
        logger.warning("Regression gate rejected promotion: %s", details["reason"])
    return passed, details


if __name__ == "__main__":
    train_decision_heads()
