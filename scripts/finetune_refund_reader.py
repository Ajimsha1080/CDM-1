#!/usr/bin/env python3
"""Fine-tunes the encoder together with the refund reader's heads, on the same AI-made rows as the frozen reader.

The frozen encoder plus linear heads cannot learn that 'not' flips an answer; training the encoder can. Cut-offs are
chosen on rows the model was not trained on. Results describe AI-made messages, not real customers.
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np

from cdm.workflows.refund_reader import HEADS_FILE, META_FILE, RefundReader, embed_texts, file_sha256, sentence_features
from scripts.train_refund_reader import QUESTIONS, load, measure, measure_cases, pick_thresholds, training_sentences

CLASSES = ("no", "unknown", "yes")  # the order sklearn gives the frozen reader, so both load the same way
ENCODER_DIR = "encoder"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="research/datasets")
    parser.add_argument("--output", default="experiments/refund_reader_finetuned")
    parser.add_argument("--encoder-config", default="experiments/release/cdm-1-general/config.json")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--train-layers", type=int, default=8, help="Train only the top N encoder layers (CPU budget)")
    args = parser.parse_args()

    import torch
    from transformers import AutoModel, AutoTokenizer

    torch.manual_seed(args.seed)
    with open(args.encoder_config, encoding="utf-8") as f:
        enc = json.load(f)["language_encoder"]
    source = {"revision": enc["revision"], "local_files_only": True}
    tokenizer = AutoTokenizer.from_pretrained(enc["model_name_or_path"], **source)
    encoder = AutoModel.from_pretrained(enc["model_name_or_path"], **source)
    width = 3 * encoder.config.hidden_size
    heads = torch.nn.ModuleDict({q: torch.nn.Linear(width, len(CLASSES)) for q in QUESTIONS})

    rows = training_sentences() + load(os.path.join(args.data, "ai_made_refund_train.jsonl"))
    order = np.random.default_rng(args.seed).permutation(len(rows))
    held, fit = [rows[i] for i in order[: len(rows) // 6]], [rows[i] for i in order[len(rows) // 6:]]
    targets = {q: torch.tensor([CLASSES.index(r[q]) for r in fit]) for q in QUESTIONS}

    # Lower layers stay as pre-trained: cheaper on a CPU, and they mostly carry word meaning, not this task
    frozen = len(encoder.layers) - args.train_layers
    for module in [encoder.embeddings, *encoder.layers[:frozen]]:
        module.requires_grad_(False)
    params = [p for p in encoder.parameters() if p.requires_grad] + list(heads.parameters())
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    steps = args.epochs * -(-len(fit) // args.batch_size)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(1.0, (s + 1) / (0.1 * steps)) * max(0.0, 1 - s / steps))
    loss_fn = torch.nn.CrossEntropyLoss()

    def batch_of(texts):
        b = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=128)
        return {k: b[k] for k in ("input_ids", "attention_mask")}

    # Fixed standardisation from the pre-trained encoder, as in the frozen reader: raw max-pooled features are large
    # enough to make the heads' first outputs extreme and the training unstable
    initial = embed_texts(encoder.eval(), tokenizer, [r["text"] for r in fit])
    mean = torch.tensor(initial.mean(0), dtype=torch.float32)
    std = torch.tensor(initial.std(0) + 1e-6, dtype=torch.float32)

    def features(texts):
        return (sentence_features(encoder, batch_of(texts)) - mean) / std

    encoder.train()
    step = 0
    lengths = [len(tokenizer(r["text"])["input_ids"]) for r in fit]
    for epoch in range(args.epochs):
        # Batches of similar length waste less time on padding; their order is still shuffled
        rng = np.random.default_rng(args.seed + epoch)
        perm, batches = rng.permutation(len(fit)).tolist(), []
        for chunk_start in range(0, len(perm), args.batch_size * 50):
            chunk = sorted(perm[chunk_start:chunk_start + args.batch_size * 50], key=lengths.__getitem__)
            batches += [chunk[i:i + args.batch_size] for i in range(0, len(chunk), args.batch_size)]
        for b in rng.permutation(len(batches)).tolist():
            idx = batches[b]
            x = features([fit[i]["text"] for i in idx])
            loss = sum(loss_fn(heads[q](x), targets[q][idx]) for q in QUESTIONS)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            schedule.step()
            optimizer.zero_grad()
            step += 1
            if step % 20 == 0:
                print(f"epoch {epoch + 1} step {step}/{steps} loss {loss.item():.4f}", file=sys.stderr, flush=True)

    encoder.eval()
    probs = {q: [] for q in QUESTIONS}
    with torch.inference_mode():
        for start in range(0, len(held), 64):
            x = features([r["text"] for r in held[start:start + 64]])
            for q in QUESTIONS:
                probs[q].append(torch.softmax(heads[q](x), 1).numpy())
    thresholds = {q: pick_thresholds(np.concatenate(probs[q]), CLASSES, [r[q] for r in held]) for q in QUESTIONS}

    os.makedirs(args.output, exist_ok=True)
    encoder_dir = os.path.join(args.output, ENCODER_DIR)
    encoder.save_pretrained(encoder_dir, safe_serialization=True)
    tokenizer.save_pretrained(encoder_dir)
    saved = {"mean": mean.numpy(), "std": std.numpy()}
    for q in QUESTIONS:
        saved[f"{q}.weight"] = heads[q].weight.detach().numpy().astype(np.float32)
        saved[f"{q}.bias"] = heads[q].bias.detach().numpy().astype(np.float32)
        saved[f"{q}.classes"] = np.array(CLASSES, dtype="U8")
    heads_path = os.path.join(args.output, HEADS_FILE)
    np.savez(heads_path, **saved)
    with open(os.path.join(args.output, META_FILE), "w", encoding="utf-8", newline="\n") as f:
        json.dump({
            "encoder": enc["model_name_or_path"], "revision": enc["revision"], "fine_tuned": True,
            "encoder_dir": ENCODER_DIR, "encoder_sha256": file_sha256(os.path.join(encoder_dir, "model.safetensors")),
            "threshold": thresholds, "epochs": args.epochs, "lr": args.lr, "seed": args.seed,
            "trained_layers": args.train_layers,
            "training_rows": len(fit), "threshold_rows": len(held), "training_data": "AI-made", "real_rows": 0,
            "heads_sha256": file_sha256(heads_path),
        }, f, indent=2)
        f.write("\n")

    reader = RefundReader.load(args.output, None, None)
    report = {
        "note": "AI-made messages only: not evidence of accuracy on real customers.",
        "unseen_phrases": measure(reader, load(os.path.join(args.data, "ai_made_refund_test.jsonl"))),
        "cases": measure_cases(reader, load(os.path.join(args.data, "ai_made_refund_cases.jsonl"))),
        "contrast_test": measure(reader, load(os.path.join(args.data, "ai_made_refund_contrast_test.jsonl"))),
        "final_check": measure(reader, load(os.path.join(args.data, "ai_made_refund_final_check.jsonl"))),
    }
    with open(os.path.join(args.output, "results.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
