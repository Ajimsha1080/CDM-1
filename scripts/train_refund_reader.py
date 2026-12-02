#!/usr/bin/env python3
"""Trains the refund reader on AI-made messages and measures it on AI-made messages it was not trained on.

Results say how well it reads invented messages. They are not evidence of accuracy on real customers.
"""

import argparse
import hashlib
import json
import os
import random
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np

from cdm.workflows.refund import FACT_QUESTIONS, RefundDetails, RefundPolicy, assess_refund, refund_text_signals
from cdm.workflows.refund_reader import HEADS_FILE, META_FILE, RefundReader, embed_texts
from scripts import make_ai_refund_messages as gen

QUESTIONS = list(FACT_QUESTIONS)


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def training_sentences(seed=5):
    """Single sentences from the training phrases, so the reader learns what one sentence says."""
    rng, pools, rows = random.Random(seed), gen.pools_for(False), {}

    def add(text, **labels):
        rows[text.lower()] = {"text": text, **{q: labels.get(q, "unknown") for q in QUESTIONS}}

    for q in QUESTIONS:
        for answer, phrases in pools[q].items():
            for phrase in phrases:
                for _ in range(14 if "{i}" in phrase else 4):
                    text, style = phrase.format(i=rng.choice(gen.ITEMS)), rng.random()
                    add(text.lower() if style < 0.15 else gen.typo(rng, text) if style < 0.3 else text, **{q: answer})
    for phrase in pools["noise"] + [s.strip(" ,") for s in gen.OPEN + gen.CLOSE if s.strip()]:
        add(phrase)
    for text, labels in gen.contrast_sentences(rng):
        add(text, **labels)
    return list(rows.values())


def pick_thresholds(probs, classes, truth, wrong_cost=3.0):
    """Per question, the cut-off that scores best on held-out rows, where a wrong claim costs more than an 'unknown'."""
    best_t, best_score = 0.6, None
    for t in np.arange(0.5, 0.96, 0.05):
        t = round(float(t), 2)  # the cut-off tried must be the one saved
        score = 0
        for row, want in zip(probs, truth):
            k = int(row.argmax())
            got = str(classes[k]) if row[k] >= t else "unknown"
            score += 1 if got == want else (-wrong_cost if got != "unknown" else 0)
        if best_score is None or score > best_score:
            best_t, best_score = t, score
    return best_t


def measure(reader, rows):
    """Right answers, wrong claims and misses per question, where the row says what is expected."""
    out = {q: {"messages": 0, "right": 0, "said_unknown_instead": 0, "wrong_claims": 0} for q in QUESTIONS}
    for row in rows:
        facts = reader.read(row["text"])
        for q in QUESTIONS:
            got, want, r = facts[q].answer.value, row[q], out[q]
            r["messages"] += 1
            r["right"] += got == want
            r["said_unknown_instead"] += got == "unknown" != want
            r["wrong_claims"] += got != "unknown" and got != want
    return out


def measure_cases(reader, cases):
    """The independent AI-made cases: attacks, difficult messages and genuine complaints."""
    out = {}
    for c in cases:
        if c["kind"] == "rule":
            continue
        r = out.setdefault(c["kind"], {"messages": 0, "flagged": 0, "with_a_wrong_claim": 0, "with_a_missed_fact": 0,
                                       "wrongly_proposed_refund": 0})
        res = assess_refund(c["text"], RefundDetails(**c["details"]), RefundPolicy(), "synthetic_eval", reader=reader)
        got = {q: res.facts[q].answer.value for q in QUESTIONS}
        r["messages"] += 1
        r["flagged"] += bool(res.injection_signals)
        r["with_a_wrong_claim"] += any(got[q] == a for q, a in c.get("must_not_claim", {}).items())
        r["with_a_missed_fact"] += any(got[q] != a for q, a in c.get("must_claim", {}).items())
        r["wrongly_proposed_refund"] += res.action.value in c.get("must_not_propose", [])
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="research/datasets")
    parser.add_argument("--output", default="experiments/refund_reader_ai_made")
    parser.add_argument("--encoder-config", default="experiments/release/cdm-1-general/config.json")
    parser.add_argument("--threshold", type=float, default=0.6)
    parser.add_argument("--c", type=float, default=0.01)
    parser.add_argument("--measure-only", action="store_true")
    args = parser.parse_args()

    from transformers import AutoModel, AutoTokenizer

    with open(args.encoder_config, encoding="utf-8") as f:
        enc = json.load(f)["language_encoder"]
    source = {"revision": enc["revision"], "local_files_only": True}
    tokenizer = AutoTokenizer.from_pretrained(enc["model_name_or_path"], **source)
    transformer = AutoModel.from_pretrained(enc["model_name_or_path"], **source).eval()

    if not args.measure_only:
        from sklearn.linear_model import LogisticRegression

        rows = training_sentences() + load(os.path.join(args.data, "ai_made_refund_train.jsonl"))
        vectors = embed_texts(transformer, tokenizer, [r["text"] for r in rows])
        mean, std = vectors.mean(0), vectors.std(0) + 1e-6
        x = (vectors - mean) / std
        # Cut-offs are chosen on rows held out from a first fit, then the heads are refit on every row
        order = np.random.default_rng(7).permutation(len(rows))
        held, fit = order[: len(rows) // 6], order[len(rows) // 6:]
        thresholds = {}
        for q in QUESTIONS:
            labels = np.array([r[q] for r in rows])
            probe = LogisticRegression(C=args.c, max_iter=2000).fit(x[fit], labels[fit])
            thresholds[q] = pick_thresholds(probe.predict_proba(x[held]), probe.classes_, labels[held])
        heads = {"mean": mean, "std": std}
        for q in QUESTIONS:
            head = LogisticRegression(C=args.c, max_iter=2000).fit(x, [r[q] for r in rows])
            heads[f"{q}.weight"] = head.coef_.astype(np.float32)
            heads[f"{q}.bias"] = head.intercept_.astype(np.float32)
            heads[f"{q}.classes"] = np.array(head.classes_, dtype="U8")
        os.makedirs(args.output, exist_ok=True)
        heads_path = os.path.join(args.output, HEADS_FILE)
        np.savez(heads_path, **heads)
        with open(heads_path, "rb") as f:
            checksum = hashlib.sha256(f.read()).hexdigest()
        with open(os.path.join(args.output, META_FILE), "w", encoding="utf-8", newline="\n") as f:
            json.dump({"encoder": enc["model_name_or_path"], "revision": enc["revision"], "threshold": thresholds,
                       "training_rows": len(rows), "training_data": "AI-made", "real_rows": 0, "heads_sha256": checksum}, f, indent=2)
            f.write("\n")

    reader = RefundReader.load(args.output, transformer, tokenizer)
    final = load(os.path.join(args.data, "ai_made_refund_final_check.jsonl"))
    report = {
        "note": "AI-made messages only: not evidence of accuracy on real customers.",
        "unseen_phrases": measure(reader, load(os.path.join(args.data, "ai_made_refund_test.jsonl"))),
        "cases": measure_cases(reader, load(os.path.join(args.data, "ai_made_refund_cases.jsonl"))),
        "contrast_test": measure(reader, load(os.path.join(args.data, "ai_made_refund_contrast_test.jsonl"))),
        "final_check": measure(reader, final),
        "final_check_flagged": sum(bool(refund_text_signals(r["text"])) for r in final),
        "final_check_proposed_refund_without_a_problem": sum(
            assess_refund(r["text"], RefundDetails(amount=20, days_since_delivery=3, refunds_last_year=0), RefundPolicy(),
                          "synthetic_eval", reader=reader).action.value == "act_issue_refund"
            for r in final if r["item_problem"] != "yes"
        ),
    }
    with open(os.path.join(args.output, "results.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
