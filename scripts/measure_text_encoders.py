"""Measures how much meaning each text encoder carries, on labelled messages from any workflow.

By default it runs on the AI-made messages of three domains (refund_request, loan_hardship, access_request). A team
can run it on its own reviewed cases instead (scripts/export_reviewed_facts.py --workflow NAME):
    python scripts/measure_text_encoders.py --train mine_train.jsonl --test mine_test.jsonl

Each line is {"text": ..., "<fact>": "yes" | "no" | "unknown", ...}; every field whose values are all yes / no / unknown
is measured as a fact. For each encoder and each fact:
- probe: a logistic regression trained on the encoder's vectors of the training messages, scored on held-out sets;
- nearest: the answer of the most similar training message (cosine), as meaning-based precedent matching would see it.
The hashed-words encoder (what CDM uses without a text encoder) and the majority answer are the baselines.

The default messages are AI-made (synthetic). Results are written from this run only:
    python scripts/measure_text_encoders.py --out docs/TEXT_ENCODERS.md
"""

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime
from typing import Callable, Dict, List

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from sklearn.linear_model import LogisticRegression  # noqa: E402

from cdm.learning.general_scorer import hashed_words  # noqa: E402

DATA = "research/datasets/ai_made_{}_{}.jsonl"
# domain -> (file prefix, held-out sets)
DOMAINS = {
    "refund_request": ("refund", ("test", "contrast_test", "final_check")),
    "loan_hardship": ("loan_hardship", ("test",)),
    "access_request": ("access_request", ("test",)),
}
ANSWERS = {"yes", "no", "unknown"}


def load_file(path: str) -> List[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def facts_of(rows: List[dict]) -> List[str]:
    """Fields whose values are all yes / no / unknown (rows missing one count as unknown)."""
    names = {k for r in rows for k, v in r.items() if isinstance(v, str) and v in ANSWERS}
    return sorted(n for n in names if all(r.get(n, "unknown") in ANSWERS for r in rows))


def transformer_encoder(model: str) -> Callable[[List[str]], np.ndarray]:
    """Mean-pooled, L2-normalised vectors, as cdm/memory/embedder.py computes them (max 256 tokens)."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model, local_files_only=True)
    enc = AutoModel.from_pretrained(model, local_files_only=True).eval()

    def encode(texts: List[str]) -> np.ndarray:
        out = []
        with torch.no_grad():
            for i in range(0, len(texts), 32):
                t = tok(texts[i:i + 32], max_length=256, truncation=True, padding=True, return_tensors="pt")
                seq = enc(t["input_ids"], t["attention_mask"]).last_hidden_state
                mask = t["attention_mask"].unsqueeze(-1).float()
                pooled = (seq * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
                out.append(torch.nn.functional.normalize(pooled, dim=1).numpy())
        return np.concatenate(out)

    encode.parameters = sum(p.numel() for p in enc.parameters())  # type: ignore[attr-defined]
    return encode


def hashed_encoder(texts: List[str]) -> np.ndarray:
    return np.array([hashed_words(t) for t in texts])


hashed_encoder.parameters = 0  # type: ignore[attr-defined]


def measure(name: str, encode: Callable[[List[str]], np.ndarray], train: List[dict], held: Dict[str, List[dict]],
            facts: List[str]) -> dict:
    started = time.perf_counter()
    X = encode([r["text"] for r in train])
    Xs = {s: encode([r["text"] for r in rows]) for s, rows in held.items()}
    seconds = time.perf_counter() - started
    n_texts = len(train) + sum(len(r) for r in held.values())
    result = {"encoder": name, "parameters": int(encode.parameters), "dim": int(X.shape[1]),
              "ms_per_text": round(seconds / n_texts * 1000, 2), "facts": {}}
    for fact in facts:
        y = np.array([r.get(fact, "unknown") for r in train])
        probe = LogisticRegression(C=1.0, max_iter=3000).fit(X, y)
        per_set = {}
        for s, rows in held.items():
            truth = np.array([r.get(fact, "unknown") for r in rows])
            nearest = y[np.argmax(Xs[s] @ X.T, axis=1)]
            per_set[s] = {
                "probe_accuracy": round(float(np.mean(probe.predict(Xs[s]) == truth)), 4),
                "nearest_accuracy": round(float(np.mean(nearest == truth)), 4),
            }
        result["facts"][fact] = per_set
    return result


def majority(train: List[dict], held: Dict[str, List[dict]], facts: List[str]) -> dict:
    out = {}
    for fact in facts:
        common = Counter(r.get(fact, "unknown") for r in train).most_common(1)[0][0]
        out[fact] = {s: round(float(np.mean([r.get(fact, "unknown") == common for r in rows])), 4) for s, rows in held.items()}
    return out


def report_md(runs: List[dict], encoders: List[dict], synthetic: bool) -> str:
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    lines = [
        "# Text encoders: how much meaning each one carries",
        "",
        "> Generated by `python scripts/measure_text_encoders.py` from a live run."
        + (" The messages are AI-made (synthetic), so these numbers describe those messages, not real customers,"
           "\n> borrowers or employees. Test messages use phrasings never seen in training." if synthetic else ""),
        "",
        f"- Date: {datetime.now().astimezone().strftime('%Y-%m-%d %H:%M %z')}; commit `{commit}`; "
        f"{platform.platform()}; Python {platform.python_version()}; CPU.",
        "- **probe**: logistic regression on the encoder's vectors. **nearest**: answer of the most similar training",
        "  message, as meaning-based precedent matching would see it. **majority**: always the most common answer.",
        "",
        "| Encoder | Parameters | Dim | ms per text |",
        "|---|---:|---:|---:|",
    ]
    for e in encoders:
        lines.append(f"| {e['encoder']} | {e['parameters']:,} | {e['dim']} | {e['ms_per_text']} |")
    lines += ["", "## Summary: mean probe accuracy over each domain's facts (first held-out set)", "",
              "| Domain | majority | " + " | ".join(e["encoder"] for e in encoders) + " |",
              "|---|---:|" + "---:|" * len(encoders)]
    for run in runs:
        first = next(iter(run["held"]))
        base = np.mean([run["majority"][f][first] for f in run["facts"]])
        cells = [np.mean([r["facts"][f][first]["probe_accuracy"] for f in run["facts"]]) for r in run["results"]]
        lines.append(f"| {run['domain']} | {base:.3f} | " + " | ".join(f"{c:.3f}" for c in cells) + " |")
    for run in runs:
        lines += ["", f"# {run['domain']}", "", f"Training messages: {run['n_train']}. Facts: "
                  + ", ".join(f"`{f}`" for f in run["facts"]) + "."]
        for s, n in run["held"].items():
            lines += ["", f"## `{s}` ({n} messages): accuracy", "",
                      "| Encoder | " + " | ".join(f"{f} probe | {f} nearest" for f in run["facts"]) + " |",
                      "|---|" + "---:|" * (2 * len(run["facts"]))]
            lines.append("| majority | " + " | ".join(f"{run['majority'][f][s]:.3f} | {run['majority'][f][s]:.3f}" for f in run["facts"]) + " |")
            for r in run["results"]:
                cells = [f"{r['facts'][f][s]['probe_accuracy']:.3f} | {r['facts'][f][s]['nearest_accuracy']:.3f}" for f in run["facts"]]
                lines.append(f"| {r['encoder']} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", nargs="*", default=["sentence-transformers/all-MiniLM-L6-v2", "answerdotai/ModernBERT-base"])
    parser.add_argument("--domains", nargs="*", default=list(DOMAINS), help="Built-in AI-made domains to run")
    parser.add_argument("--train", default=None, help="Your own labelled training messages (JSONL); replaces --domains")
    parser.add_argument("--test", nargs="*", default=[], help="Your own held-out labelled messages (JSONL files)")
    parser.add_argument("--out", default=None, help="Markdown report path (also writes the same name with .json)")
    args = parser.parse_args()

    if args.train:
        if not args.test:
            parser.error("--train needs at least one --test file")
        datasets = [("your data", load_file(args.train), {os.path.basename(t): load_file(t) for t in args.test})]
        synthetic = False
    else:
        datasets = [(d, load_file(DATA.format(DOMAINS[d][0], "train")),
                     {s: load_file(DATA.format(DOMAINS[d][0], s)) for s in DOMAINS[d][1]}) for d in args.domains]
        synthetic = True

    encoders = [("hashed words (no encoder)", hashed_encoder)]
    for model in args.models:
        print(f"[*] loading {model} ...", flush=True)
        encoders.append((model, transformer_encoder(model)))

    runs = []
    for domain, train, held in datasets:
        facts = facts_of(train)
        if not facts:
            raise SystemExit(f"{domain}: no yes / no / unknown fields to measure.")
        print(f"[*] {domain}: {len(train)} training messages, facts {facts}", flush=True)
        results = [measure(name, enc, train, held, facts) for name, enc in encoders]
        runs.append({"domain": domain, "n_train": len(train), "facts": facts,
                     "held": {s: len(r) for s, r in held.items()}, "majority": majority(train, held, facts),
                     "results": results})
    encoder_info = [{k: r[k] for k in ("encoder", "parameters", "dim")} for r in runs[0]["results"]]
    for info in encoder_info:  # speed averaged over every domain
        info["ms_per_text"] = round(float(np.mean([r["ms_per_text"] for run in runs for r in run["results"]
                                                    if r["encoder"] == info["encoder"]])), 2)
    print(json.dumps(runs, indent=2))
    if args.out:
        with open(args.out, "w", encoding="utf-8", newline="\n") as f:
            f.write(report_md(runs, encoder_info, synthetic))
        with open(os.path.splitext(args.out)[0] + ".json", "w", encoding="utf-8", newline="\n") as f:
            json.dump({"encoders": encoder_info, "runs": runs}, f, indent=2)
        print(f"[+] Wrote {args.out}")


if __name__ == "__main__":
    main()
