#!/usr/bin/env python3
"""Leakage checker for CDM-1 train/val/test dataset splits.

Fails (exit code 1) if any validation or test example:
1. Matches a training example template after masking IDs and numbers, or
2. Has token-Jaccard similarity >= 0.60 with any training example.
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import List, Set, Tuple

_ID_RE = re.compile(
    r"(?:#?[A-Z]{2,}(?:-[A-Z0-9]+)+|#[A-Za-z0-9_-]+|\b(?:CUST|SYN|REAL|ORD|INC|TX|POL)-[A-Za-z0-9-]+\b)",
    re.IGNORECASE,
)
_NUM_RE = re.compile(r"\$?\d[\d,]*(?:\.\d+)?%?")
_WORD_RE = re.compile(r"[a-z0-9]+")


def normalize_template(text: str) -> str:
    """Mask IDs and numbers and normalize whitespace/casing."""
    masked = _ID_RE.sub("<ID>", text)
    masked = _NUM_RE.sub("<NUM>", masked)
    masked = re.sub(r"\s+", " ", masked).strip().lower()
    return masked


def tokenize_for_jaccard(text: str) -> Set[str]:
    """Tokenize normalized text into content words (excluding mask placeholders)."""
    norm = normalize_template(text)
    norm = norm.replace("<id>", " ").replace("<num>", " ")
    return set(_WORD_RE.findall(norm))


def token_jaccard(text_a: str, text_b: str) -> float:
    """Compute token-level Jaccard similarity between two texts."""
    ta = tokenize_for_jaccard(text_a)
    tb = tokenize_for_jaccard(text_b)
    if not ta and not tb:
        return 1.0
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def _load_texts(path: Path) -> List[Tuple[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"Dataset split not found: {path}")
    items: List[Tuple[str, str]] = []
    with path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            ex_id = str(obj.get("example_id", idx))
            text = str(obj.get("input_text") or obj.get("text") or "")
            items.append((ex_id, text))
    return items


def check_leakage(
    train_path: Path,
    val_path: Path,
    test_path: Path,
    jaccard_threshold: float = 0.6,
) -> Tuple[bool, List[str]]:
    """Return (passed, violations) checking val and test against train."""
    train_items = _load_texts(train_path)
    train_templates = {normalize_template(t): eid for eid, t in train_items}
    train_tokens = [(eid, t, tokenize_for_jaccard(t)) for eid, t in train_items]

    violations: List[str] = []
    for split_name, split_path in (("val", val_path), ("test", test_path)):
        for eid, text in _load_texts(split_path):
            tmpl = normalize_template(text)
            if tmpl in train_templates:
                violations.append(
                    f"[{split_name}] {eid} matches train template of {train_templates[tmpl]}"
                )
                continue
            toks = tokenize_for_jaccard(text)
            for tr_id, _, tr_toks in train_tokens:
                if not toks and not tr_toks:
                    sim = 1.0
                elif not toks or not tr_toks:
                    sim = 0.0
                else:
                    sim = len(toks & tr_toks) / len(toks | tr_toks)
                if sim >= jaccard_threshold:
                    violations.append(
                        f"[{split_name}] {eid} has token-Jaccard={sim:.3f} >= {jaccard_threshold} with train {tr_id}"
                    )
                    break

    return len(violations) == 0, violations


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit train/val/test splits for template and token leakage.")
    parser.add_argument("--train", default="research/datasets/train.jsonl")
    parser.add_argument("--val", default="research/datasets/val.jsonl")
    parser.add_argument("--test", default="research/datasets/test.jsonl")
    parser.add_argument("--threshold", type=float, default=0.6)
    args = parser.parse_args()

    passed, violations = check_leakage(
        Path(args.train),
        Path(args.val),
        Path(args.test),
        jaccard_threshold=args.threshold,
    )
    if not passed:
        print(f"FATAL: Dataset leakage detected ({len(violations)} violation(s)):", file=sys.stderr)
        for v in violations[:20]:
            print(f"  - {v}", file=sys.stderr)
        sys.exit(1)

    print("SUCCESS: Zero template or token-Jaccard leakage detected across val/test vs train.")


if __name__ == "__main__":
    main()
