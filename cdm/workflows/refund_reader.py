"""Small local reader for the refund questions: trained heads on frozen ModernBERT, no LLM needed.

Its training messages are AI-made, so it is experimental. It only proposes facts; every case still goes to a person.
It reads one sentence at a time, so a 'yes' or 'no' always comes with the sentence that shows it, and sentences that
contradict each other give 'unknown'.
"""

import hashlib
import json
import os
import re
from typing import Any, Dict, List

import numpy as np

from cdm.workflows.refund import Answer, FACT_QUESTIONS, RefundFact

HEADS_FILE, META_FILE = "heads.npz", "meta.json"
MAX_SENTENCES = 64
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+|\n+|;\s+")


def split_sentences(text: str) -> List[str]:
    return [s.strip() for s in _SENTENCE_END.split(text) if s.strip()]


def embed_texts(transformer: Any, tokenizer: Any, texts: List[str], batch_size: int = 16) -> np.ndarray:
    """Mean of the last and a middle layer plus the maximum of the last layer, ignoring padding."""
    import torch

    device, out = next(transformer.parameters()).device, []
    for i in range(0, len(texts), batch_size):
        batch = tokenizer(texts[i:i + batch_size], return_tensors="pt", padding=True, truncation=True, max_length=128)
        batch = {k: batch[k].to(device) for k in ("input_ids", "attention_mask")}
        with torch.inference_mode():
            layers = transformer(**batch, output_hidden_states=True).hidden_states
        mask = batch["attention_mask"][..., None]
        means = [(x * mask).sum(1) / mask.sum(1) for x in (layers[-1], layers[6])]
        out.append(torch.cat([*means, layers[-1].masked_fill(mask == 0, -1e9).max(1).values], 1).float().cpu().numpy())
    return np.concatenate(out)


def combine(sentences: List[str], answers: List[str]) -> RefundFact:
    """One answer for the message. Sentences that disagree give 'unknown'."""
    said = set(answers) - {Answer.UNKNOWN.value}
    if len(said) != 1:
        return RefundFact()
    answer = said.pop()
    return RefundFact(answer=Answer(answer), evidence=sentences[answers.index(answer)], source="reader")


class RefundReader:
    def __init__(self, transformer: Any, tokenizer: Any, heads: Dict[str, Any], threshold: float):
        self.transformer, self.tokenizer, self.heads, self.threshold = transformer, tokenizer, heads, threshold

    @classmethod
    def load(cls, path: str, transformer: Any, tokenizer: Any) -> "RefundReader":
        with open(os.path.join(path, META_FILE), encoding="utf-8") as f:
            meta = json.load(f)
        heads_path = os.path.join(path, HEADS_FILE)
        with open(heads_path, "rb") as f:
            if hashlib.sha256(f.read()).hexdigest() != meta["heads_sha256"]:
                raise ValueError(f"{heads_path} does not match its recorded checksum.")
        with np.load(heads_path, allow_pickle=False) as data:
            heads = {name: data[name] for name in data.files}
        return cls(transformer, tokenizer, heads, float(meta["threshold"]))

    def read_embedded(self, sentences: List[str], vectors: np.ndarray) -> Dict[str, RefundFact]:
        facts, x = {}, (vectors - self.heads["mean"]) / self.heads["std"]
        for question in FACT_QUESTIONS:
            logits = x @ self.heads[f"{question}.weight"].T + self.heads[f"{question}.bias"]
            p = np.exp(logits - logits.max(1, keepdims=True))
            p /= p.sum(1, keepdims=True)
            labels = [str(c) for c in self.heads[f"{question}.classes"]]
            answers = [labels[k] if row[k] >= self.threshold else "unknown" for row, k in zip(p, p.argmax(1))]
            facts[question] = combine(sentences, answers)
        return facts

    def read(self, text: str) -> Dict[str, RefundFact]:
        sentences = split_sentences(text)
        if not sentences or len(sentences) > MAX_SENTENCES:
            return {name: RefundFact() for name in FACT_QUESTIONS}
        return self.read_embedded(sentences, embed_texts(self.transformer, self.tokenizer, sentences))
