"""Small local reader for the refund questions: trained heads on frozen ModernBERT, no LLM needed.

Its training messages are AI-made, so it is experimental. It only proposes facts; every case still goes to a person.
It reads one sentence at a time, so a 'yes' or 'no' always comes with the sentence that shows it, and sentences that
contradict each other give 'unknown'.
"""

import hashlib
import json
import os
import re
from typing import Any, Dict, List, Union

import numpy as np

from cdm.workflows.refund import Answer, FACT_QUESTIONS, RefundFact

HEADS_FILE, META_FILE = "heads.npz", "meta.json"
MAX_SENTENCES = 64
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+|\n+|;\s+")


def split_sentences(text: str) -> List[str]:
    return [s.strip() for s in _SENTENCE_END.split(text) if s.strip()]


def sentence_features(transformer: Any, batch: Dict[str, Any]) -> Any:
    """Mean of the last and a middle layer plus the maximum of the last layer, ignoring padding. Keeps gradients."""
    import torch

    layers = transformer(**batch, output_hidden_states=True).hidden_states
    mask = batch["attention_mask"][..., None]
    means = [(x * mask).sum(1) / mask.sum(1) for x in (layers[-1], layers[6])]
    return torch.cat([*means, layers[-1].masked_fill(mask == 0, -1e9).max(1).values], 1)


def embed_texts(transformer: Any, tokenizer: Any, texts: List[str], batch_size: int = 16) -> np.ndarray:
    import torch

    device, out = next(transformer.parameters()).device, []
    for i in range(0, len(texts), batch_size):
        batch = tokenizer(texts[i:i + batch_size], return_tensors="pt", padding=True, truncation=True, max_length=128)
        batch = {k: batch[k].to(device) for k in ("input_ids", "attention_mask")}
        with torch.inference_mode():
            out.append(sentence_features(transformer, batch).float().cpu().numpy())
    return np.concatenate(out)


def file_sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def combine(sentences: List[str], answers: List[str]) -> RefundFact:
    """One answer for the message. Sentences that disagree give 'unknown'."""
    said = set(answers) - {Answer.UNKNOWN.value}
    if len(said) != 1:
        return RefundFact()
    answer = said.pop()
    return RefundFact(answer=Answer(answer), evidence=sentences[answers.index(answer)], source="reader")


class RefundReader:
    def __init__(self, transformer: Any, tokenizer: Any, heads: Dict[str, Any], threshold: Union[float, Dict[str, float]]):
        """threshold: one cut-off for every question, or one per question."""
        self.transformer, self.tokenizer, self.heads = transformer, tokenizer, heads
        self.thresholds = threshold if isinstance(threshold, dict) else {q: threshold for q in FACT_QUESTIONS}
        missing = set(FACT_QUESTIONS) - set(self.thresholds)
        if missing:
            raise ValueError(f"No cut-off for: {sorted(missing)}")

    @classmethod
    def load(cls, path: str, transformer: Any, tokenizer: Any) -> "RefundReader":
        """A reader with its own fine-tuned encoder ignores the shared transformer and tokenizer passed in."""
        with open(os.path.join(path, META_FILE), encoding="utf-8") as f:
            meta = json.load(f)
        heads_path = os.path.join(path, HEADS_FILE)
        if file_sha256(heads_path) != meta["heads_sha256"]:
            raise ValueError(f"{heads_path} does not match its recorded checksum.")
        if meta.get("encoder_dir"):
            from transformers import AutoModel, AutoTokenizer

            encoder_dir = os.path.join(path, meta["encoder_dir"])
            weights = os.path.join(encoder_dir, "model.safetensors")
            if file_sha256(weights) != meta["encoder_sha256"]:
                raise ValueError(f"{weights} does not match its recorded checksum.")
            transformer = AutoModel.from_pretrained(encoder_dir, local_files_only=True).eval()
            tokenizer = AutoTokenizer.from_pretrained(encoder_dir, local_files_only=True)
        with np.load(heads_path, allow_pickle=False) as data:
            heads = {name: data[name] for name in data.files}
        raw = meta["threshold"]
        threshold = {q: float(v) for q, v in raw.items()} if isinstance(raw, dict) else float(raw)
        return cls(transformer, tokenizer, heads, threshold)

    def read_embedded(self, sentences: List[str], vectors: np.ndarray) -> Dict[str, RefundFact]:
        facts, x = {}, (vectors - self.heads["mean"]) / self.heads["std"]
        for question in FACT_QUESTIONS:
            logits = x @ self.heads[f"{question}.weight"].T + self.heads[f"{question}.bias"]
            p = np.exp(logits - logits.max(1, keepdims=True))
            p /= p.sum(1, keepdims=True)
            labels = [str(c) for c in self.heads[f"{question}.classes"]]
            cut = self.thresholds[question]
            answers = [labels[k] if row[k] >= cut else "unknown" for row, k in zip(p, p.argmax(1))]
            facts[question] = combine(sentences, answers)
        return facts

    def read(self, text: str) -> Dict[str, RefundFact]:
        sentences = split_sentences(text)
        if not sentences or len(sentences) > MAX_SENTENCES:
            return {name: RefundFact() for name in FACT_QUESTIONS}
        return self.read_embedded(sentences, embed_texts(self.transformer, self.tokenizer, sentences))
