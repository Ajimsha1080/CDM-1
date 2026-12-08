"""The AI-made refund messages: marked as synthetic, and test phrases kept apart from training phrases."""

import json

from cdm.workflows.refund import FACT_QUESTIONS
from scripts import make_ai_refund_messages as gen


def test_test_phrases_never_appear_in_training():
    train, test = gen.pools_for(False), gen.pools_for(True)
    for q in FACT_QUESTIONS:
        train_phrases = {p.lower() for ps in train[q].values() for p in ps}
        assert not train_phrases & {p.lower() for ps in test[q].values() for p in ps}
        assert all(len(ps) == len(set(ps)) for ps in train[q].values())
    assert not set(train["noise"]) & set(test["noise"])


def test_ai_made_files_are_marked_and_do_not_overlap():
    rows = {}
    for name in ("train", "test", "final_check"):
        with open(f"research/datasets/ai_made_refund_{name}.jsonl", encoding="utf-8") as f:
            rows[name] = [json.loads(line) for line in f]
        assert all(r["synthetic"] is True for r in rows[name])
    train = {r["text"].lower() for r in rows["train"]}
    assert not train & {r["text"].lower() for r in rows["test"] + rows["final_check"]}
    assert gen.generate(20, 1, False, []) == gen.generate(20, 1, False, [])
