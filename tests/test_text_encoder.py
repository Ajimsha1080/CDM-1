"""The optional text encoder: off unless configured, never fatal, and networks stay tied to the encoder they learned from."""

import json

import pytest
import torch
from fastapi import FastAPI
from fastapi.testclient import TestClient

import cdm.cognitive.engine as engine_module
from api.workflows import EXAMPLES_DIR, build_workflow_router
from cdm.cognitive.engine import CognitiveEngine
from cdm.learning.general_scorer import ScorerStore, hashed_words
from cdm.learning.human_decisions import HumanDecisionStore
from cdm.memory import text_encoder
from cdm.workflows.pack_store import PackStore
from cdm.workflows.packs import load_pack

LOAN = load_pack(f"{EXAMPLES_DIR}/loan_hardship.json")
FULL = {"balance": 1200.0, "days_overdue": 20, "plans_last_year": 0}
YES = {"wants_more_time": "yes", "hardship_stated": "yes", "disputes_debt": "no"}


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    monkeypatch.setattr(text_encoder, "_loaded", {})
    monkeypatch.setattr(text_encoder, "_errors", {})
    monkeypatch.delenv(text_encoder.ENV_MODEL, raising=False)
    monkeypatch.delenv(text_encoder.ENV_DOWNLOAD, raising=False)


def test_off_unless_a_model_is_named():
    assert text_encoder.load_text_encoder() is None
    assert text_encoder.encoder_name() is None
    assert text_encoder.status() == {"text_encoder": None, "mode": "hashed_words"}


def test_a_model_that_cannot_load_is_reported_and_hashed_words_stay(monkeypatch, tmp_path):
    monkeypatch.setenv(text_encoder.ENV_MODEL, str(tmp_path / "no_such_model"))
    assert text_encoder.load_text_encoder() is None
    status = text_encoder.status()
    assert status["mode"] == "hashed_words" and status["error"]
    assert text_encoder.load_text_encoder() is None  # not retried on every call


class _Tokenizer:
    def __call__(self, text, max_length=256, truncation=True, return_tensors="pt"):
        ids = torch.tensor([[len(w) for w in text.split()][:max_length] or [0]])
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}


class _Encoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.table = torch.nn.Embedding(64, 8)

    def forward(self, input_ids, attention_mask):
        return self.table(input_ids.clamp(max=63))  # (batch, tokens, 8)


def test_the_engine_embeds_memory_with_the_loaded_encoder(monkeypatch):
    monkeypatch.setattr(engine_module, "load_text_encoder", lambda: (_Encoder(), _Tokenizer()))
    engine = CognitiveEngine(decision_model=None)
    assert engine.memory_embedder.use_neural is True
    vec, mode = engine.memory_embedder.embed_with_metadata("my order arrived broken")
    assert mode == "transformer" and len(vec) == 8


def test_without_an_encoder_the_engine_keeps_its_fallback(monkeypatch):
    monkeypatch.setattr(engine_module, "load_text_encoder", lambda: None)
    assert CognitiveEngine(decision_model=None).memory_embedder.use_neural is False


def test_a_network_refuses_to_score_after_the_server_switches_encoder(tmp_path):
    who = {"tenant_id": "a", "role": "approver", "key_id": "k1"}
    db = str(tmp_path / "h.db")
    current = {"name": "text-encoder:model-a"}
    app = FastAPI()
    app.include_router(build_workflow_router(
        lambda: who, HumanDecisionStore(db), PackStore(db), lambda t: None,
        get_embedder=lambda: (lambda text: hashed_words("enc " + text, dim=32)),
        get_embedder_name=lambda: current["name"], scorers=ScorerStore(db),
    ))
    client = TestClient(app)
    client.put("/v1/workflows/loan_hardship", json=json.loads(LOAN.model_dump_json(by_alias=True, exclude_none=True)))
    for i in range(40):
        betting = i % 2 == 0
        text = f"{'I lost it all gambling' if betting else 'I lost my job'}, more time please (ref {i})"
        case = client.post("/v1/workflows/loan_hardship/cases",
                           json={"text": text, "records": FULL, "facts": YES, "training_allowed": True}).json()
        client.post(f"/v1/workflows/loan_hardship/cases/{case['case_id']}/decision",
                    json={"action": "decline_plan" if betting else "offer_payment_plan", "operator_id": "jo"})
    trained = client.post("/v1/workflows/loan_hardship/neural/train").json()
    assert trained["evaluation"]["encoder"] == "text-encoder:model-a"
    case = client.post("/v1/workflows/loan_hardship/cases", json={"text": "I lost my job.", "records": FULL, "facts": YES}).json()
    assert "scores" in case["assessment"]["neural_shadow"]
    current["name"] = "text-encoder:model-b"  # same vector size, different meaning: must not be mixed up
    case = client.post("/v1/workflows/loan_hardship/cases", json={"text": "I lost my job.", "records": FULL, "facts": YES}).json()
    assert "model-a" in case["assessment"]["neural_shadow"]["unavailable"]
    assert case["proposed_action"] == "offer_payment_plan"
