"""The support-trained network steps aside for domains it never saw, instead of scoring them confidently."""

from types import SimpleNamespace

import pytest
import torch

from cdm.config.feature_schema import FeatureSchema
from cdm.inference.pipeline import CognitiveDecisionModel

SCHEMA = FeatureSchema.get_default_schema()


@pytest.mark.parametrize("features, expected", [
    ({}, None),
    ({"domain": "retail", "monetary_value_usd": 40}, None),
    ({"domain": "Customer_Support"}, None),
    ({"domain": 2}, None),  # an index, as the trained pipeline passes it
    ({"sentiment_score": 0.1, "loan_balance": 900}, None),  # partly known
    ({"domain": "healthcare"}, "domain 'healthcare'"),
    ({"loan_balance": 900, "days_overdue": 30}, None),  # unfamiliar fields alone: the text may still fit
    ({"loan_balance": None, "domain": None}, None),
])
def test_out_of_domain_reason(features, expected):
    reason = SCHEMA.out_of_domain_reason(features)
    assert (reason is None) if expected is None else (expected in reason)


class _Net(torch.nn.Module):
    """Stands in for the trained network: always a confident YES and the second candidate."""

    config = SimpleNamespace(language_encoder=SimpleNamespace(max_seq_length=8), model_name="test", model_version="0")

    def forward(self, **kwargs):
        n = kwargs["candidate_input_ids"].shape[1] if kwargs.get("candidate_input_ids") is not None else 0
        one = lambda v: torch.tensor([v])  # noqa: E731
        out = {
            "decision": {
                "binary_prediction": one(1), "binary_confidence": one(0.97), "abstain": one(False),
                "decision_score": one(91.0), "priority_prediction": one(1),
            },
            "predictive": {"estimated_risk": one(0.1), "binary_outcome_logits": one(2.0), "numeric_outcome": one(3.0)},
        }
        if n:
            out["candidates"] = {
                "abstained": one(False), "selected_candidate_idx": one(1),
                "choice_probabilities": torch.tensor([[0.1, 0.9]]),
            }
        return out


def _tokenizer(texts, max_length, **_):
    batch = len(texts) if isinstance(texts, list) else 1
    return {"input_ids": torch.zeros((batch, max_length), dtype=torch.long),
            "attention_mask": torch.ones((batch, max_length), dtype=torch.long)}


@pytest.fixture
def model():
    return CognitiveDecisionModel(model=_Net(), tokenizer=_tokenizer, device="cpu")


def test_known_domain_gets_the_networks_decision(model):
    result = model.decide("Refund for a broken kettle", {"domain": "retail"}, task="choice", candidates=["a", "b"])
    assert result.decision == "b" and not result.abstain and result.data["out_of_domain"] is False


def test_unknown_domain_abstains_so_a_person_decides(model):
    result = model.decide("Patient asks to move surgery", {"domain": "healthcare"}, task="choice", candidates=["a", "b"])
    assert result.abstain and result.decision == "ABSTAIN" and result.selected_candidate is None
    assert result.data["out_of_domain"] is True and "healthcare" in result.abstention_reason
    binary = model.decide("Loan question", {"domain": "lending"}, task="binary")
    assert binary.abstain and binary.decision == "YES"  # the raw answer stays visible, marked as not to be used


def test_internal_tool_ranking_is_not_blocked(model):
    result = model.decide("next step", {"domain": "lending"}, task="agent_control_step", candidates=["a", "b"])
    assert not result.abstain and result.decision == "b"
