"""The operator can state the real price of a hosted model the built-in table does not know."""

import pytest

from cdm.llm.base import LLMProviderConfig
from cdm.llm.local_provider import LocalOpenAIProvider


def _hosted():
    return LocalOpenAIProvider(LLMProviderConfig(model_name="sarvam-105b", api_base="https://api.example.invalid/v1"))


def test_unknown_hosted_model_is_charged_at_the_highest_listed_price(monkeypatch):
    monkeypatch.delenv("CDM_LLM_PRICE_PER_MILLION", raising=False)
    assert _hosted().calculate_cost("sarvam-105b", 1_000_000, 0) == 15.0


def test_stated_price_is_used(monkeypatch):
    monkeypatch.setenv("CDM_LLM_PRICE_PER_MILLION", "0.5,1.5")
    assert _hosted().calculate_cost("sarvam-105b", 2_000_000, 1_000_000) == 2.5


@pytest.mark.parametrize("value", ["cheap", "1", "-1,2"])
def test_a_malformed_price_is_refused(monkeypatch, value):
    monkeypatch.setenv("CDM_LLM_PRICE_PER_MILLION", value)
    with pytest.raises(ValueError):
        _hosted().calculate_cost("sarvam-105b", 1, 1)
