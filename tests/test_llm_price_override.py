"""The operator can state the real price of a hosted model the built-in table does not know."""

import pytest

from cdm.llm.base import LLMProviderConfig
from cdm.llm.groq_provider import GroqProvider


def _hosted():
    return GroqProvider(LLMProviderConfig(model_name="some-new-groq-model", api_key="test-key"))


def test_unknown_hosted_model_is_charged_at_the_highest_listed_price(monkeypatch):
    monkeypatch.delenv("CDM_LLM_PRICE_PER_MILLION", raising=False)
    assert _hosted().calculate_cost("some-new-groq-model", 1_000_000, 0) == 0.8


def test_stated_price_is_used(monkeypatch):
    monkeypatch.setenv("CDM_LLM_PRICE_PER_MILLION", "0.5,1.5")
    assert _hosted().calculate_cost("some-new-groq-model", 2_000_000, 1_000_000) == 2.5


@pytest.mark.parametrize("value", ["cheap", "1", "-1,2"])
def test_a_malformed_price_is_refused(monkeypatch, value):
    monkeypatch.setenv("CDM_LLM_PRICE_PER_MILLION", value)
    with pytest.raises(ValueError):
        _hosted().calculate_cost("some-new-groq-model", 1, 1)
