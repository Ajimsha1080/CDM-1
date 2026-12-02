"""Layer 1: Foundation Model Provider Subsystem for CDM-1 Agent Loop (Groq, or the offline mock)."""

from cdm.llm.base import (
    BaseLLMProvider,
    LLMMessage,
    LLMResponse,
    LLMProviderConfig,
)
from cdm.llm.validator import (
    validate_json_against_schema,
    validate_and_repair_json,
    LLMValidationError,
)
from cdm.llm.groq_provider import GroqProvider
from cdm.llm.local_provider import MockLLMProvider
from cdm.llm.factory import get_llm_provider

__all__ = [
    "BaseLLMProvider",
    "LLMMessage",
    "LLMResponse",
    "LLMProviderConfig",
    "validate_json_against_schema",
    "validate_and_repair_json",
    "LLMValidationError",
    "GroqProvider",
    "MockLLMProvider",
    "get_llm_provider",
]
