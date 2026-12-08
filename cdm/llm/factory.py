"""Factory for the server's own Layer 1 LLM: Groq, the offline mock, or none (every tenant brings its own)."""

import logging
import os
from typing import Optional

from cdm.llm.base import BaseLLMProvider, LLMProviderConfig
from cdm.llm.groq_provider import GroqProvider
from cdm.llm.local_provider import MockLLMProvider, NoLLMProvider

logger = logging.getLogger("cdm.llm")

PROVIDERS = ("groq", "mock", "none")


def get_llm_provider(config: Optional[LLMProviderConfig] = None) -> BaseLLMProvider:
    """Groq when GROQ_API_KEY is set; otherwise the deterministic mock, or a refusal if a real LLM is required.

    Any other provider name is refused rather than silently replaced, so a stale setting cannot go unnoticed.
    """
    cfg = config or LLMProviderConfig()
    if config is None and os.environ.get("CDM_LLM_MODEL"):
        cfg.model_name = os.environ["CDM_LLM_MODEL"]
    provider_type = os.environ.get("CDM_LLM_PROVIDER", cfg.provider_type).strip().lower()
    if provider_type not in PROVIDERS:
        raise ValueError(f"Unsupported LLM provider '{provider_type}'. Use one of: {', '.join(PROVIDERS)}.")

    if provider_type == "mock":
        return MockLLMProvider(cfg)
    if provider_type == "none":
        return NoLLMProvider(cfg)

    if not (cfg.api_key or os.environ.get("GROQ_API_KEY")):
        if os.environ.get("CDM_REQUIRE_REAL_LLM", "").strip().lower() in ("1", "true", "yes"):
            raise RuntimeError("CDM_REQUIRE_REAL_LLM is set but GROQ_API_KEY is not configured.")
        logger.warning(
            "GROQ_API_KEY is not set: using the deterministic MOCK LLM. Agent actions are scripted, "
            "not model-generated. Set CDM_REQUIRE_REAL_LLM=1 to refuse to start instead."
        )
        return MockLLMProvider(cfg)
    return GroqProvider(cfg)
