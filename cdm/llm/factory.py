"""Factory for selecting and instantiating Layer 1 Foundation Model Providers."""

import logging
import os
from typing import Optional
from cdm.llm.base import BaseLLMProvider, LLMProviderConfig
from cdm.llm.anthropic_provider import AnthropicProvider
from cdm.llm.local_provider import LocalOpenAIProvider, MockLLMProvider

logger = logging.getLogger("cdm.llm")


def get_llm_provider(config: Optional[LLMProviderConfig] = None) -> BaseLLMProvider:
    """Instantiates LLM provider based on configuration or environment variables.
    Falls back gracefully to MockLLMProvider when offline or API keys are absent.
    """
    cfg = config or LLMProviderConfig()
    if config is None and os.environ.get("CDM_LLM_MODEL"):
        cfg.model_name = os.environ["CDM_LLM_MODEL"]
    provider_type = os.environ.get("CDM_LLM_PROVIDER", cfg.provider_type).lower()

    if provider_type == "anthropic":
        key = cfg.api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            if os.environ.get("CDM_REQUIRE_REAL_LLM", "").strip().lower() in ("1", "true", "yes"):
                raise RuntimeError("CDM_REQUIRE_REAL_LLM is set but ANTHROPIC_API_KEY is not configured.")
            logger.warning(
                "ANTHROPIC_API_KEY is not set: using the deterministic MOCK LLM. Agent actions are scripted, "
                "not model-generated. Set CDM_REQUIRE_REAL_LLM=1 to refuse to start instead."
            )
            return MockLLMProvider(cfg)
        return AnthropicProvider(cfg)

    elif provider_type in ("openai", "openai_compatible", "local"):
        if cfg.model_name.startswith("claude"):
            raise ValueError("Set CDM_LLM_MODEL to a model your local server provides, e.g. qwen2.5:3b.")
        return LocalOpenAIProvider(cfg)

    elif provider_type == "mock":
        return MockLLMProvider(cfg)

    # Default fallback
    return MockLLMProvider(cfg)
