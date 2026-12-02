"""Layer 1: Foundation Model Provider Interface for CDM-1 Agent Loop.
Defines provider abstractions, message formats, structured response envelopes,
and per-tenant token and cost accounting.
"""

from typing import List, Dict, Any, Optional, Union, Type, Tuple
from abc import ABC, abstractmethod
import os
import time
import logging
from pydantic import BaseModel, Field

logger = logging.getLogger("cdm.llm")

# Groq on-demand prices (USD per million input, output tokens) from console.groq.com/docs/models, read 2026-12-02.
# Check them there; CDM_LLM_PRICE_PER_MILLION overrides them for the configured model.
PRICING_PER_MILLION: Dict[str, Tuple[float, float]] = {
    "openai/gpt-oss-120b": (0.33, 0.71),
    "openai/gpt-oss-20b": (0.17, 0.36),
    "qwen/qwen3.8-27b": (0.80, 4.00),  # preview model: Groq may withdraw it at short notice
    "mock": (0.0, 0.0),
}


class LLMMessage(BaseModel):
    role: str = Field(..., description="'system', 'user', or 'assistant'")
    content: str = Field(..., description="Message text payload")


class LLMResponse(BaseModel):
    raw_text: str
    parsed_json: Optional[Dict[str, Any]] = None
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    model_name: str
    latency_ms: float = 0.0
    tenant_id: str = "default_tenant"
    repaired: bool = False
    validation_error: Optional[str] = None


class LLMProviderConfig(BaseModel):
    provider_type: str = Field(default="groq", description="'groq' or 'mock'")
    model_name: str = Field(default="openai/gpt-oss-120b", description="Groq model identifier")
    api_key: Optional[str] = Field(default=None, description="API secret key (default: GROQ_API_KEY)")
    api_base: Optional[str] = Field(default=None, description="API address (default: Groq's OpenAI-compatible API)")
    max_output_tokens: int = Field(default=16000, description="Output cap per call, including reasoning")
    timeout_seconds: float = Field(default=120.0, description="Network timeout in seconds")
    max_retries: int = Field(default=3, description="Maximum retry count for transient rate limits or 5xx errors")
    backoff_factor: float = Field(default=1.5, description="Exponential backoff multiplier")
    temperature: float = Field(default=0.0, description="Sampling temperature")


class BaseLLMProvider(ABC):
    """Abstract Foundation Model Provider interface with tenant metering and schema enforcement."""

    def __init__(self, config: Optional[LLMProviderConfig] = None):
        self.config = config or LLMProviderConfig()
        self._tenant_usage: Dict[str, Dict[str, Any]] = {}

    def record_usage(self, tenant_id: str, input_tokens: int, output_tokens: int, cost_usd: float) -> None:
        """Records token counts and accrued cost per tenant."""
        if tenant_id not in self._tenant_usage:
            self._tenant_usage[tenant_id] = {
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
                "cost_usd": 0.0,
                "request_count": 0,
            }
        usage = self._tenant_usage[tenant_id]
        usage["input_tokens"] += input_tokens
        usage["output_tokens"] += output_tokens
        usage["total_tokens"] += (input_tokens + output_tokens)
        usage["cost_usd"] += cost_usd
        usage["request_count"] += 1

    def get_tenant_usage(self, tenant_id: str) -> Dict[str, Any]:
        """Returns cumulative usage statistics for a specific tenant."""
        return self._tenant_usage.get(
            tenant_id,
            {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "cost_usd": 0.0, "request_count": 0},
        )

    def calculate_cost(self, model_name: str, input_tokens: int, output_tokens: int) -> float:
        """Estimates cost in USD from per-million-token prices."""
        pricing_per_million = PRICING_PER_MILLION
        # The operator's own price for the configured model, e.g. from their provider's price list: "input,output"
        override = os.environ.get("CDM_LLM_PRICE_PER_MILLION", "").strip()
        if override:
            try:
                in_price, out_price = (float(p) for p in override.split(","))
            except ValueError:
                raise ValueError("CDM_LLM_PRICE_PER_MILLION must be 'input,output' prices in USD per million tokens.")
            if in_price < 0 or out_price < 0:
                raise ValueError("CDM_LLM_PRICE_PER_MILLION prices cannot be negative.")
            return round((input_tokens * in_price + output_tokens * out_price) / 1_000_000.0, 6)
        # Longest match first, so a name that contains another is billed as itself
        for prefix, (in_price, out_price) in sorted(pricing_per_million.items(), key=lambda kv: -len(kv[0])):
            if prefix in model_name.lower():
                return round((input_tokens * in_price + output_tokens * out_price) / 1_000_000.0, 6)
        # Unknown hosted model: assume the highest listed price so cost budgets are never under-counted
        in_price = max(p[0] for p in pricing_per_million.values())
        out_price = max(p[1] for p in pricing_per_million.values())
        return round((input_tokens * in_price + output_tokens * out_price) / 1_000_000.0, 6)

    @abstractmethod
    def _call_model(self, messages: List[LLMMessage], temperature: float) -> Tuple[str, int, int]:
        """Low-level model invocation returning (raw_text, input_tokens, output_tokens).
        Must be implemented by concrete providers with retry and timeout handling.
        """
        pass

    def _call_structured(
        self,
        messages: List[LLMMessage],
        temperature: float,
        schema: Optional[Union[Dict[str, Any], Type[BaseModel]]],
    ) -> Tuple[str, int, int]:
        """Model call when a JSON schema is wanted. Providers that can enforce one override this."""
        return self._call_model(messages, temperature=temperature)

    def complete(
        self,
        messages: List[LLMMessage],
        schema: Optional[Union[Dict[str, Any], Type[BaseModel]]] = None,
        tenant_id: str = "default_tenant",
    ) -> LLMResponse:
        """Executes LLM completion, validates structured JSON against schema,
        attempts one automatic JSON repair prompt on malformed output,
        and logs tenant token and cost accounting.
        """
        from cdm.llm.validator import validate_and_repair_json

        start_time = time.time()
        raw_text, in_tok, out_tok = self._call_structured(messages, self.config.temperature, schema)
        cost = self.calculate_cost(self.config.model_name, in_tok, out_tok)
        self.record_usage(tenant_id, in_tok, out_tok, cost)

        if not schema:
            latency_ms = (time.time() - start_time) * 1000.0
            return LLMResponse(
                raw_text=raw_text,
                parsed_json=None,
                input_tokens=in_tok,
                output_tokens=out_tok,
                cost_usd=cost,
                model_name=self.config.model_name,
                latency_ms=round(latency_ms, 2),
                tenant_id=tenant_id,
            )

        # Validate against schema with one single repair attempt if malformed
        parsed_json, is_valid, err_msg, was_repaired, repair_in, repair_out = validate_and_repair_json(
            raw_text=raw_text,
            schema=schema,
            messages=messages,
            call_fn=lambda msgs: self._call_structured(msgs, 0.0, schema),
        )

        if was_repaired:
            in_tok += repair_in
            out_tok += repair_out
            add_cost = self.calculate_cost(self.config.model_name, repair_in, repair_out)
            cost += add_cost
            self.record_usage(tenant_id, repair_in, repair_out, add_cost)

        latency_ms = (time.time() - start_time) * 1000.0

        return LLMResponse(
            raw_text=raw_text,
            parsed_json=parsed_json if is_valid else None,
            input_tokens=in_tok,
            output_tokens=out_tok,
            cost_usd=round(cost, 6),
            model_name=self.config.model_name,
            latency_ms=round(latency_ms, 2),
            tenant_id=tenant_id,
            repaired=was_repaired,
            validation_error=err_msg if not is_valid else None,
        )
