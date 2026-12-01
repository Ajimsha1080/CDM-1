"""Layer 1: Local / OpenAI-Compatible Foundation Model Provider.
Supports local models (Ollama, vLLM, LocalAI) and deterministic mock mode for testing.
"""

from typing import Any, Dict, List, Tuple, Optional
from urllib.parse import urlparse
import os
import time
import json
import logging
import requests
from pydantic import BaseModel
from cdm.llm.base import BaseLLMProvider, LLMMessage, LLMProviderConfig

logger = logging.getLogger("cdm.llm.local")


class _UnsupportedRequest(RuntimeError):
    """The server refused a structured-output request."""


class LocalOpenAIProvider(BaseLLMProvider):
    """Local OpenAI-compatible API Provider (vLLM, Ollama, LM Studio, etc.)."""

    def __init__(self, config: Optional[LLMProviderConfig] = None):
        super().__init__(config=config)
        self.api_base = self.config.api_base or os.environ.get("OPENAI_BASE_URL", "http://localhost:11434/v1")
        self.api_key = self.config.api_key or os.environ.get("OPENAI_API_KEY", "dummy-local-key")
        self.is_loopback = (urlparse(self.api_base).hostname or "").lower() in ("localhost", "127.0.0.1", "::1")
        env_timeout = os.environ.get("CDM_LLM_TIMEOUT")
        if env_timeout:
            self.timeout_seconds = float(env_timeout)
        else:
            # CPU-only inference can take minutes per answer
            self.timeout_seconds = max(self.config.timeout_seconds, 600.0) if self.is_loopback else self.config.timeout_seconds

    def calculate_cost(self, model_name: str, input_tokens: int, output_tokens: int) -> float:
        """A model served from this machine has no per-token price."""
        return 0.0 if self.is_loopback else super().calculate_cost(model_name, input_tokens, output_tokens)

    def _call_model(self, messages: List[LLMMessage], temperature: float) -> Tuple[str, int, int]:
        return self._post(messages, temperature, None)

    def _call_structured(self, messages, temperature, schema) -> Tuple[str, int, int]:
        """Asks the server to constrain output to the schema, which small models rarely follow unaided."""
        if not (isinstance(schema, type) and issubclass(schema, BaseModel)):
            return self._post(messages, temperature, None)
        response_format = {
            "type": "json_schema",
            "json_schema": {"name": schema.__name__.strip("_"), "schema": schema.model_json_schema()},
        }
        try:
            return self._post(messages, temperature, response_format)
        except _UnsupportedRequest:
            logger.info("Server does not support json_schema output; retrying without it.")
            return self._post(messages, temperature, None)

    def _post(
        self, messages: List[LLMMessage], temperature: float, response_format: Optional[Dict[str, Any]]
    ) -> Tuple[str, int, int]:
        url = f"{self.api_base.rstrip('/')}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload: Dict[str, Any] = {
            "model": self.config.model_name,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": temperature,
            "max_tokens": 2048,
        }
        if response_format:
            payload["response_format"] = response_format
        if os.environ.get("CDM_LLM_REASONING_EFFORT"):
            payload["reasoning_effort"] = os.environ["CDM_LLM_REASONING_EFFORT"]

        attempt = 0
        while True:
            try:
                resp = requests.post(url, json=payload, headers=headers, timeout=self.timeout_seconds)
                if resp.status_code == 400 and response_format:
                    raise _UnsupportedRequest(resp.text[:500])
                if 400 <= resp.status_code < 500 and resp.status_code != 429:
                    raise RuntimeError(f"Local LLM rejected the request: HTTP {resp.status_code}: {resp.text[:500]}")
                if resp.status_code >= 400:
                    raise requests.ConnectionError(f"HTTP {resp.status_code}: {resp.text[:500]}")
                data = resp.json()
                break
            except requests.Timeout as err:
                # Repeating a generation that was too slow only makes it slower
                raise RuntimeError(f"Local LLM gave no answer within {self.timeout_seconds:.0f}s.") from err
            except requests.ConnectionError as err:
                attempt += 1
                if attempt > self.config.max_retries:
                    raise RuntimeError(f"Local LLM API failed after {attempt} attempts: {err}") from err
                wait_time = self.config.backoff_factor ** (attempt - 1)
                logger.warning(f"Local LLM error ({err}). Retrying in {wait_time:.2f}s...")
                time.sleep(wait_time)

        choice = data["choices"][0]
        if choice.get("finish_reason") == "length":
            raise RuntimeError("Local LLM answer was cut off at the output limit.")
        raw_text = choice["message"]["content"] or ""
        usage = data.get("usage", {})
        in_tok = usage.get("prompt_tokens", len(json.dumps(payload)) // 4)
        out_tok = usage.get("completion_tokens", len(raw_text) // 4)
        return raw_text, in_tok, out_tok


class MockLLMProvider(BaseLLMProvider):
    """Deterministic Mock LLM Provider for offline evaluation and unit testing."""

    def __init__(self, config: Optional[LLMProviderConfig] = None, response_canned: Optional[str] = None):
        super().__init__(config=config or LLMProviderConfig(provider_type="mock", model_name="mock-deterministic"))
        self.response_canned = response_canned
        self.history: List[List[LLMMessage]] = []

    def _call_model(self, messages: List[LLMMessage], temperature: float) -> Tuple[str, int, int]:
        self.history.append(messages)
        if self.response_canned:
            text = self.response_canned
        else:
            # Default deterministic response proposing an action
            last_msg = messages[-1].content if messages else ""
            if "repair" in last_msg.lower():
                text = json.dumps({
                    "tool": "read_file",
                    "arguments": {"path": "TICK-101.txt"},
                    "reason": "Repaired JSON following validation failure.",
                    "claim_goal_met": False,
                })
            else:
                text = json.dumps({
                    "tool": "read_file",
                    "arguments": {"path": "status.txt"},
                    "reason": "Inspecting operational health of payment system.",
                    "claim_goal_met": False,
                })

        in_tok = sum(len(m.content) for m in messages) // 4
        out_tok = len(text) // 4
        return text, in_tok, out_tok
