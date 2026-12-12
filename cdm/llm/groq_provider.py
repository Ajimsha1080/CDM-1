"""Layer 1: Groq Foundation Model Provider.

Groq serves open models through an OpenAI-compatible chat API. Answers are asked for in a fixed JSON format when a
schema is given; servers or models that refuse that format are retried without it. Rate limits are waited out as
long as Groq says, so a busy minute does not turn into a missing answer.
"""

import json
import logging
import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple

import requests
from pydantic import BaseModel

from cdm.llm.base import BaseLLMProvider, LLMMessage, LLMProviderConfig

logger = logging.getLogger("cdm.llm.groq")

GROQ_API_BASE = "https://api.groq.com/openai/v1"
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
_TRY_AGAIN = re.compile(r"try again in (?:(\d+)m)?([\d.]+)(ms|s)", re.I)
# Times a request is sampled again when the model answers with a tool call nobody offered it
TOOL_CALL_RESAMPLES = 2


class _UnsupportedRequest(RuntimeError):
    """The model refused a structured-output request."""


def rate_limit_wait(resp: Any) -> Optional[float]:
    """Seconds Groq asks us to wait before retrying, from the Retry-After header or the error text."""
    header = (getattr(resp, "headers", None) or {}).get("retry-after")
    if header:
        try:
            return float(header)
        except ValueError:
            pass
    match = _TRY_AGAIN.search(getattr(resp, "text", "") or "")
    if match:
        minutes, amount, unit = match.groups()
        seconds = float(amount) / (1000.0 if unit.lower() == "ms" else 1.0)
        return seconds + 60.0 * int(minutes or 0)
    return None


def refused_tool_call(resp: Any) -> Optional[str]:
    """The tool call Groq refused (its 'failed_generation'), as JSON text, when it is a complete one: an object with
    a 'name' and 'arguments'. It is the model's real answer, given in its own tool-call format."""
    try:
        failed = json.loads(getattr(resp, "text", "") or "{}").get("error", {}).get("failed_generation")
        call = json.loads(failed) if isinstance(failed, str) else None
    except (ValueError, AttributeError):
        return None
    if isinstance(call, dict) and isinstance(call.get("name"), str) and isinstance(call.get("arguments"), dict):
        return json.dumps(call)
    return None


def error_code(resp: Any) -> Optional[str]:
    """The error code in an OpenAI-style error body, such as 'tool_use_failed'."""
    try:
        return str(json.loads(getattr(resp, "text", "") or "{}").get("error", {}).get("code") or "") or None
    except (ValueError, AttributeError):
        return None


class GroqProvider(BaseLLMProvider):
    """Groq chat completions with schema-constrained output, rate-limit waits and bounded retries."""

    LABEL = "Groq"  # names the service in error messages

    def __init__(self, config: Optional[LLMProviderConfig] = None):
        super().__init__(config=config)
        self.api_base = (self.config.api_base or os.environ.get("GROQ_API_BASE") or GROQ_API_BASE).rstrip("/")
        if not self.api_base.startswith("https://"):
            raise ValueError("The Groq API address must use https, so the API key is never sent in plain text.")
        self.api_key = self.config.api_key or os.environ.get("GROQ_API_KEY")
        env_timeout = os.environ.get("CDM_LLM_TIMEOUT")
        self.timeout_seconds = float(env_timeout) if env_timeout else self.config.timeout_seconds
        # Waiting out rate limits is separate from retrying failures: a free plan may need several waits
        self.max_rate_limit_waits = int(os.environ.get("CDM_LLM_RATE_LIMIT_WAITS", "8"))
        self.max_rate_limit_wait_seconds = float(os.environ.get("CDM_LLM_MAX_RATE_LIMIT_WAIT", "60"))

    def _send(self, url: str, payload: Dict[str, Any], headers: Dict[str, str]) -> Any:
        return requests.post(url, json=payload, headers=headers, timeout=self.timeout_seconds)

    def _call_model(self, messages: List[LLMMessage], temperature: float) -> Tuple[str, int, int]:
        return self._post(messages, temperature, None)

    def _call_structured(self, messages, temperature, schema) -> Tuple[str, int, int]:
        if not (isinstance(schema, type) and issubclass(schema, BaseModel)):
            return self._post(messages, temperature, None)
        response_format = {
            "type": "json_schema",
            "json_schema": {"name": schema.__name__.strip("_"), "schema": schema.model_json_schema()},
        }
        try:
            return self._post(messages, temperature, response_format)
        except _UnsupportedRequest:
            logger.info("Model does not support json_schema output; retrying without it.")
            return self._post(messages, temperature, None)

    def _post(
        self, messages: List[LLMMessage], temperature: float, response_format: Optional[Dict[str, Any]]
    ) -> Tuple[str, int, int]:
        if not self.api_key:
            raise RuntimeError(f"{self.LABEL} is not configured. Set GROQ_API_KEY or provide api_key in LLMProviderConfig.")
        payload: Dict[str, Any] = {
            "model": self.config.model_name,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": temperature,
            "max_tokens": self.config.max_output_tokens,
        }
        if response_format:
            payload["response_format"] = response_format
        if os.environ.get("CDM_LLM_REASONING_EFFORT"):
            payload["reasoning_effort"] = os.environ["CDM_LLM_REASONING_EFFORT"]
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}

        failures = waits = resamples = 0
        while True:
            try:
                resp = self._send(f"{self.api_base}/chat/completions", payload, headers)
            except requests.Timeout as err:
                # Repeating a generation that was too slow only makes it slower
                raise RuntimeError(f"{self.LABEL} gave no answer within {self.timeout_seconds:.0f}s.") from err
            except requests.ConnectionError as err:
                failures += 1
                if failures > self.config.max_retries:
                    raise RuntimeError(f"{self.LABEL} API failed after {failures} attempts: {err}") from err
                time.sleep(self.config.backoff_factor ** (failures - 1))
                continue

            if resp.status_code == 429:
                waits += 1
                wait = rate_limit_wait(resp)
                if waits > self.max_rate_limit_waits or (wait or 0) > self.max_rate_limit_wait_seconds:
                    raise RuntimeError(f"{self.LABEL} rate limit still reached after {waits} wait(s): {resp.text[:300]}")
                wait = wait if wait is not None else self.config.backoff_factor ** (waits - 1)
                logger.warning(f"{self.LABEL} rate limit reached; waiting {wait:.1f}s as asked (wait {waits}).")
                time.sleep(wait + 0.25)
                continue
            if 300 <= resp.status_code < 400:
                # A redirect could lead the API key and the messages somewhere else, so it is never followed
                raise RuntimeError(f"{self.LABEL} redirected the request (HTTP {resp.status_code}); redirects are not followed.")
            if resp.status_code == 400 and error_code(resp) == "tool_use_failed":
                # Some models (gpt-oss) now and then answer with a native tool call though no tool was offered,
                # and Groq refuses that answer. The request is fine: another sample usually answers in text.
                resamples += 1
                if resamples > TOOL_CALL_RESAMPLES:
                    call = refused_tool_call(resp)
                    if call is not None:
                        # gpt-oss on Groq answered every try this way: the caller reads the call it meant
                        logger.warning(f"{self.LABEL} model kept answering with a tool call; using that call as its answer.")
                        return call, len(json.dumps(payload)) // 4, len(call) // 4
                    raise RuntimeError(f"{self.LABEL} model kept answering with a tool call instead of text "
                                       f"({resamples} tries): {resp.text[:300]}")
                logger.warning(f"{self.LABEL} model answered with a tool call; asking again (try {resamples + 1}).")
                continue
            if resp.status_code == 400 and response_format:
                # Groq words this differently per model; a request that is bad for another reason fails again
                # on the retry without the format, and is not retried after that
                raise _UnsupportedRequest(resp.text[:500])
            if 400 <= resp.status_code < 500:
                # Bad requests cannot succeed on retry
                raise RuntimeError(f"{self.LABEL} rejected the request: HTTP {resp.status_code}: {resp.text[:500]}")
            if resp.status_code >= 500:
                failures += 1
                if failures > self.config.max_retries:
                    raise RuntimeError(f"{self.LABEL} API failed after {failures} attempts: HTTP {resp.status_code}")
                time.sleep(self.config.backoff_factor ** (failures - 1))
                continue
            data = resp.json()
            break

        choice = data["choices"][0]
        if choice.get("finish_reason") == "length":
            raise RuntimeError(f"{self.LABEL} answer was cut off at the output limit.")
        message = choice.get("message") or {}
        if message.get("refusal"):
            raise RuntimeError(f"{self.LABEL} model refused to answer: {str(message['refusal'])[:200]}")
        raw_text = message.get("content") or ""
        usage = data.get("usage", {})
        in_tok = usage.get("prompt_tokens", len(json.dumps(payload)) // 4)
        out_tok = usage.get("completion_tokens", len(raw_text) // 4)
        return raw_text, in_tok, out_tok
