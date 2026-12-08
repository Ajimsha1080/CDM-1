"""Layer 1: Deterministic mock provider for offline evaluation and unit tests.

The module keeps its old name so existing imports work; the only real provider is Groq (cdm.llm.groq_provider).
"""

import json
from typing import List, Optional, Tuple

from cdm.llm.base import BaseLLMProvider, LLMMessage, LLMProviderConfig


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


class NoLLMProvider(BaseLLMProvider):
    """The server has no LLM of its own (CDM_LLM_PROVIDER=none): tenants bring theirs with PUT /v1/tenant/llm.

    Any call fails with a clear message, so an agent run pauses instead of acting on scripted answers.
    """

    def __init__(self, config: Optional[LLMProviderConfig] = None):
        super().__init__(config=config or LLMProviderConfig(provider_type="none", model_name="none"))

    def _call_model(self, messages: List[LLMMessage], temperature: float) -> Tuple[str, int, int]:
        raise RuntimeError(
            "This server has no LLM of its own and this tenant has not saved one. Save one with PUT /v1/tenant/llm."
        )
