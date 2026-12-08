"""CDM-1 DecisionEngine package and CDM_DECISION_ENGINE selector."""

import os
from typing import Optional

from cdm.inference.engines.base import DecisionEngine, filter_prohibited_candidates, mask_prohibited_scores
from cdm.inference.engines.rule_engine import RuleFallbackEngine
from cdm.inference.engines.tabular_engine import TabularEngine
from cdm.inference.engines.llm_engine import LLMEngine


def create_decision_engine(
    engine_type: Optional[str] = None,
    production_mode: bool = False,
    **_legacy: object,
) -> DecisionEngine:
    """Select a DecisionEngine using env CDM_DECISION_ENGINE (auto|rule_fallback|tabular|llm). 'auto' is the rules."""
    selected = (engine_type or os.environ.get("CDM_DECISION_ENGINE", "auto")).strip().lower()
    if production_mode and selected in ("tabular", "llm"):
        raise RuntimeError(f"Decision engine '{selected}' is not permitted in production: it has no signed, evaluated release.")
    if selected in ("rule_fallback", "auto"):
        return RuleFallbackEngine()
    if selected == "tabular":
        return TabularEngine()
    if selected == "llm":
        return LLMEngine()
    raise ValueError(f"Unsupported CDM_DECISION_ENGINE '{selected}'. Expected 'auto', 'rule_fallback', 'tabular' or 'llm'.")


__all__ = [
    "DecisionEngine",
    "RuleFallbackEngine",
    "TabularEngine",
    "LLMEngine",
    "create_decision_engine",
    "filter_prohibited_candidates",
    "mask_prohibited_scores",
]
