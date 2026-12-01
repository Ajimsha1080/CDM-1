"""CDM-1 DecisionEngine package and CDM_DECISION_ENGINE selector."""

import os
from typing import Optional

from cdm.inference.engines.base import DecisionEngine, filter_prohibited_candidates, mask_prohibited_scores
from cdm.inference.engines.neural_engine import CDMNeuralEngine
from cdm.inference.engines.rule_engine import RuleFallbackEngine
from cdm.inference.engines.tabular_engine import TabularEngine
from cdm.inference.engines.llm_engine import LLMEngine


def create_decision_engine(
    engine_type: Optional[str] = None,
    model_path: str = "experiments/release/cdm-1-general",
    local_files_only: bool = True,
    production_mode: bool = False,
) -> DecisionEngine:
    """Select and instantiate a DecisionEngine using env CDM_DECISION_ENGINE (auto|neural|rule_fallback|tabular|llm)."""
    selected = (engine_type or os.environ.get("CDM_DECISION_ENGINE", "auto")).strip().lower()
    if production_mode and selected in ("tabular", "llm", "rule_fallback"):
        raise RuntimeError(f"Decision engine '{selected}' is not permitted in production: it has no signed, evaluated release.")
    if selected == "rule_fallback":
        return RuleFallbackEngine()
    if selected == "tabular":
        return TabularEngine()
    if selected == "llm":
        return LLMEngine()
    if selected == "neural":
        return CDMNeuralEngine(
            model_path=model_path,
            local_files_only=local_files_only,
            production_mode=production_mode,
        )
    if selected == "auto":
        try:
            return CDMNeuralEngine(
                model_path=model_path,
                local_files_only=local_files_only,
                production_mode=production_mode,
            )
        except Exception:
            if production_mode:
                raise
            return RuleFallbackEngine()
    raise ValueError(f"Unsupported CDM_DECISION_ENGINE '{selected}'. Expected 'auto', 'neural', 'rule_fallback', 'tabular' or 'llm'.")


__all__ = [
    "DecisionEngine",
    "CDMNeuralEngine",
    "RuleFallbackEngine",
    "TabularEngine",
    "LLMEngine",
    "create_decision_engine",
    "filter_prohibited_candidates",
    "mask_prohibited_scores",
]
