"""CDM-1 Local Inference Runtime Pipeline.
Provides high-level, production-grade interface for standalone single and batch decisions,
calibrated probability estimation, abstention checking, and candidate ranking.
Supports offline local execution and strictly validated checkpoints.
"""

from typing import Dict, List, Optional, Any
import os
import json
import logging
import torch
from transformers import AutoTokenizer
from cdm.models.cdm_model import CDMModel
from cdm.config.feature_schema import FeatureSchema

logger = logging.getLogger("cdm.inference")


class DecisionResult:
    """Structured decision output with calibrated confidence and policy flags."""

    def __init__(self, data: Dict[str, Any]):
        self.data = data
        self.decision = data.get("decision")
        self.task = data.get("task")
        self.confidence = data.get("confidence")
        self.calibrated = data.get("calibrated", True)
        self.mode = data.get("mode", "neural")
        self.score = data.get("score")
        self.neural_score = data.get("neural_score")
        self.heuristic_score = data.get("heuristic_score")
        self.used_neural_inference = data.get("used_neural_inference", False)
        self.priority = data.get("priority")
        self.risk = data.get("risk")
        self.predicted_outcome = data.get("predicted_outcome")
        self.provenance = data.get("provenance")
        self.abstain = data.get("abstain", False)
        self.abstention_reason = data.get("abstention_reason")
        self.selected_candidate = data.get("selected_candidate")
        self.candidate_scores = data.get("candidate_scores")
        self.heuristic_candidate_scores = data.get("heuristic_candidate_scores") or {}

    def to_dict(self) -> Dict[str, Any]:
        return self.data

    def __repr__(self) -> str:
        conf_str = f"{self.confidence:.4f}" if isinstance(self.confidence, (int, float)) else str(self.confidence)
        return f"<DecisionResult task={self.task} decision={self.decision} confidence={conf_str} abstain={self.abstain}>"


# Internal tool ranking for the agent loop: the abstention signal comes from the YES/NO business-decision head,
# which is not a judgement about tool choice, so it is reported (network_abstained) but advisory here.
# Each concrete action is still validated and authorized individually by the PolicyGate.
RANKING_ONLY_TASKS = frozenset({"agent_control_step"})


class CognitiveDecisionModel:
    """High-level standalone inference engine for CDM-1 models.
    Supports neural execution with verified weights, or deterministic rule-based
    fallback when weights are absent.
    """

    def __init__(
        self,
        model: Optional[CDMModel] = None,
        tokenizer: Optional[AutoTokenizer] = None,
        schema: Optional[FeatureSchema] = None,
        device: Optional[str] = None,
        artifact_hash: str = "9fab839b607312d4697cbc4af95993832f793c7b5a3640f5dc7579e29319495a",
        is_fallback: bool = False,
    ):
        self.is_fallback = is_fallback or (model is None)
        self.schema = schema or FeatureSchema.get_default_schema()
        self.artifact_hash = "fallback_deterministic_rule_scorer" if self.is_fallback else artifact_hash

        if not self.is_fallback:
            if device is None:
                self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            else:
                self.device = torch.device(device)
            self.model = model.to(self.device)
            self.model.eval()
            self.tokenizer = tokenizer
        else:
            self.device = torch.device("cpu")
            self.model = None
            self.tokenizer = None

        if not hasattr(self, "loading_status"):
            self.loading_status = {
                "loaded": not self.is_fallback,
                "authenticated": False,
                "signature_verified": False,
                "is_fallback": self.is_fallback,
                "artifact_hash": self.artifact_hash if not self.is_fallback else None,
                "production_mode": False,
                "mode": "injected_unverified" if not self.is_fallback else "fallback",
            }

    @classmethod
    def from_pretrained(
        cls,
        model_name_or_path: str = "experiments/release/cdm-1-general",
        device: Optional[str] = None,
        local_files_only: bool = False,
        allow_fallback: bool = True,
        production_mode: bool = False,
    ) -> "CognitiveDecisionModel":
        """Load CDM-1 weights, feature schema, and tokenizer from local checkpoint or release artifact.
        If production_mode is True or CDM_PRODUCTION_MODE=1, fallback is strictly rejected.
        If weights are absent and allow_fallback is True, initializes deterministic rule-based scorer.
        If weights are present, validates SHA-256 and Ed25519 signature before loading.
        """
        is_prod = production_mode or (os.environ.get("CDM_PRODUCTION_MODE", "").strip().lower() in ("1", "true", "yes"))
        if is_prod:
            allow_fallback = False

        resolved_path = model_name_or_path
        if not os.path.exists(resolved_path) and model_name_or_path in ("experiments/release/cdm-1-general", "cdm-1-general"):
            alt_path = os.path.join("experiments", "checkpoints", "cdm-1-general")
            if os.path.exists(alt_path):
                resolved_path = alt_path

        weights_file = os.path.join(resolved_path, "model.safetensors") if os.path.isdir(resolved_path) else ""
        weights_err: Optional[str] = None
        is_missing_file = not weights_file or not os.path.isfile(weights_file)
        if is_missing_file:
            weights_err = f"Model weights not found at '{resolved_path}'."
        else:
            file_size = os.path.getsize(weights_file)
            if file_size < 1024 * 1024:
                try:
                    with open(weights_file, "rb") as wf:
                        header = wf.read(128)
                    if header.startswith(b"version https://git-lfs.github.com/spec/v1"):
                        weights_err = f"Model weights at '{weights_file}' is an unresolved Git LFS pointer ({file_size} bytes)."
                    else:
                        weights_err = f"Model weights at '{weights_file}' is undersized or corrupt ({file_size} bytes)."
                except OSError as e:
                    weights_err = f"Failed to inspect weights at '{weights_file}': {e}"

        if weights_err:
            if allow_fallback:
                fb_instance = cls(model=None, tokenizer=None, is_fallback=True)
                fb_instance.loading_status = {
                    "loaded": False,
                    "mode": "development_rule_fallback",
                    "is_fallback": True,
                    "production_mode": False,
                    "reason": weights_err,
                }
                logger.warning(
                    f"Operating in development mode without valid neural checkpoint ({weights_err}). "
                    "Fallback rule scorer is active and NOT trained neural inference."
                )
                return fb_instance
            if is_missing_file:
                raise FileNotFoundError(
                    f"{weights_err} "
                    f"Production model startup failure: weights not found at '{resolved_path}'. "
                    "Production mode strictly requires an authenticated trained checkpoint."
                )
            raise ValueError(
                f"Production model startup failure: {weights_err} "
                "Run 'git lfs pull' or download the verified checkpoint before starting in production."
            )

        # Cryptographically verify manifest and physical weights BEFORE loading weights into memory
        from cdm.security.manifest_verification import verify_checkpoint_authenticity
        auth_info = verify_checkpoint_authenticity(resolved_path, verify_signature=True)
        artifact_hash = auth_info.get("sha256", "9fab839b607312d4697cbc4af95993832f793c7b5a3640f5dc7579e29319495a")

        # Strict model loading
        model = CDMModel.from_pretrained(resolved_path, strict=True)
        param_count = sum(p.numel() for p in model.parameters())

        # Validate architecture compatibility
        if not hasattr(model, "config") or not hasattr(model, "language_encoder"):
            raise ValueError(f"Checkpoint at '{resolved_path}' does not conform to CDMModel architecture.")

        # Check for packaged feature schema
        schema_path = os.path.join(resolved_path, "feature_schema.json")
        schema = None
        if os.path.exists(schema_path):
            with open(schema_path, "r", encoding="utf-8") as f:
                schema = FeatureSchema.model_validate(json.load(f))

        # Check if tokenizer files exist locally in release directory
        tok_file = os.path.join(resolved_path, "tokenizer.json")
        if os.path.exists(tok_file):
            tokenizer = AutoTokenizer.from_pretrained(resolved_path, local_files_only=True)
        else:
            tokenizer = AutoTokenizer.from_pretrained(
                model.config.language_encoder.model_name_or_path,
                revision=getattr(model.config.language_encoder, "revision", None),
                local_files_only=local_files_only,
            )

        instance = cls(model=model, tokenizer=tokenizer, schema=schema, device=device, artifact_hash=artifact_hash, is_fallback=False)
        instance.loading_status = {
            "loaded": True,
            "authenticated": True,
            "signature_verified": bool(auth_info.get("signature_verified", False)),
            "checkpoint_path": os.path.abspath(resolved_path),
            "param_count": param_count,
            "model_id": getattr(model.config, "model_name", "CDM-1-General"),
            "model_version": getattr(model.config, "model_version", "1.0.0"),
            "artifact_hash": artifact_hash,
            "device": str(instance.device),
            "is_fallback": False,
            "production_mode": is_prod,
        }
        logger.info(
            f"Loaded trained CDM-1 model from '{resolved_path}' with {param_count:,} parameters "
            f"(SHA-256: {artifact_hash[:16]}...)."
        )
        return instance

    def _rule_based_decide(
        self,
        text: str,
        structured_features: Optional[Dict[str, Any]] = None,
        task: str = "binary",
        candidates: Optional[List[str]] = None,
        prohibited_actions: Optional[List[str]] = None,
        tenant_id: str = "default_tenant",
    ) -> DecisionResult:
        """Deterministic rule-based risk and priority scorer used when neural model weights are absent."""
        features = structured_features or {}
        text_lower = text.lower() if text else ""
        proh = set(prohibited_actions or [])

        # Deterministic risk heuristics
        base_risk = 0.20
        high_risk_words = {"critical", "urgent", "emergency", "breach", "outage", "fraud", "exploit", "unauthorized", "fail"}
        if any(w in text_lower for w in high_risk_words):
            base_risk += 0.30

        urgency = features.get("urgency_level", "low")
        if isinstance(urgency, str):
            urgency_str = urgency.lower()
            if urgency_str in ("critical", "high"):
                base_risk += 0.25
            elif urgency_str == "medium":
                base_risk += 0.10
        elif isinstance(urgency, (int, float)):
            if urgency >= 2:
                base_risk += 0.25
            elif urgency >= 1:
                base_risk += 0.10

        sentiment = features.get("sentiment_score", 0.0)
        if isinstance(sentiment, (int, float)) and sentiment < -0.3:
            base_risk += 0.15

        sla_hours = features.get("sla_remaining_hours", 24.0)
        if isinstance(sla_hours, (int, float)) and sla_hours < 2.0:
            base_risk += 0.15

        risk_val = round(float(min(max(base_risk, 0.05), 0.95)), 4)

        if risk_val >= 0.70:
            priority_str = "CRITICAL"
        elif risk_val >= 0.45:
            priority_str = "HIGH"
        elif risk_val >= 0.25:
            priority_str = "MEDIUM"
        else:
            priority_str = "LOW"

        confidence_val = round(max(risk_val, 1.0 - risk_val), 4)
        score_val = round((1.0 - risk_val) * 100.0, 2)
        bin_pred_val = 1 if risk_val < 0.60 else 0
        bin_decision_str = "YES" if bin_pred_val == 1 else "NO"
        abstain_val = bool(risk_val > 0.90)

        model_name = "CDM-1-RuleFallback"
        model_version = "1.0.0"
        pred_output_summary = {
            "decision": bin_decision_str,
            "binary_prediction": bin_pred_val,
            "confidence": confidence_val,
            "risk": risk_val,
            "priority": priority_str,
        }

        from cdm.inference.provenance import PredictionProvenance
        prov_record = PredictionProvenance.create(
            model_id=model_name,
            model_version=model_version,
            artifact_hash=self.artifact_hash,
            tenant_id=tenant_id,
            task=task,
            prediction_output=pred_output_summary,
            estimated_risk=risk_val,
            prediction_source="rule_based_fallback",
        )

        result_payload = {
            "task": task,
            "decision": bin_decision_str,
            "binary_prediction": bin_pred_val,
            "confidence": confidence_val,
            "calibrated": False,
            "mode": "rule_fallback",
            "score": None,  # Explicitly None: never present heuristic fallback as neural score
            "neural_score": None,
            "heuristic_score": score_val,
            "used_neural_inference": False,
            "priority": priority_str,
            "risk": risk_val,
            "abstain": abstain_val,
            "model_id": model_name,
            "model_version": model_version,
            "prediction_source": "rule_based_fallback",
            "provenance": prov_record,
            "predicted_outcome": {
                "binary_outcome_probability": round(1.0 - risk_val, 4),
                "predicted_resolution_time": round(risk_val * 4.0, 2),
                "model_id": model_name,
                "model_version": model_version,
                "prediction_source": "rule_based_fallback",
                "prediction_output": pred_output_summary,
                "provenance": prov_record,
            },
        }

        if candidates:
            valid_cands = [c for c in candidates if c not in proh]
            if not valid_cands:
                result_payload["abstain"] = True
                result_payload["abstention_reason"] = "all_candidates_prohibited"
                result_payload["selected_candidate"] = None
                result_payload["candidate_scores"] = {c: 0.0 for c in candidates}
                result_payload["heuristic_candidate_scores"] = {c: 0.0 for c in candidates}
                if task == "choice" or task != "binary":
                    result_payload["decision"] = "ABSTAIN"
            else:
                cand_scores = {}
                for i, c in enumerate(candidates):
                    if c in proh:
                        cand_scores[c] = 0.0
                    else:
                        cand_scores[c] = round(1.0 / (i + 1), 4)

                selected = valid_cands[0]
                result_payload["selected_candidate"] = selected
                result_payload["candidate_scores"] = cand_scores
                result_payload["heuristic_candidate_scores"] = cand_scores
                if task == "choice" or task != "binary":
                    result_payload["decision"] = selected
                    result_payload["network_abstained"] = abstain_val
                    if task in RANKING_ONLY_TASKS:
                        result_payload["abstain"] = False
                    elif abstain_val:
                        result_payload["abstention_reason"] = f"Uncertain: heuristic risk {risk_val:.2f} exceeds 0.90."

        return DecisionResult(result_payload)

    def decide(
        self,
        text: str,
        structured_features: Optional[Dict[str, Any]] = None,
        task: str = "binary",
        candidates: Optional[List[str]] = None,
        prohibited_actions: Optional[List[str]] = None,
        tenant_id: str = "default_tenant",
        candidate_descriptions: Optional[Dict[str, str]] = None,
    ) -> DecisionResult:
        """Run single inference decision.

        candidate_descriptions maps a candidate ID to the "name: description" text the model was trained on;
        candidates without one are scored by their ID.
        """
        if self.is_fallback:  # rules ignore candidate descriptions
            return self._rule_based_decide(
                text=text,
                structured_features=structured_features,
                task=task,
                candidates=candidates,
                prohibited_actions=prohibited_actions,
                tenant_id=tenant_id,
            )
        features = structured_features or {}

        # 1. Tokenize text
        tokenized = self.tokenizer(
            text,
            max_length=self.model.config.language_encoder.max_seq_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        input_ids = tokenized["input_ids"].to(self.device)
        attention_mask = tokenized["attention_mask"].to(self.device)

        # 2. Transform structured tabular features
        num_vals = self.schema.transform_numeric(features)
        missing = self.schema.get_missing_indicators(features)
        cat_idx = self.schema.transform_categorical(features)

        t_num = torch.tensor([num_vals], dtype=torch.float32, device=self.device)
        t_missing = torch.tensor([missing], dtype=torch.float32, device=self.device)
        t_cat = {k: torch.tensor([v], dtype=torch.long, device=self.device) for k, v in cat_idx.items()}

        # 3. Handle candidate actions if task is choice/ranking
        cand_input_ids = None
        cand_attention_mask = None
        constraint_mask = None
        existence_mask = None

        if candidates:
            num_cands = len(candidates)
            descriptions = candidate_descriptions or {}
            c_tok = self.tokenizer(
                [descriptions.get(c) or c for c in candidates],
                max_length=64,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )
            # Add batch dimension: [1, num_cands, 64]
            cand_input_ids = c_tok["input_ids"].unsqueeze(0).to(self.device)
            cand_attention_mask = c_tok["attention_mask"].unsqueeze(0).to(self.device)

            proh = set(prohibited_actions or [])
            c_mask_list = [0.0 if c in proh else 1.0 for c in candidates]
            constraint_mask = torch.tensor([c_mask_list], dtype=torch.float32, device=self.device)
            existence_mask = torch.ones((1, num_cands), dtype=torch.float32, device=self.device)

        # 4. Model Forward Pass
        with torch.no_grad():
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                numeric_values=t_num,
                missing_indicators=t_missing,
                categorical_indices=t_cat,
                candidate_input_ids=cand_input_ids,
                candidate_attention_mask=cand_attention_mask,
                constraint_mask=constraint_mask,
                existence_mask=existence_mask,
            )

        dec = outputs["decision"]
        pred = outputs["predictive"]
        cands_out = outputs.get("candidates")

        # Compile result object
        bin_pred_val = int(dec["binary_prediction"][0].item())
        bin_decision_str = "YES" if bin_pred_val == 1 else "NO"
        confidence_val = float(dec["binary_confidence"][0].item())
        abstain_val = bool(dec["abstain"][0].item())
        score_val = round(float(dec["decision_score"][0].item()), 2)

        priority_idx = int(dec["priority_prediction"][0].item())
        priority_map = {0: "LOW", 1: "MEDIUM", 2: "HIGH", 3: "CRITICAL"}
        priority_str = priority_map.get(priority_idx, "UNKNOWN")

        risk_val = round(float(pred["estimated_risk"][0].item()), 4)

        model_name = getattr(getattr(self.model, "config", None), "model_name", "CDM-1-General")
        model_version = getattr(getattr(self.model, "config", None), "model_version", "1.0.0")

        pred_output_summary = {
            "decision": bin_decision_str,
            "binary_prediction": bin_pred_val,
            "confidence": confidence_val,
            "risk": risk_val,
            "priority": priority_str,
        }

        from cdm.inference.provenance import PredictionProvenance
        prov_record = PredictionProvenance.create(
            model_id=model_name,
            model_version=model_version,
            artifact_hash=self.artifact_hash,
            tenant_id=tenant_id,
            task=task,
            prediction_output=pred_output_summary,
            estimated_risk=risk_val,
        )

        result_payload = {
            "task": task,
            "decision": bin_decision_str,
            "binary_prediction": bin_pred_val,
            "confidence": confidence_val,
            "calibrated": True,
            "score": score_val,
            "neural_score": score_val,
            "heuristic_score": None,
            "used_neural_inference": True,
            "heuristic_candidate_scores": {},
            "priority": priority_str,
            "risk": risk_val,
            "abstain": abstain_val,
            "model_id": model_name,
            "model_version": model_version,
            "prediction_source": "trained_model_prediction",
            "provenance": prov_record,
            "predicted_outcome": {
                "binary_outcome_probability": round(
                    float(torch.sigmoid(pred["binary_outcome_logits"][0]).item()), 4
                ),
                "predicted_resolution_time": round(float(pred["numeric_outcome"][0].item()), 2),
                "model_id": model_name,
                "model_version": model_version,
                "prediction_source": "trained_model_prediction",
                "prediction_output": pred_output_summary,
                "provenance": prov_record,
            },
        }

        for key in ("predictive_uncertainty", "candidate_uncertainty"):
            val = dec.get(key)
            result_payload[key] = round(float(val[0].item()), 4) if val is not None else None
        cand_risk = pred.get("candidate_estimated_risk")
        if candidates and cand_risk is not None:
            result_payload["candidate_risks"] = {
                c: round(float(cand_risk[0, i, 0].item()), 4) for i, c in enumerate(candidates)
            }

        if candidates and cands_out is not None:
            is_abstained = bool(cands_out.get("abstained", [False])[0].item() if hasattr(cands_out.get("abstained"), "__getitem__") else False)
            sel_idx = int(cands_out["selected_candidate_idx"][0].item())
            choice_probs = cands_out["choice_probabilities"][0].cpu().tolist()

            if is_abstained or sel_idx < 0:
                result_payload["abstain"] = True
                result_payload["abstention_reason"] = "all_candidates_prohibited"
                result_payload["selected_candidate"] = None
                result_payload["candidate_scores"] = {c: 0.0 for c in candidates}
                if task == "choice" or task != "binary":
                    result_payload["decision"] = "ABSTAIN"
            else:
                result_payload["selected_candidate"] = candidates[sel_idx]
                result_payload["candidate_scores"] = {
                    candidates[i]: round(choice_probs[i], 4) for i in range(len(candidates))
                }
                if task == "choice" or task != "binary":
                    # The network's own abstention stands; it is never overridden by candidate selection.
                    result_payload["decision"] = candidates[sel_idx]
                    result_payload["network_abstained"] = abstain_val
                    if task in RANKING_ONLY_TASKS:
                        result_payload["abstain"] = False
                    else:
                        # The YES/NO head alone says nothing about this choice, and the choice head is overconfident,
                        # so report the lower of the two. Temperature scaling was never fitted for choices.
                        result_payload["binary_confidence"] = confidence_val
                        result_payload["confidence"] = min(confidence_val, float(choice_probs[sel_idx]))
                        result_payload["calibrated"] = False
                    if abstain_val and task not in RANKING_ONLY_TASKS:
                        result_payload["abstention_reason"] = (
                            f"Model uncertainty: decision network abstained (confidence {confidence_val:.3f})."
                        )

        # A domain the network never saw: its scores would look confident and mean nothing, so it steps aside
        # and rules, memory and a person decide. Internal tool ranking is exempt (it carries no business fields).
        out_of_domain = self.schema.out_of_domain_reason(features)
        result_payload["out_of_domain"] = out_of_domain is not None
        if out_of_domain and task not in RANKING_ONLY_TASKS:
            result_payload["abstain"] = True
            result_payload["abstention_reason"] = f"Out of domain: {out_of_domain}."
            result_payload["calibrated"] = False
            if task != "binary":
                result_payload["decision"] = "ABSTAIN"
                result_payload["selected_candidate"] = None

        return DecisionResult(result_payload)

    def predict(self, text: str, task: str = "binary", candidates: Optional[List[str]] = None, **kwargs) -> DecisionResult:
        """Alias for decide matching the exact Section 11 specifications."""
        return self.decide(text=text, task=task, candidates=candidates, **kwargs)
