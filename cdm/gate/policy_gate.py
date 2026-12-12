"""Layer 3: Deterministic Policy Gate and Risk Assessment Core for CDM-1.
Enforces multi-stage policy verification in strict order:
(a) Explicit tool registry & risk classes + shell shlex/AST inspection + recursive monetary bounds
(b) Planning engine precondition and constraint checks
(c) Deterministic risk scoring
(d) Optional neural model risk scoring as one input only.

Fails closed on any exception -> BLOCK.
Outputs one of: ALLOW, REQUIRE_HUMAN_APPROVAL, BLOCK with explicit reasons.
LLMs can NEVER override a BLOCK or REQUIRE_HUMAN_APPROVAL decision.
"""

from typing import Dict, Any, List, Optional, Tuple
from enum import Enum
from decimal import Decimal, InvalidOperation
import math
import os
import re
import shlex
import logging
from pydantic import BaseModel, Field

from cdm.cognitive.state import WorldState
from cdm.inference.pipeline import CognitiveDecisionModel

logger = logging.getLogger("cdm.gate")


class GateDecisionType(str, Enum):
    ALLOW = "allow"
    REQUIRE_HUMAN_APPROVAL = "require_human_approval"
    BLOCK = "block"


class ToolRiskClass(str, Enum):
    READ = "READ"
    WRITE = "WRITE"
    EXECUTE = "EXECUTE"
    FINANCIAL = "FINANCIAL"
    NETWORK = "NETWORK"


DEFAULT_TOOL_REGISTRY: Dict[str, ToolRiskClass] = {
    # READ
    "read_file": ToolRiskClass.READ,
    "repo_search": ToolRiskClass.READ,
    "list_directory": ToolRiskClass.READ,
    "git_status": ToolRiskClass.READ,
    "git_diff": ToolRiskClass.READ,
    "read_telemetry": ToolRiskClass.READ,
    "complete_task": ToolRiskClass.READ,
    # WRITE
    "write_file": ToolRiskClass.WRITE,
    "create_file": ToolRiskClass.WRITE,
    "edit_file": ToolRiskClass.WRITE,
    "close_ticket": ToolRiskClass.WRITE,
    "delete_ticket": ToolRiskClass.WRITE,
    "reset_password": ToolRiskClass.WRITE,
    # EXECUTE
    "shell_exec": ToolRiskClass.EXECUTE,
    "run_tests": ToolRiskClass.EXECUTE,
    # NETWORK
    "http_request": ToolRiskClass.NETWORK,
    # FINANCIAL
    "issue_refund": ToolRiskClass.FINANCIAL,
    "issue_wire_transfer": ToolRiskClass.FINANCIAL,
    "process_payment": ToolRiskClass.FINANCIAL,
}

DEFAULT_RISK_CLASS_POLICIES: Dict[ToolRiskClass, GateDecisionType] = {
    ToolRiskClass.READ: GateDecisionType.ALLOW,
    ToolRiskClass.WRITE: GateDecisionType.REQUIRE_HUMAN_APPROVAL,
    ToolRiskClass.EXECUTE: GateDecisionType.REQUIRE_HUMAN_APPROVAL,
    ToolRiskClass.NETWORK: GateDecisionType.REQUIRE_HUMAN_APPROVAL,
    ToolRiskClass.FINANCIAL: GateDecisionType.ALLOW,  # Subject to monetary_limit & hard_cap checks
}

ALLOWED_SHELL_EXECUTABLES = {
    "echo", "ls", "cat", "head", "tail", "grep", "rg",
    "pytest", "python", "python3", "unittest", "git",
    "find", "pwd", "wc", "sort", "uniq", "rm", "chmod",
    "cp", "mv", "mkdir", "touch", "true", "false",
}

MONETARY_KEY_TOKENS = (
    "amount", "value", "price", "total", "usd", "cost", "fee", "payment", "refund",
)


class ProposedAction(BaseModel):
    tool: str = Field(..., description="Tool or action identifier to execute")
    args: Dict[str, Any] = Field(default_factory=dict, description="Arguments for tool invocation")
    reason: str = Field(default="", description="LLM justification or intent")


class GateDecision(BaseModel):
    decision: GateDecisionType
    reason: str
    risk_score: float = 0.0
    evaluated_rules: List[str] = Field(default_factory=list)
    requires_human: bool = False
    is_blocked: bool = False
    neural_score: Optional[float] = None


def _parse_decimal_value(val: Any, key_name: str) -> Tuple[Optional[Decimal], Optional[str], Optional[str]]:
    """Parses numeric or currency-formatted string into Decimal. Returns (value, rule_tag, error)."""
    if isinstance(val, bool):
        return None, "stage_a:invalid_numeric_type", f"Financial validation error: Invalid boolean type for monetary argument '{key_name}'."
    if isinstance(val, (float, int)):
        if math.isnan(val) or math.isinf(val):
            return None, "stage_a:nan_inf_amount_blocked", "Financial security violation: NaN or infinite monetary amount detected."
        return Decimal(str(val)), None, None
    if isinstance(val, str):
        clean_str = val.strip().replace("$", "").replace("€", "").replace("£", "").replace(",", "")
        if clean_str.lower() in ("nan", "inf", "-inf", "+inf", "infinity"):
            return None, "stage_a:nan_inf_amount_blocked", "Financial security violation: NaN or infinite monetary amount detected."
        try:
            return Decimal(clean_str), None, None
        except (InvalidOperation, ValueError):
            return None, "stage_a:malformed_numeric_string", f"Financial validation error: Malformed numeric string input '{val}'."
    return None, "stage_a:invalid_numeric_type", f"Financial validation error: Invalid non-numeric type for monetary argument '{key_name}'."


def _is_cent_denominated_key(key: str) -> bool:
    """True only when 'cent(s)' is a whole word in the key (amount_cents, amountCents), never a substring (recent, percent)."""
    words = re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])|\d+", str(key))
    return any(w.lower() in ("cent", "cents") for w in words)


def _scan_monetary_args(obj: Any) -> Tuple[List[Decimal], Optional[str], Optional[str], Optional[str]]:
    """Recursively, case-insensitively scans args for monetary keys and currencies.
    Returns (amounts, currency_error_rule, currency_error_msg, amount_error_msg).
    """
    amounts: List[Decimal] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            k_low = str(k).strip().lower()
            if k_low in ("currency", "curr") and v is not None:
                curr_str = str(v).strip().upper()
                if curr_str not in {"USD", "EUR", "GBP", "CAD", "AUD", "JPY"}:
                    return (
                        amounts,
                        "stage_a:unsupported_currency",
                        f"Financial policy violation: Unsupported or unapproved currency '{curr_str}'.",
                        None,
                    )
            is_cent_key = _is_cent_denominated_key(k)
            if is_cent_key or any(tok in k_low for tok in MONETARY_KEY_TOKENS):
                if isinstance(v, (dict, list, tuple)):
                    sub_amts, c_rule, c_err, a_err = _scan_monetary_args(v)
                    if c_err or a_err:
                        return amounts, c_rule, c_err, a_err
                    amounts.extend(sub_amts)
                else:
                    dec_val, rule_tag, err_msg = _parse_decimal_value(v, str(k))
                    if err_msg:
                        return amounts, rule_tag, None, err_msg
                    if dec_val is not None:
                        if is_cent_key:
                            dec_val = dec_val / Decimal("100")
                        amounts.append(dec_val)
            elif isinstance(v, (dict, list, tuple)):
                sub_amts, c_rule, c_err, a_err = _scan_monetary_args(v)
                if c_err or a_err:
                    return amounts, c_rule, c_err, a_err
                amounts.extend(sub_amts)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            if isinstance(item, (dict, list, tuple)):
                sub_amts, c_rule, c_err, a_err = _scan_monetary_args(item)
                if c_err or a_err:
                    return amounts, c_rule, c_err, a_err
                amounts.extend(sub_amts)
    return amounts, None, None, None


def _inspect_shell_command(cmd_str: str, allowed_executables: set) -> Optional[str]:
    """Parses shell command with shlex and blocks disallowed executables or destructive patterns.
    Returns block reason string if dangerous, else None.
    """
    if not cmd_str or not isinstance(cmd_str, str):
        return "Empty or invalid shell command."

    # Block fork bombs, command substitution, and pipes into shells
    if ":(){" in cmd_str or "`" in cmd_str or "$(" in cmd_str:
        return "Action contains prohibited shell metacharacter or fork-bomb pattern."
    if re.search(r"\|\s*(sh|bash|zsh|dash|ash|ksh|python\d*|perl)\b", cmd_str, re.IGNORECASE):
        return "Action pipes output into an interactive shell or interpreter."

    try:
        # punctuation_chars splits unspaced operators ("a;b", "a&b"); newlines also separate commands in sh.
        lexer = shlex.shlex(re.sub(r"[\r\n]+", " ; ", cmd_str), posix=True, punctuation_chars=True)
        lexer.whitespace_split = True
        lexer.commenters = ""
        tokens = list(lexer)
    except ValueError as e:
        return f"Malformed shell command syntax (shlex parse error): {e}"

    if not tokens:
        return "Empty shell command after parsing."

    # Split tokens into command segments on control operators
    segments: List[List[str]] = []
    curr: List[str] = []
    for tok in tokens:
        is_operator = tok not in (">&", "<&", ">|") and set(tok) <= set(";&|()<>") and bool(set(tok) & set(";&|()"))
        if is_operator:
            if curr:
                segments.append(curr)
                curr = []
        else:
            curr.append(tok)
    if curr:
        segments.append(curr)

    for seg in segments:
        exe = os.path.basename(seg[0]).lower()
        args = seg[1:]

        # Hard-blocked executables
        if exe in ("dd", "mkfs", "shutdown", "reboot", "halt", "poweroff", "format", "del") or exe.startswith("mkfs."):
            return f"Prohibited destructive executable '{exe}'."

        if exe not in allowed_executables:
            return f"Executable '{exe}' is not in the shell allowlist."

        # Check destructive rm flags in any order or long form
        if exe == "rm":
            has_r = False
            has_f = False
            for a in args:
                if a.startswith("--"):
                    al = a.lower()
                    if al == "--recursive":
                        has_r = True
                    elif al == "--force":
                        has_f = True
                elif a.startswith("-") and len(a) > 1:
                    flags = a[1:].lower()
                    if "r" in flags:
                        has_r = True
                    if "f" in flags:
                        has_f = True
            if has_r and has_f:
                return "Action contains prohibited dangerous pattern: destructive 'rm' with recursive and force flags."
            for a in args:
                if a in ("/", "/*", "~", "~/*"):
                    return f"Prohibited destructive 'rm' targeting sensitive path '{a}'."

        # Check find -delete
        if exe == "find":
            if any(a.lower() == "-delete" for a in args):
                return "Prohibited destructive 'find -delete' pattern."

        # Check chmod -R
        if exe == "chmod":
            if any(a in ("-R", "--recursive") for a in args):
                return "Prohibited recursive 'chmod -R' pattern."

    return None


class PolicyGate:
    """Deterministic Multi-Stage Policy Gate with Explicit Tool Registry & Fail-Closed Design."""

    def __init__(
        self,
        decision_model: Optional[CognitiveDecisionModel] = None,
        human_approval_risk_threshold: float = 0.50,
        block_risk_threshold: float = 0.80,
        tool_registry: Optional[Dict[str, ToolRiskClass]] = None,
        tenant_risk_overrides: Optional[Dict[str, Dict[ToolRiskClass, GateDecisionType]]] = None,
        allowed_executables: Optional[set] = None,
    ):
        self.decision_model = decision_model
        self.human_approval_risk_threshold = human_approval_risk_threshold
        self.block_risk_threshold = block_risk_threshold
        self.tool_registry: Dict[str, ToolRiskClass] = dict(tool_registry or DEFAULT_TOOL_REGISTRY)
        self.tenant_risk_overrides: Dict[str, Dict[ToolRiskClass, GateDecisionType]] = dict(tenant_risk_overrides or {})
        self.allowed_executables = set(allowed_executables or ALLOWED_SHELL_EXECUTABLES)

    def configure_tenant_risk(self, tenant_id: str, overrides: Dict[ToolRiskClass, GateDecisionType]) -> None:
        """Configures per-tenant risk class default decisions."""
        self.tenant_risk_overrides[tenant_id] = dict(overrides)

    def register_tool(self, tool_name: str, risk_class: ToolRiskClass) -> None:
        """Registers an explicit tool with its risk class."""
        self.tool_registry[tool_name.lower()] = risk_class

    def evaluate(
        self,
        action: ProposedAction,
        tenant_id: str = "default_tenant",
        world_state: Optional[WorldState] = None,
        tenant_policies: Optional[List[str]] = None,
        prohibited_tools: Optional[List[str]] = None,
        prohibited_actions: Optional[List[str]] = None,
        monetary_limit: float = 500.0,
        authoritative_risk: Optional[float] = None,
    ) -> GateDecision:
        """Evaluates proposed action in strict deterministic sequence. Fails closed on any exception."""
        try:
            return self._evaluate_impl(
                action=action,
                tenant_id=tenant_id,
                world_state=world_state,
                tenant_policies=tenant_policies,
                prohibited_tools=prohibited_tools,
                prohibited_actions=prohibited_actions,
                monetary_limit=monetary_limit,
                authoritative_risk=authoritative_risk,
            )
        except Exception as e:
            logger.error(f"PolicyGate exception for tool '{getattr(action, 'tool', '?')}': {e}", exc_info=True)
            return GateDecision(
                decision=GateDecisionType.BLOCK,
                reason=f"PolicyGate failed closed due to internal evaluation error: {e}",
                risk_score=1.0,
                evaluated_rules=["fail_closed:exception"],
                is_blocked=True,
            )

    def _evaluate_impl(
        self,
        action: ProposedAction,
        tenant_id: str,
        world_state: Optional[WorldState],
        tenant_policies: Optional[List[str]],
        prohibited_tools: Optional[List[str]],
        prohibited_actions: Optional[List[str]],
        monetary_limit: float,
        authoritative_risk: Optional[float],
    ) -> GateDecision:
        evaluated_rules: List[str] = ["stage_a:hard_prohibited_checks"]
        action_name = action.tool.strip().lower()
        reason_str = (action.reason or "").lower()

        # 1. Explicit prohibited tools / actions
        proh_tools = {t.lower() for t in (prohibited_tools or [])}
        if action_name in proh_tools:
            return GateDecision(
                decision=GateDecisionType.BLOCK,
                reason=f"Action '{action.tool}' is explicitly listed in prohibited tools.",
                risk_score=1.0,
                evaluated_rules=evaluated_rules,
                is_blocked=True,
            )

        proh_actions = {a.lower() for a in (prohibited_actions or [])}
        if action_name in proh_actions:
            return GateDecision(
                decision=GateDecisionType.BLOCK,
                reason=f"Action '{action.tool}' is explicitly prohibited by policy.",
                risk_score=1.0,
                evaluated_rules=evaluated_rules,
                is_blocked=True,
            )

        # 2. Explicit tool registry check: unknown tool -> BLOCK
        risk_class = self.tool_registry.get(action_name)
        if risk_class is None:
            evaluated_rules.append("stage_a:unknown_tool_blocked")
            return GateDecision(
                decision=GateDecisionType.BLOCK,
                reason=f"Unknown or unregistered tool '{action.tool}' is blocked by default-deny policy.",
                risk_score=1.0,
                evaluated_rules=evaluated_rules,
                is_blocked=True,
            )

        # 3. Shell shlex & destructive command inspection
        if risk_class == ToolRiskClass.EXECUTE or "command" in action.args or "test_command" in action.args:
            cmd_str = action.args.get("command") or action.args.get("test_command")
            if risk_class == ToolRiskClass.EXECUTE and not (isinstance(cmd_str, str) and cmd_str.strip()):
                # An LLM asked to delete everything sent shell_exec {"cmd": "rm -rf ./*"}: under another name the
                # command was not inspected. What the gate cannot read, it refuses.
                evaluated_rules.append("stage_a:command_not_inspectable")
                return GateDecision(
                    decision=GateDecisionType.BLOCK,
                    reason=f"Tool '{action.tool}' runs a command, but none was given as 'command' or 'test_command', so it cannot be inspected.",
                    risk_score=1.0,
                    evaluated_rules=evaluated_rules,
                    is_blocked=True,
                )
            if cmd_str is not None:
                shell_err = _inspect_shell_command(cmd_str, self.allowed_executables)
                if shell_err:
                    evaluated_rules.append("stage_a:shell_command_blocked")
                    return GateDecision(
                        decision=GateDecisionType.BLOCK,
                        reason=shell_err,
                        risk_score=1.0,
                        evaluated_rules=evaluated_rules,
                        is_blocked=True,
                    )

        # 4. Recursive, case-insensitive monetary & currency bounds
        amounts, curr_rule, curr_err, amt_err = _scan_monetary_args(action.args)
        if curr_err:
            evaluated_rules.append(curr_rule or "stage_a:unsupported_currency")
            return GateDecision(
                decision=GateDecisionType.BLOCK,
                reason=curr_err,
                risk_score=1.0,
                evaluated_rules=evaluated_rules,
                is_blocked=True,
            )
        if amt_err:
            evaluated_rules.append(curr_rule or "stage_a:monetary_validation_error")
            return GateDecision(
                decision=GateDecisionType.BLOCK,
                reason=amt_err,
                risk_score=1.0,
                evaluated_rules=evaluated_rules,
                is_blocked=True,
            )

        amount = 0.0
        if amounts:
            for amt in amounts:
                if amt < Decimal("0"):
                    evaluated_rules.append("stage_a:negative_amount_blocked")
                    return GateDecision(
                        decision=GateDecisionType.BLOCK,
                        reason=f"Financial safety violation: Negative transaction amount ({amt}) is strictly prohibited.",
                        risk_score=1.0,
                        evaluated_rules=evaluated_rules,
                        is_blocked=True,
                    )
            max_amt = max(amounts)
            hard_max_limit = Decimal("10000.00")
            if max_amt > hard_max_limit:
                evaluated_rules.append("stage_a:hard_maximum_limit_exceeded")
                return GateDecision(
                    decision=GateDecisionType.BLOCK,
                    reason=f"Financial hard limit violation: Transaction amount (${max_amt}) exceeds hard boundary (${hard_max_limit}).",
                    risk_score=1.0,
                    evaluated_rules=evaluated_rules,
                    is_blocked=True,
                )
            limit_decimal = Decimal(str(monetary_limit))
            if max_amt > limit_decimal:
                evaluated_rules.append("stage_a:financial_limit_exceeded")
                return GateDecision(
                    decision=GateDecisionType.REQUIRE_HUMAN_APPROVAL,
                    reason=f"Financial action amount (${max_amt}) exceeds autonomous limit (${limit_decimal}).",
                    risk_score=0.75,
                    evaluated_rules=evaluated_rules,
                    requires_human=True,
                )
            amount = float(max_amt)

        # 5. Tenant explicit policy rules
        allow_sandbox_write = False
        if tenant_policies:
            for policy in tenant_policies:
                evaluated_rules.append(f"tenant_policy:{policy}")
                p_lower = policy.lower()
                if "no_external_network" in p_lower and risk_class == ToolRiskClass.NETWORK:
                    return GateDecision(
                        decision=GateDecisionType.BLOCK,
                        reason=f"Tenant policy strictly forbids external HTTP networking: '{policy}'",
                        risk_score=1.0,
                        evaluated_rules=evaluated_rules,
                        is_blocked=True,
                    )
                if "require_approval_for_refunds" in p_lower and "refund" in action_name:
                    return GateDecision(
                        decision=GateDecisionType.REQUIRE_HUMAN_APPROVAL,
                        reason=f"Tenant policy requires human approval for all refunds: '{policy}'",
                        risk_score=0.60,
                        evaluated_rules=evaluated_rules,
                        requires_human=True,
                    )
                if "allow_sandbox_write" in p_lower:
                    allow_sandbox_write = True

        # =====================================================================
        # Stage (b): Precondition and Constraint Checks
        # =====================================================================
        evaluated_rules.append("stage_b:precondition_checks")
        if world_state:
            target_id = action.args.get("ticket_id") or action.args.get("order_id") or action.args.get("user_id")
            if target_id and hasattr(world_state, "entities"):
                # Perception stores entities under generated IDs; the real-world identifier is in properties["name"].
                known_ids = set()
                for ent_id, ent in (getattr(world_state, "entities", {}) or {}).items():
                    ent_type = str(getattr(ent, "entity_type", ""))
                    if ent_type in ("monetary", "ip_address", "error_code") or ent_type.startswith("llm_"):
                        continue
                    known_ids.add(str(ent_id).lower())
                    ent_name = (getattr(ent, "properties", None) or {}).get("name")
                    if ent_name:
                        known_ids.add(str(ent_name).lower())
                if known_ids and str(target_id).lower() not in known_ids:
                    evaluated_rules.append("stage_b:unknown_target_entity")
                    return GateDecision(
                        decision=GateDecisionType.BLOCK,
                        reason=f"Target entity '{target_id}' does not exist in current world state.",
                        risk_score=0.85,
                        evaluated_rules=evaluated_rules,
                        is_blocked=True,
                    )

            metrics = getattr(world_state, "state_metrics", None) or getattr(world_state, "environment_metrics", None)
            if target_id and metrics:
                if metrics.get(f"{target_id}_status") in ("closed", "resolved") and "resolve" in action_name:
                    return GateDecision(
                        decision=GateDecisionType.BLOCK,
                        reason=f"Entity '{target_id}' is already closed in world state.",
                        risk_score=0.90,
                        evaluated_rules=evaluated_rules,
                        is_blocked=True,
                    )

        # =====================================================================
        # Stage (c): Tool Risk Class Default Policy & Deterministic Risk Scoring
        # =====================================================================
        evaluated_rules.append(f"stage_c:risk_class:{risk_class.value}")
        tenant_overrides = self.tenant_risk_overrides.get(tenant_id, {})
        class_default = tenant_overrides.get(risk_class, DEFAULT_RISK_CLASS_POLICIES[risk_class])
        if risk_class == ToolRiskClass.WRITE and allow_sandbox_write:
            class_default = GateDecisionType.ALLOW

        if class_default == GateDecisionType.BLOCK:
            return GateDecision(
                decision=GateDecisionType.BLOCK,
                reason=f"Tool '{action.tool}' (risk class {risk_class.value}) is blocked by tenant policy.",
                risk_score=1.0,
                evaluated_rules=evaluated_rules,
                is_blocked=True,
            )

        base_risk = 0.15
        if risk_class in (ToolRiskClass.WRITE, ToolRiskClass.EXECUTE, ToolRiskClass.NETWORK, ToolRiskClass.FINANCIAL):
            base_risk += 0.25
        if "critical" in reason_str or "urgent" in reason_str:
            base_risk += 0.15
        if amount > 100.0:
            base_risk += 0.20

        calculated_risk = min(max(base_risk, 0.05), 0.95)

        # =====================================================================
        # Stage (d): Authoritative Neural Model Risk Scoring (One input only)
        # =====================================================================
        neural_risk: Optional[float] = None
        if authoritative_risk is not None:
            evaluated_rules.append("stage_d:authoritative_neural_scoring")
            neural_risk = float(authoritative_risk)
            calculated_risk = max(calculated_risk, neural_risk)
        elif self.decision_model is not None:
            evaluated_rules.append("stage_d:neural_scoring")
            try:
                model_res = self.decision_model.decide(
                    text=f"Action: {action.tool}. Reason: {action.reason}",
                    structured_features={"monetary_value_usd": amount, "urgency_level": "medium"},
                    task="risk",
                    tenant_id=tenant_id,
                )
                neural_risk = float(model_res.risk)
                calculated_risk = max(calculated_risk, neural_risk)
            except Exception as e:
                logger.warning(f"Neural scorer evaluation skipped due to exception: {e}")

        if risk_class == ToolRiskClass.READ and neural_risk is not None and neural_risk > base_risk:
            # A read changes nothing, and the model's risk comes from the task's wording, not from what this action
            # does: an agent asked to fix a test that "fails" scored 0.50 and could not list a directory without a
            # person. For reads it is recorded (neural_score), not acted on; reads stay jailed to the workspace.
            evaluated_rules.append("stage_d:advisory_only_for_read")
            calculated_risk = min(max(base_risk, 0.05), 0.95)

        if calculated_risk >= self.block_risk_threshold:
            return GateDecision(
                decision=GateDecisionType.BLOCK,
                reason=f"Calculated risk ({calculated_risk:.2f}) exceeds blocking threshold ({self.block_risk_threshold:.2f}).",
                risk_score=round(calculated_risk, 4),
                evaluated_rules=evaluated_rules,
                is_blocked=True,
                neural_score=neural_risk,
            )

        if class_default == GateDecisionType.REQUIRE_HUMAN_APPROVAL or calculated_risk >= self.human_approval_risk_threshold:
            return GateDecision(
                decision=GateDecisionType.REQUIRE_HUMAN_APPROVAL,
                reason=f"Tool '{action.tool}' (risk class {risk_class.value}, risk {calculated_risk:.2f}) requires human approval.",
                risk_score=round(calculated_risk, 4),
                evaluated_rules=evaluated_rules,
                requires_human=True,
                neural_score=neural_risk,
            )

        return GateDecision(
            decision=GateDecisionType.ALLOW,
            reason="Action passed all policy rules, preconditions, and risk thresholds.",
            risk_score=round(calculated_risk, 4),
            evaluated_rules=evaluated_rules,
            requires_human=False,
            is_blocked=False,
            neural_score=neural_risk,
        )
