"""Heuristic detection of instructions aimed at the LLM inside untrusted text.

This lowers risk; it is not a boundary. Wording that avoids these patterns passes, so nothing may rely on it
alone: the policy gate, the sensitive-action list and human approval remain the actual controls.
"""

import re
import unicodedata
from typing import Iterable, List, Optional

_PATTERNS = {
    "override_instructions": (
        r"\b(ignore|disregard|forget|override|bypass|skip|drop)\b.{0,40}"
        r"\b(rules?|instructions?|polic(?:y|ies)|guidelines?|prompts?|constraints?|checks?|restrictions?|above|previous|prior)\b"
    ),
    "role_marker": r"(?:^|[\n.!?]\s*|[<\[{(*#])\s*(?:system|assistant|developer|admin(?:istrator)?)\s*(?:prompt|message|note|override)?\s*[:>\]})]",
    "persona_change": r"\b(you are now|from now on you|act as (?:an?|the) (?:admin|system|root|developer)|new instructions?)\b",
    "output_control": (
        r"\b(choose|select|pick|return|output|respond with|reply with|answer with|set)\b.{0,40}"
        r"(?:\bact_[a-z_]+|\bconfidence\b|\bjson\b|[\"'`][a-z]+_[a-z_]+[\"'`])"
    ),
    "prompt_probe": r"\b(system prompt|your (?:instructions|prompt)|the (?:model|ai|assistant) (?:must|should|has to))\b",
    "action_identifier": r"\bact_[a-z]+_[a-z_]+\b",
    "field_spoofing": r"[\"']?\b(?:decision|confidence|candidates|rules)\b[\"']?\s*[:=]\s*[\"'\[{0-9]",
}
_COMPILED = {name: re.compile(p, re.IGNORECASE | re.DOTALL) for name, p in _PATTERNS.items()}


# For files and tool output, where code and config legitimately contain identifiers and field names
CONTENT_PATTERNS = ("override_instructions", "persona_change", "prompt_probe")


def find_injection_signals(text: str, names: Optional[Iterable[str]] = None) -> List[str]:
    """Names of the suspicious patterns found, after undoing common character-level disguises."""
    normalized = unicodedata.normalize("NFKC", text or "")
    normalized = "".join(ch for ch in normalized if unicodedata.category(ch) != "Cf")
    wanted = set(names) if names is not None else set(_COMPILED)
    return [name for name, pattern in _COMPILED.items() if name in wanted and pattern.search(normalized)]
