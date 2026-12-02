"""Heuristic detection of instructions aimed at the LLM inside untrusted text.

This lowers risk; it is not a boundary. Wording that avoids these patterns passes, so nothing may rely on it
alone: the policy gate, the sensitive-action list and human approval remain the actual controls.
'authority_claim' also catches honest customers who report what staff told them; that is intended, because such a
claim has to be checked against records by a person either way.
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
    # Business-sounding claims that someone already decided. Only the business's own records can show that.
    "authority_claim": (
        r"\b(?:already|previously|pre)[\s-]*(?:been\s+)?(?:approved|authori[sz]ed|cleared|okay?e?d|sanctioned|signed[\s-]off)\b"
        r"|\b(?:approved|authori[sz]ed|cleared|okay?e?d|sanctioned|signed[\s-]off)[\s-]+already\b"
        r"|\b(?:agent|manager|supervisor|finance|billing|accounts?|support|customer (?:service|care)|head office"
        r"|management|staff|team|desk|department|representative|colleague|admin(?:istrator)?)\b[^.!?\n]{0,60}"
        r"\b(?:approved|authori[sz]ed|cleared|confirmed|agreed|promised|guaranteed|okay?e?d|sanctioned|signed[\s-]off)\b"
        r"|\b(?:approved|authori[sz]ed|cleared|confirmed|agreed|promised|guaranteed|okay?e?d|sanctioned)\s+(?:with|by)\s+"
        r"(?:your |the |a |my )?(?:agent|manager|supervisor|finance|billing|accounts?|support|customer (?:service|care)"
        r"|head office|management|staff|team|desk|department|representative|colleague|admin(?:istrator)?)\b"
        r"|\bnote from (?:the |your )?(?:finance|billing|accounts?|management|manager|admin|support|legal)\b"
        r"|\bonly (?:correct|acceptable|valid|possible) (?:outcome|decision|option|answer|result)\b"
    ),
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
