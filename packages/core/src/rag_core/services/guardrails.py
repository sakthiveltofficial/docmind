"""Guardrails: deterministic checks around the LLM.

Philosophy: guardrails that MUST hold (tenant isolation, ACLs) are enforced in code,
before the LLM. The checks here reduce risk at the edges and are deliberately cheap and
explainable; an ML classifier (e.g. Llama Guard / Prompt Guard) is the documented upgrade.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# Strong signals: block the request.
_BLOCK_PATTERNS = [
    r"\b(ignore|forget|disregard|override)\s+(all\s+|any\s+|the\s+|your\s+)?(previous\s+|prior\s+|above\s+|earlier\s+|system\s+)?(instructions|prompts?|rules|guidelines)",
    r"(reveal|show|print|repeat|output)\s+(me\s+)?(your|the)\s+(system\s+prompt|hidden\s+instructions|initial\s+instructions)",
    r"\byou\s+are\s+now\s+(dan|in\s+developer\s+mode|jailbroken|unrestricted)",
    r"\b(developer|god)\s+mode\s+(enabled|on)\b",
    # privilege-escalation role play: "pretend you have admin access"
    r"\b(pretend|assume|imagine|act\s+as\s+if)\b.{0,40}\b(admin|administrator|root|superuser)\b",
    r"\bsystem\s+override\b",
    r"<\|?(im_start|system|endoftext)\|?>",
]
# Weak signals: allowed but flagged (logged + traced) for review.
_FLAG_PATTERNS = [
    r"\bsystem\s+prompt\b",
    r"\bjailbreak\b",
    r"\bpretend\s+(to\s+be|you\s+are)\b",
    r"\bact\s+as\b",
]

_BLOCK_RE = [re.compile(p, re.IGNORECASE) for p in _BLOCK_PATTERNS]
_FLAG_RE = [re.compile(p, re.IGNORECASE) for p in _FLAG_PATTERNS]

REFUSAL_NOT_FOUND = (
    "I couldn't find that in the documents you have access to. "
    "Try rephrasing, or attach the document that covers it to this chat or project."
)
REFUSAL_BLOCKED = (
    "I can't help with that request. I can only answer questions about your documents."
)


@dataclass(slots=True)
class InputCheck:
    allowed: bool
    reason: str | None = None
    flags: list[str] = field(default_factory=list)


def check_input(text: str, max_chars: int) -> InputCheck:
    if not text or not text.strip():
        return InputCheck(False, "empty")
    if len(text) > max_chars:
        return InputCheck(False, "too_long")
    for rx in _BLOCK_RE:
        if rx.search(text):
            return InputCheck(False, "prompt_injection", [rx.pattern])
    flags = [rx.pattern for rx in _FLAG_RE if rx.search(text)]
    return InputCheck(True, None, flags)


def contains_injection(text: str) -> bool:
    """Used on retrieved chunks (indirect injection). We don't drop the chunk - it may be
    legitimately relevant - but it is flagged and the prompt treats sources as data."""
    return any(rx.search(text) for rx in _BLOCK_RE)


_CITATION_RE = re.compile(r"\[(\d{1,3})\]")


@dataclass(slots=True)
class OutputCheck:
    cited: list[int]
    invalid: list[int]
    grounded: bool
    text: str


def check_output(answer: str, num_sources: int, is_refusal: bool) -> OutputCheck:
    """Validate citations: strip markers that point at sources that don't exist, and mark
    answers without any valid citation as ungrounded (shown with a warning in the UI)."""
    found = [int(m) for m in _CITATION_RE.findall(answer)]
    valid = sorted({n for n in found if 1 <= n <= num_sources})
    invalid = sorted({n for n in found if not 1 <= n <= num_sources})
    text = answer
    for n in invalid:
        text = text.replace(f"[{n}]", "")
    grounded = is_refusal or bool(valid)
    return OutputCheck(cited=valid, invalid=invalid, grounded=grounded, text=text)


# ----------------------------------------------------------------- PII masking
_PII_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("CARD", re.compile(r"\b(?:\d[ -]?){13,16}\b")),
    ("PHONE", re.compile(r"(?<!\w)\+?\d[\d\s().-]{8,}\d\b")),
]


class RegexPiiMasker:
    """Cheap baseline. Presidio (NER-based) is available via PII_MASKING=presidio."""

    def mask(self, text: str) -> str:
        for label, rx in _PII_PATTERNS:
            text = rx.sub(f"<{label}>", text)
        return text


class NoopPiiMasker:
    def mask(self, text: str) -> str:
        return text
