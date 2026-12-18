"""Result object returned by the expert-system inference engine."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Optional

__all__ = ["ModerationResult", "redact_term"]


def redact_term(term: str) -> str:
    """Conservatively mask a matched term for display (``shit`` -> ``s***``)."""
    if not isinstance(term, str):
        return ""
    masked_words: list[str] = []
    for word in term.split():
        if len(word) <= 1:
            masked_words.append("*" if word else "")
        else:
            masked_words.append(word[0] + "*" * (len(word) - 1))
    return " ".join(masked_words)


@dataclass
class ModerationResult:
    """Outcome of analyzing one message with the expert system.

    Core fields
    -----------
    decision:
        ``ALLOW``, ``WARN``, or ``BLOCK``.
    category:
        Primary category ID (highest-severity / winning category) or ``None``.
    severity:
        Highest severity (1-5) among detected categories, or 0 when no term
        matched.
    matched_terms / matched_phrases:
        All configured lexicon matches (original terms) and the subset that
        are multi-word phrases.
    fired_rule_ids:
        All rule IDs whose IF-conditions were satisfied, highest priority first.
    explanation:
        Human-readable reason for the final decision.
    reasoning_path:
        Ordered graph node IDs linking input/normalization, evidence, rule,
        inference, and the final decision node.
    """

    decision: str = "ALLOW"
    category: Optional[str] = None
    severity: int = 0
    matched_terms: list[str] = field(default_factory=list)
    matched_phrases: list[str] = field(default_factory=list)
    fired_rule_ids: list[str] = field(default_factory=list)
    explanation: str = ""
    reasoning_path: list[str] = field(default_factory=list)

    # ---- richer, UI-friendly detail (optional for callers) ----
    category_label: str = ""
    categories: list[str] = field(default_factory=list)
    rule_id: Optional[str] = None
    rule_name: str = ""
    rule_decision: str = "ALLOW"
    policy_decision: str = "ALLOW"
    normalized_text: str = ""
    normalized_tokens: list[str] = field(default_factory=list)
    matches: list[dict[str, Any]] = field(default_factory=list)
    facts: dict[str, Any] = field(default_factory=dict)
    fact_details: list[dict[str, Any]] = field(default_factory=list)
    fired_rules: list[dict[str, Any]] = field(default_factory=list)
    reasoning_trace: list[str] = field(default_factory=list)
    original_message: str = ""
    warn_min_severity: int = 1
    block_min_severity: int = 4

    # ------------------------------------------------------------------ props
    @property
    def blocked(self) -> bool:
        return self.decision == "BLOCK"

    @property
    def warned(self) -> bool:
        return self.decision == "WARN"

    @property
    def allowed(self) -> bool:
        return self.decision == "ALLOW"

    @property
    def category_id(self) -> Optional[str]:
        return self.category

    @property
    def primary_match(self) -> Optional[dict[str, Any]]:
        """Return the highest-priority match dictionary, if any."""
        if not self.matches:
            return None
        if self.category is not None:
            for match in self.matches:
                if match.get("category_id") == self.category:
                    return match
        return self.matches[0]

    @property
    def matched_term(self) -> Optional[str]:
        match = self.primary_match
        if match is not None:
            return str(match.get("term", ""))
        return self.matched_terms[0] if self.matched_terms else None

    @property
    def matched_phrase(self) -> Optional[str]:
        """Primary displayed phrase: matched phrase if present, else term."""
        if self.matched_phrases:
            return self.matched_phrases[0]
        match = self.primary_match
        if match is not None and match.get("is_phrase"):
            return str(match.get("term", ""))
        return self.matched_term

    @property
    def primary_rule_id(self) -> Optional[str]:
        return self.rule_id

    @property
    def redacted_terms(self) -> list[str]:
        return [redact_term(term) for term in self.matched_terms]

    @property
    def redacted_matched_term(self) -> Optional[str]:
        term = self.matched_term
        return redact_term(term) if term is not None else None

    @property
    def reasoning_text(self) -> str:
        if self.reasoning_trace:
            return " \u2192 ".join(self.reasoning_trace)
        return " \u2192 ".join(self.reasoning_path)

    @property
    def summary(self) -> str:
        if self.decision == "ALLOW":
            return "ALLOW: no configured abusive term or phrase was detected."
        category = self.category_label or self.category or "unknown category"
        phrase = self.matched_term or "matched content"
        rule = self.rule_id or "no rule"
        return f"{self.decision}: {category} (severity {self.severity}) - '{phrase}' via {rule}."

    # ------------------------------------------------------------------ export
    def to_dict(self) -> dict[str, Any]:
        return {
            "decision": self.decision,
            "category": self.category,
            "category_label": self.category_label,
            "categories": list(self.categories),
            "severity": self.severity,
            "matched_terms": list(self.matched_terms),
            "matched_phrases": list(self.matched_phrases),
            "redacted_terms": self.redacted_terms,
            "fired_rule_ids": list(self.fired_rule_ids),
            "fired_rules": copy.deepcopy(self.fired_rules),
            "rule_id": self.rule_id,
            "rule_name": self.rule_name,
            "rule_decision": self.rule_decision,
            "policy_decision": self.policy_decision,
            "explanation": self.explanation,
            "reasoning_path": list(self.reasoning_path),
            "reasoning_trace": list(self.reasoning_trace),
            "normalized_text": self.normalized_text,
            "normalized_tokens": list(self.normalized_tokens),
            "matches": copy.deepcopy(self.matches),
            "facts": copy.deepcopy(self.facts),
            "fact_details": copy.deepcopy(self.fact_details),
            "original_message": self.original_message,
            "warn_min_severity": self.warn_min_severity,
            "block_min_severity": self.block_min_severity,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ModerationResult":
        allowed = {f for f in cls.__dataclass_fields__}
        filtered = {key: copy.deepcopy(value) for key, value in data.items() if key in allowed}
        return cls(**filtered)

    def __str__(self) -> str:  # pragma: no cover - convenience
        return self.summary
