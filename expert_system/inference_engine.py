"""Rule-based inference engine for abusive-language detection.

Pipeline for each message (all implemented locally, no ML or network):

1. **Input** – keep the original message for display.
2. **Normalization** – produce canonical tokens via :class:`Normalizer`.
3. **Matching** – find configured terms/phrases with the trie :class:`Matcher`.
4. **Fact extraction** – derive facts (matched terms, categories, severity...).
5. **Rule evaluation** – safely evaluate every rule's IF-conditions.
6. **Conflict resolution** – select the highest-priority substantive rule.  A
   general ALLOW rule can never override a rule with WARN/BLOCK action.
7. **Severity policy** – compute a threshold-based outcome from
   ``warn_min_severity`` / ``block_min_severity`` and take the more protective
   of the rule outcome and policy outcome (never downgrading a KB BLOCK).
8. **Decision & explanation** – build a :class:`ModerationResult` including the
   ordered reasoning path (graph node IDs) and a human-readable explanation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .facts import (
    ACTION_RANK,
    FactStore,
    evaluate_conditions,
    extract_facts,
)
from .knowledge_base import KnowledgeBase, Rule
from .knowledge_graph import (
    NODE_INFERENCE,
    NODE_INPUT,
    NODE_NORMALIZATION,
    category_node_id,
    decision_node_id,
    rule_node_id,
    term_node_id,
)
from .matcher import Match, Matcher
from .normalizer import NormalizedText, Normalizer
from .result import ModerationResult

__all__ = [
    "InferenceEngine",
    "ModerationEngine",
    "default_knowledge_base_path",
    "load_default_knowledge_base",
    "analyze_message",
    "analyze",
]


def default_knowledge_base_path() -> Path:
    """Return the bundled default knowledge-base path relative to the project."""
    return Path(__file__).resolve().parent.parent / "data" / "knowledge_base.json"


def load_default_knowledge_base() -> KnowledgeBase:
    return KnowledgeBase.load(default_knowledge_base_path())


def _validate_thresholds(warn_min_severity: Any, block_min_severity: Any) -> tuple[int, int]:
    def as_severity(name: str, value: Any) -> int:
        if isinstance(value, bool):
            raise ValueError(f"{name} must be an integer between 1 and 5")
        try:
            number = int(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be an integer between 1 and 5") from exc
        if isinstance(value, float) and not float(value).is_integer():
            raise ValueError(f"{name} must be an integer between 1 and 5")
        if not (1 <= number <= 5):
            raise ValueError(f"{name} must be between 1 and 5 (got {value!r})")
        return number

    warn = as_severity("warn_min_severity", warn_min_severity)
    block = as_severity("block_min_severity", block_min_severity)
    if warn > block:
        raise ValueError("warn_min_severity cannot be greater than block_min_severity")
    return warn, block


class InferenceEngine:
    """Deterministic forward-chaining-style rule evaluator for messages."""

    def __init__(
        self,
        knowledge_base: KnowledgeBase,
        warn_min_severity: int = 1,
        block_min_severity: int = 4,
    ) -> None:
        if not isinstance(knowledge_base, KnowledgeBase):
            raise TypeError("knowledge_base must be a KnowledgeBase instance")
        self.warn_min_severity, self.block_min_severity = _validate_thresholds(
            warn_min_severity, block_min_severity
        )
        self._set_knowledge_base(knowledge_base)

    # ------------------------------------------------------------------ setup
    def _set_knowledge_base(self, knowledge_base: KnowledgeBase) -> None:
        self.knowledge_base = knowledge_base
        self.normalizer: Normalizer = Normalizer(knowledge_base.normalization)
        self.matcher: Matcher = Matcher.from_knowledge_base(knowledge_base, self.normalizer)

    def set_policy(self, warn_min_severity: int, block_min_severity: int) -> None:
        """Update moderation severity thresholds after validation."""
        self.warn_min_severity, self.block_min_severity = _validate_thresholds(
            warn_min_severity, block_min_severity
        )

    def reload_knowledge_base(self, knowledge_base: KnowledgeBase | None = None) -> None:
        """Rebuild normalizer and matcher after a knowledge-base reload/edit."""
        if knowledge_base is not None:
            if not isinstance(knowledge_base, KnowledgeBase):
                raise TypeError("knowledge_base must be a KnowledgeBase instance")
            self._set_knowledge_base(knowledge_base)
        else:
            self.knowledge_base.reload()
            self._set_knowledge_base(self.knowledge_base)

    # ------------------------------------------------------------------ helper
    @staticmethod
    def _rule_category_refs(rule: Rule) -> list[str]:
        refs: list[str] = []
        for condition in rule.conditions:
            if (
                condition.fact in ("category_detected", "categories_detected")
                and condition.operator == "contains"
                and isinstance(condition.value, str)
                and condition.value not in refs
            ):
                refs.append(condition.value)
        return refs

    def _select_rules(
        self, fired_rules: list[Rule]
    ) -> tuple[Rule | None, list[Rule]]:
        ordered = sorted(
            fired_rules,
            key=lambda rule: (
                -rule.priority,
                -ACTION_RANK.get(rule.action, 0),
                rule.id,
            ),
        )
        # A general ALLOW rule must never override a specific WARN/BLOCK rule.
        substantive = [rule for rule in ordered if rule.action != "ALLOW"]
        if substantive:
            return substantive[0], ordered
        allow_rules = [rule for rule in ordered if rule.action == "ALLOW"]
        return (allow_rules[0] if allow_rules else None), ordered

    def _policy_decision(
        self,
        severity: int,
        warn_min_severity: int | None = None,
        block_min_severity: int | None = None,
    ) -> str:
        warn = self.warn_min_severity if warn_min_severity is None else warn_min_severity
        block = self.block_min_severity if block_min_severity is None else block_min_severity
        if severity >= block:
            return "BLOCK"
        if severity >= warn and severity > 0:
            return "WARN"
        return "ALLOW"

    # ----------------------------------------------------------------- analyze
    def analyze_message(
        self,
        message: str,
        *,
        warn_min_severity: int | None = None,
        block_min_severity: int | None = None,
    ) -> ModerationResult:
        """Analyze one message and return a complete :class:`ModerationResult`.

        Optional ``warn_min_severity`` / ``block_min_severity`` override the
        engine policy for this call only.
        """
        warn = self.warn_min_severity
        block = self.block_min_severity
        if warn_min_severity is not None or block_min_severity is not None:
            warn, block = _validate_thresholds(
                self.warn_min_severity if warn_min_severity is None else warn_min_severity,
                self.block_min_severity if block_min_severity is None else block_min_severity,
            )

        if message is None:
            message_text = ""
        elif isinstance(message, str):
            message_text = message
        else:
            message_text = str(message)

        # 1-3. Normalize, match, extract facts.
        normalized: NormalizedText = self.normalizer.normalize(message_text)
        matches: list[Match] = self.matcher.find_matches(
            normalized.tokens, normalized.token_variants
        )
        facts: FactStore = extract_facts(matches, self.knowledge_base, normalized)

        # 4-5. Evaluate every rule's conditions; collect all fired rules.
        fired: list[Rule] = [
            rule
            for rule in self.knowledge_base.rules
            if evaluate_conditions(rule.conditions, facts)
        ]
        winner, fired_ordered = self._select_rules(fired)
        rule_decision = winner.action if winner is not None else "ALLOW"

        detected_categories: list[str] = list(facts.get("category_detected", []))
        severity = int(facts.get("severity_detected", 0) or 0)
        policy_decision = self._policy_decision(severity, warn, block)

        # 6. Final decision: rule outcome, escalated (never downgraded) by policy.
        final_decision = rule_decision
        if ACTION_RANK[policy_decision] > ACTION_RANK[final_decision]:
            final_decision = policy_decision

        # ---- primary evidence selection ----
        detected_set = set(detected_categories)
        primary_category: str | None = None
        if winner is not None and winner.action != "ALLOW":
            winner_refs = [
                ref for ref in self._rule_category_refs(winner) if ref in detected_set
            ]
            candidate_categories = winner_refs or detected_categories
        else:
            candidate_categories = detected_categories
        if candidate_categories:
            primary_category = candidate_categories[0]

        primary_match: Match | None = None
        if primary_category is not None:
            category_matches = [m for m in matches if m.category_id == primary_category]
            if category_matches:
                primary_match = sorted(
                    category_matches,
                    key=lambda m: (-m.token_length, m.start, m.normalized_term),
                )[0]
        elif matches:
            primary_match = sorted(
                matches, key=lambda m: (-m.token_length, m.start, m.normalized_term)
            )[0]

        primary_category_obj = (
            self.knowledge_base.get_category(primary_category)
            if primary_category is not None
            else None
        )
        category_label = primary_category_obj.label if primary_category_obj else ""

        # ---- ordered evidence lists (primary evidence first) ----
        ordered_matches: list[Match] = []
        if primary_match is not None:
            ordered_matches.append(primary_match)
        for match in matches:
            if match is not primary_match:
                ordered_matches.append(match)

        matched_terms: list[str] = []
        for match in ordered_matches:
            if match.term not in matched_terms:
                matched_terms.append(match.term)
        matched_phrases: list[str] = []
        for match in ordered_matches:
            if match.is_phrase and match.term not in matched_phrases:
                matched_phrases.append(match.term)

        # ---- explanation ----
        if winner is not None:
            base_explanation = winner.explanation
        else:
            base_explanation = (
                "No configured IF-THEN rule matched this message, so the "
                "default ALLOW outcome applies."
            )
        explanation_parts = [base_explanation]
        if ordered_matches:
            evidence_bits: list[str] = []
            for match in ordered_matches:
                category = self.knowledge_base.get_category(match.category_id)
                label = category.label if category else match.category_id
                sev = category.severity if category else 0
                evidence_bits.append(
                    f"'{match.term}' ({label}, severity {sev})"
                )
            explanation_parts.append(
                "Matched configured evidence: " + "; ".join(evidence_bits) + "."
            )
        if ACTION_RANK[final_decision] > ACTION_RANK[rule_decision]:
            explanation_parts.append(
                f"Severity policy thresholds (warn >= {warn}, block >= {block}) "
                f"escalated the rule outcome from {rule_decision} to {final_decision}."
            )
        explanation = " ".join(explanation_parts)

        # ---- reasoning path (must be valid graph node IDs/edges) ----
        path: list[str] = [NODE_INPUT, NODE_NORMALIZATION]
        if primary_match is not None and primary_category is not None and winner is not None:
            winner_refs = self._rule_category_refs(winner)
            if primary_category in winner_refs:
                path.append(term_node_id(primary_match.normalized_tokens))
                path.append(category_node_id(primary_category))
                path.append(rule_node_id(winner.id))
            else:
                # Winner rule has no linking category condition (e.g. R900).
                path.append(rule_node_id(winner.id))
        elif winner is not None:
            # Category-less rule such as the default allow rule.
            path.append(rule_node_id(winner.id))
        else:
            # No rule fired: still produce a valid path through the graph.
            path.append(NODE_INFERENCE)
        if path[-1] != NODE_INFERENCE:
            path.append(NODE_INFERENCE)
        path.append(decision_node_id(final_decision))

        # Mirror the path with human-readable labels for the UI.
        reasoning_trace: list[str] = []
        for node_id in path:
            if node_id == NODE_INPUT:
                reasoning_trace.append("Input Message")
            elif node_id == NODE_NORMALIZATION:
                reasoning_trace.append("Normalization")
            elif node_id == NODE_INFERENCE:
                reasoning_trace.append("Inference")
            elif node_id.startswith("term:"):
                reasoning_trace.append(
                    f"Matched '{primary_match.term if primary_match else node_id[5:]}'"
                )
            elif node_id.startswith("category:"):
                reasoning_trace.append(category_label or node_id.split(":", 1)[1])
            elif node_id.startswith("rule:"):
                if winner is not None:
                    reasoning_trace.append(f"{winner.id} ({winner.name})")
                else:
                    reasoning_trace.append(node_id)
            elif node_id.startswith("decision:"):
                reasoning_trace.append(final_decision)
            else:  # pragma: no cover - defensive fallback
                reasoning_trace.append(node_id)

        # ---- serialized rule/match details ----
        fired_rule_details: list[dict[str, Any]] = []
        for rule in fired_ordered:
            fired_rule_details.append(
                {
                    "id": rule.id,
                    "name": rule.name,
                    "priority": rule.priority,
                    "action": rule.action,
                    "explanation": rule.explanation,
                    "condition_text": rule.condition_text(),
                    "rule_text": rule.rule_text(),
                    "conditions": [c.to_dict() for c in rule.conditions],
                    "selected": winner is not None and rule.id == winner.id,
                }
            )

        return ModerationResult(
            decision=final_decision,
            category=primary_category,
            severity=severity,
            matched_terms=matched_terms,
            matched_phrases=matched_phrases,
            fired_rule_ids=[rule.id for rule in fired_ordered],
            explanation=explanation,
            reasoning_path=path,
            category_label=category_label,
            categories=detected_categories,
            rule_id=winner.id if winner is not None else None,
            rule_name=winner.name if winner is not None else "",
            rule_decision=rule_decision,
            policy_decision=policy_decision,
            normalized_text=normalized.normalized_text,
            normalized_tokens=list(normalized.tokens),
            matches=[match.to_dict() for match in ordered_matches],
            facts=facts.as_dict(),
            fact_details=facts.details(),
            fired_rules=fired_rule_details,
            reasoning_trace=reasoning_trace,
            original_message=message_text,
            warn_min_severity=warn,
            block_min_severity=block,
        )

    # Convenience alias
    analyze = analyze_message


def analyze_message(
    message: str,
    knowledge_base: KnowledgeBase | str | Path | None = None,
    *,
    warn_min_severity: int | None = None,
    block_min_severity: int | None = None,
    engine: InferenceEngine | None = None,
) -> ModerationResult:
    """Module-level convenience API: ``analyze_message(message) -> ModerationResult``.

    If ``engine`` is provided it is used directly (preserving its configured
    thresholds unless ``warn_min_severity`` / ``block_min_severity`` are
    explicitly passed).  Otherwise ``knowledge_base`` may be a
    :class:`KnowledgeBase` or a file path; when omitted the bundled
    ``data/knowledge_base.json`` is loaded.
    """
    if engine is not None:
        return engine.analyze_message(
            message,
            warn_min_severity=warn_min_severity,
            block_min_severity=block_min_severity,
        )
    if knowledge_base is None:
        kb = load_default_knowledge_base()
    elif isinstance(knowledge_base, KnowledgeBase):
        kb = knowledge_base
    else:
        kb = KnowledgeBase.load(knowledge_base)
    engine = InferenceEngine(
        kb,
        warn_min_severity=1 if warn_min_severity is None else warn_min_severity,
        block_min_severity=4 if block_min_severity is None else block_min_severity,
    )
    return engine.analyze_message(message)


# Friendly aliases for callers that prefer these names.
ModerationEngine = InferenceEngine
analyze = analyze_message
