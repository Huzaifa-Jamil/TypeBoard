"""Facts and safe condition evaluation for the TypeBoard expert system.

The expert system separates *facts* (derived observations about the message)
from *rules* (IF-THEN statements evaluated over those facts) and the final
*decision*.  This module defines the fact store, extracts facts from matcher
results, and implements a small, safe condition evaluator that never uses
Python's ``eval`` or executes arbitrary expressions from JSON.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Iterable, Mapping, Sequence

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .matcher import Match
    from .normalizer import NormalizedText

__all__ = [
    "ACTIONS",
    "ACTION_RANK",
    "SUPPORTED_OPERATORS",
    "SUPPORTED_FACTS",
    "FACT_DESCRIPTIONS",
    "Fact",
    "FactStore",
    "extract_facts",
    "evaluate_condition",
    "evaluate_conditions",
    "describe_condition",
]

ACTIONS: tuple[str, ...] = ("ALLOW", "WARN", "BLOCK")
ACTION_RANK: dict[str, int] = {"ALLOW": 0, "WARN": 1, "BLOCK": 2}

SUPPORTED_OPERATORS: tuple[str, ...] = (
    "contains",
    "not_contains",
    "==",
    "!=",
    ">",
    ">=",
    "<",
    "<=",
    "in",
    "not_in",
)

FACT_DESCRIPTIONS: dict[str, str] = {
    "category_detected": "List of category IDs detected in the message (highest severity first).",
    "categories_detected": "Alias of category_detected.",
    "category_count": "Number of distinct categories detected.",
    "primary_category": "Highest-severity detected category ID, or an empty string.",
    "matched_count": "Number of distinct configured terms/phrases matched.",
    "matched_terms": "Original configured terms/phrases matched in the message.",
    "matched_phrases": "Matched configured terms that contain more than one word.",
    "matched_occurrences": "Total number of occurrences of all matched terms.",
    "severity_detected": "Maximum severity among the detected categories (0 if none).",
    "max_severity": "Alias of severity_detected.",
    "has_match": "True when at least one configured term/phrase was matched.",
}

SUPPORTED_FACTS: tuple[str, ...] = tuple(FACT_DESCRIPTIONS.keys())


@dataclass
class Fact:
    """One extracted fact with provenance for explanation and debugging."""

    name: str
    value: Any
    description: str = ""
    evidence: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "value": self.value,
            "description": self.description,
            "evidence": list(self.evidence),
        }


class FactStore:
    """Ordered collection of extracted facts keyed by fact name."""

    def __init__(self) -> None:
        self._facts: dict[str, Fact] = {}

    def add(
        self,
        name: str,
        value: Any,
        description: str = "",
        evidence: Sequence[str] | None = None,
    ) -> Fact:
        fact = Fact(
            name=name,
            value=value,
            description=description,
            evidence=list(evidence or []),
        )
        self._facts[name] = fact
        return fact

    def setdefault(self, name: str, value: Any, description: str = "") -> Fact:
        if name in self._facts:
            return self._facts[name]
        return self.add(name, value, description)

    def get(self, name: str, default: Any = None) -> Any:
        fact = self._facts.get(name)
        return default if fact is None else fact.value

    def fact(self, name: str) -> Fact | None:
        return self._facts.get(name)

    def __contains__(self, name: object) -> bool:
        return name in self._facts

    def __getitem__(self, name: str) -> Any:
        return self._facts[name].value

    def keys(self) -> list[str]:
        return list(self._facts.keys())

    def values(self) -> list[Any]:
        return [fact.value for fact in self._facts.values()]

    def items(self) -> list[tuple[str, Any]]:
        return [(name, fact.value) for name, fact in self._facts.items()]

    def facts(self) -> list[Fact]:
        return list(self._facts.values())

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable ``name -> value`` mapping."""
        return {name: fact.value for name, fact in self._facts.items()}

    def to_dict(self) -> dict[str, Any]:
        return self.as_dict()

    def details(self) -> list[dict[str, Any]]:
        return [fact.to_dict() for fact in self._facts.values()]

    def __len__(self) -> int:
        return len(self._facts)


def _category_severity(category: Any) -> int:
    return int(getattr(category, "severity", 0))


def _category_id(category: Any) -> str:
    return str(getattr(category, "id", ""))


def extract_facts(
    matches: Sequence["Match"],
    knowledge_base: Any,
    normalized: "NormalizedText | None" = None,
) -> FactStore:
    """Derive the expert-system facts from matcher results.

    Parameters
    ----------
    matches:
        Matches returned by :class:`~expert_system.matcher.Matcher`.
    knowledge_base:
        Loaded knowledge base providing category metadata and ordering.
    normalized:
        Optional normalized message (used only for provenance/evidence text).
    """
    categories = list(getattr(knowledge_base, "categories", []))
    category_by_id = {_category_id(c): c for c in categories}
    category_order = {_category_id(c): i for i, c in enumerate(categories)}

    # Unique evidence preserving matcher order.
    matched_terms: list[str] = []
    matched_phrases: list[str] = []
    seen_terms: set[str] = set()
    category_evidence: dict[str, list[str]] = {}
    for match in matches:
        if match.term not in seen_terms:
            seen_terms.add(match.term)
            matched_terms.append(match.term)
            if match.is_phrase:
                matched_phrases.append(match.term)
        category_evidence.setdefault(match.category_id, []).append(match.term)

    detected_categories = list(category_evidence.keys())
    detected_categories.sort(
        key=lambda cid: (
            -_category_severity(category_by_id.get(cid)),
            category_order.get(cid, 10**9),
            cid,
        )
    )
    severity = max(
        (_category_severity(category_by_id.get(cid)) for cid in detected_categories),
        default=0,
    )
    occurrences = sum(int(getattr(match, "occurrences", 1)) for match in matches)

    store = FactStore()
    store.add(
        "matched_count",
        len(matched_terms),
        FACT_DESCRIPTIONS["matched_count"],
        matched_terms,
    )
    store.add(
        "matched_terms",
        list(matched_terms),
        FACT_DESCRIPTIONS["matched_terms"],
        matched_terms,
    )
    store.add(
        "matched_phrases",
        list(matched_phrases),
        FACT_DESCRIPTIONS["matched_phrases"],
        matched_phrases,
    )
    store.add(
        "matched_occurrences",
        occurrences,
        FACT_DESCRIPTIONS["matched_occurrences"],
        matched_terms,
    )
    store.add(
        "has_match",
        bool(matches),
        FACT_DESCRIPTIONS["has_match"],
        matched_terms,
    )
    store.add(
        "category_detected",
        detected_categories,
        FACT_DESCRIPTIONS["category_detected"],
        [category_by_id[cid].label if cid in category_by_id else cid for cid in detected_categories],
    )
    store.add(
        "categories_detected",
        list(detected_categories),
        FACT_DESCRIPTIONS["categories_detected"],
        [category_by_id[cid].label if cid in category_by_id else cid for cid in detected_categories],
    )
    store.add(
        "category_count",
        len(detected_categories),
        FACT_DESCRIPTIONS["category_count"],
    )
    store.add(
        "primary_category",
        detected_categories[0] if detected_categories else "",
        FACT_DESCRIPTIONS["primary_category"],
    )
    store.add(
        "severity_detected",
        severity,
        FACT_DESCRIPTIONS["severity_detected"],
    )
    store.add(
        "max_severity",
        severity,
        FACT_DESCRIPTIONS["max_severity"],
    )
    return store


# ---------------------------------------------------------------------------
# Safe condition evaluation
# ---------------------------------------------------------------------------
def _condition_field(condition: Any, key: str, default: Any = None) -> Any:
    if isinstance(condition, Mapping):
        return condition.get(key, default)
    return getattr(condition, key, default)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _normalized_equal(left: Any, right: Any) -> bool:
    if _is_number(left) and _is_number(right):
        return float(left) == float(right)
    if isinstance(left, str) and isinstance(right, str):
        return left.casefold() == right.casefold()
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    return left == right


def _collection_contains(container: Any, item: Any) -> bool:
    if isinstance(container, Mapping):
        if item in container:
            return True
        item_cf = item.casefold() if isinstance(item, str) else item
        return any(
            isinstance(key, str) and isinstance(item_cf, str) and key.casefold() == item_cf
            for key in container.keys()
        )
    if isinstance(container, (list, tuple, set, frozenset)):
        for element in container:
            if _normalized_equal(element, item):
                return True
        return False
    if isinstance(container, str):
        if not isinstance(item, str):
            item = str(item)
        return item.casefold() in container.casefold()
    return False


def _fact_value(facts: FactStore | Mapping[str, Any], name: str) -> tuple[bool, Any]:
    if isinstance(facts, FactStore):
        if name not in facts:
            return False, None
        return True, facts.get(name)
    if isinstance(facts, Mapping):
        if name not in facts:
            return False, None
        return True, facts[name]
    raise TypeError("facts must be a FactStore or mapping")


def evaluate_condition(condition: Any, facts: FactStore | Mapping[str, Any]) -> bool:
    """Safely evaluate one condition against a fact store.

    Unknown facts, unsupported operators, and type mismatches evaluate to
    ``False`` instead of raising, so a rule can never crash message analysis.
    """
    fact_name = _condition_field(condition, "fact")
    operator = _condition_field(condition, "operator")
    expected = _condition_field(condition, "value")

    if not isinstance(fact_name, str) or not isinstance(operator, str):
        return False
    exists, actual = _fact_value(facts, fact_name)
    if not exists:
        return False

    try:
        if operator == "contains":
            return _collection_contains(actual, expected)
        if operator == "not_contains":
            return not _collection_contains(actual, expected)
        if operator == "==":
            return _normalized_equal(actual, expected)
        if operator == "!=":
            return not _normalized_equal(actual, expected)
        if operator in (">", ">=", "<", "<="):
            if not (_is_number(actual) and _is_number(expected)):
                return False
            left_num, right_num = float(actual), float(expected)
            if operator == ">":
                return left_num > right_num
            if operator == ">=":
                return left_num >= right_num
            if operator == "<":
                return left_num < right_num
            return left_num <= right_num
        if operator == "in":
            return _collection_contains(expected, actual)
        if operator == "not_in":
            return not _collection_contains(expected, actual)
    except (TypeError, ValueError):
        return False
    return False


def evaluate_conditions(
    conditions: Iterable[Any], facts: FactStore | Mapping[str, Any]
) -> bool:
    """Return True when every condition holds (logical AND)."""
    conditions = list(conditions)
    if not conditions:
        return False
    return all(evaluate_condition(condition, facts) for condition in conditions)


def describe_condition(condition: Any) -> str:
    """Return a compact human-readable IF condition string."""
    fact = _condition_field(condition, "fact", "?")
    operator = _condition_field(condition, "operator", "?")
    value = _condition_field(condition, "value", None)
    if isinstance(value, str):
        rendered = f"'{value}'"
    else:
        rendered = repr(value)
    return f"{fact} {operator} {rendered}"
