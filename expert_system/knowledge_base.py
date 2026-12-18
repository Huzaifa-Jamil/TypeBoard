"""Knowledge-base loading, validation, and representation.

The knowledge base is the single source of truth for the abusive-language
expert system.  It is loaded from a human-editable JSON file, validated at
startup (and after reloads), and exposed as immutable dataclasses.  Malformed
files raise :class:`KnowledgeBaseError` with a clear, path-specific message so
the GUI can display a helpful error instead of crashing.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

from .facts import (
    ACTIONS,
    SUPPORTED_FACTS,
    SUPPORTED_OPERATORS,
    describe_condition,
)
from .normalizer import NormalizationConfig, Normalizer

__all__ = [
    "KnowledgeBaseError",
    "Condition",
    "Category",
    "Rule",
    "KnowledgeBase",
    "load_knowledge_base",
]

SUPPORTED_SCHEMA_VERSIONS = (1,)


class KnowledgeBaseError(ValueError):
    """Raised when a knowledge-base file is missing, malformed, or invalid."""


@dataclass(frozen=True)
class Condition:
    """A single IF-condition evaluated against extracted facts."""

    fact: str
    operator: str
    value: Any

    def to_dict(self) -> dict[str, Any]:
        return {"fact": self.fact, "operator": self.operator, "value": self.value}

    def describe(self) -> str:
        return describe_condition(self)


@dataclass(frozen=True)
class Category:
    """An abusive-language category with its lexicon terms."""

    id: str
    label: str
    description: str
    severity: int
    default_action: str
    terms: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "label": self.label,
            "description": self.description,
            "severity": self.severity,
            "default_action": self.default_action,
            "terms": list(self.terms),
        }


@dataclass(frozen=True)
class Rule:
    """An explicit IF-THEN rule with deterministic priority."""

    id: str
    name: str
    priority: int
    conditions: tuple[Condition, ...]
    action: str
    explanation: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "priority": self.priority,
            "conditions": [condition.to_dict() for condition in self.conditions],
            "action": self.action,
            "explanation": self.explanation,
        }

    def condition_text(self) -> str:
        return " AND ".join(condition.describe() for condition in self.conditions)

    def rule_text(self) -> str:
        return f"IF {self.condition_text()} THEN {self.action}"


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_scalar_condition_value(value: Any) -> bool:
    return isinstance(value, (str, int, float, bool))


class KnowledgeBase:
    """Validated, immutable view of ``data/knowledge_base.json``."""

    def __init__(
        self,
        *,
        schema_version: int,
        name: str,
        description: str,
        normalization: NormalizationConfig,
        categories: Iterable[Category],
        rules: Iterable[Rule],
        source_path: Path | None = None,
        raw: dict[str, Any] | None = None,
    ) -> None:
        self.schema_version = schema_version
        self.name = name
        self.description = description
        self.normalization = normalization
        self.categories: tuple[Category, ...] = tuple(categories)
        self.rules: tuple[Rule, ...] = tuple(rules)
        self.source_path = Path(source_path) if source_path is not None else None
        self.raw: dict[str, Any] = copy.deepcopy(raw) if raw is not None else self.to_dict()

        self._categories_by_id = {category.id: category for category in self.categories}
        self._rules_by_id = {rule.id: rule for rule in self.rules}

    # ------------------------------------------------------------------ load
    @classmethod
    def load(cls, path: str | Path) -> "KnowledgeBase":
        """Load and validate a knowledge base from a UTF-8 JSON file."""
        source = Path(path)
        try:
            text = source.read_text(encoding="utf-8")
        except FileNotFoundError as exc:
            raise KnowledgeBaseError(f"Knowledge base file not found: {source}") from exc
        except UnicodeDecodeError as exc:
            raise KnowledgeBaseError(
                f"Knowledge base file is not valid UTF-8: {source} ({exc})"
            ) from exc
        except OSError as exc:
            raise KnowledgeBaseError(
                f"Could not read knowledge base file '{source}': {exc}"
            ) from exc

        def _reject_non_finite(constant: str) -> Any:
            raise KnowledgeBaseError(
                f"Invalid non-finite JSON constant {constant!r} in knowledge base '{source}'"
            )

        try:
            data = json.loads(text, parse_constant=_reject_non_finite)
        except json.JSONDecodeError as exc:
            raise KnowledgeBaseError(
                f"Invalid JSON in knowledge base '{source}' at line {exc.lineno}, "
                f"column {exc.colno}: {exc.msg}"
            ) from exc

        return cls.from_dict(data, source=source)

    @classmethod
    def from_dict(
        cls, data: Any, source: str | Path = "<memory>"
    ) -> "KnowledgeBase":
        """Validate a decoded JSON object and construct a knowledge base."""
        where = f"knowledge base '{source}'"
        if not isinstance(data, Mapping):
            raise KnowledgeBaseError(f"{where}: root must be a JSON object")

        # ---- schema/version/header ----
        if "schema_version" not in data:
            raise KnowledgeBaseError(f"{where}: missing required field 'schema_version'")
        schema_version = data["schema_version"]
        if not _is_int(schema_version):
            raise KnowledgeBaseError(
                f"{where}: schema_version must be an integer (got {schema_version!r})"
            )
        if schema_version not in SUPPORTED_SCHEMA_VERSIONS:
            supported = ", ".join(str(v) for v in SUPPORTED_SCHEMA_VERSIONS)
            raise KnowledgeBaseError(
                f"{where}: unsupported schema_version {schema_version}; "
                f"supported version(s): {supported}"
            )

        name = data.get("name", "TypeBoard Knowledge Base")
        if not isinstance(name, str) or not name.strip():
            raise KnowledgeBaseError(f"{where}: 'name' must be a non-empty string")
        description = data.get("description", "")
        if not isinstance(description, str):
            raise KnowledgeBaseError(f"{where}: 'description' must be a string")

        # ---- normalization configuration ----
        try:
            normalization = NormalizationConfig.from_mapping(data.get("normalization"))
        except ValueError as exc:
            raise KnowledgeBaseError(f"{where}: {exc}") from exc
        normalizer = Normalizer(normalization)

        # ---- categories ----
        raw_categories = data.get("categories")
        if raw_categories is None:
            raise KnowledgeBaseError(f"{where}: missing required field 'categories'")
        if not isinstance(raw_categories, list):
            raise KnowledgeBaseError(f"{where}: 'categories' must be a list")
        if not raw_categories:
            raise KnowledgeBaseError(f"{where}: 'categories' must contain at least one category")

        categories: list[Category] = []
        seen_category_ids: set[str] = set()
        seen_terms: dict[str, tuple[str, str]] = {}  # normalized term -> (category id, original term)

        for index, raw_category in enumerate(raw_categories):
            cwhere = f"categories[{index}]"
            if not isinstance(raw_category, Mapping):
                raise KnowledgeBaseError(f"{where}: {cwhere} must be an object")

            category_id = raw_category.get("id")
            if not isinstance(category_id, str) or not category_id.strip():
                raise KnowledgeBaseError(
                    f"{where}: {cwhere}.id must be a non-empty string"
                )
            category_id = category_id.strip()
            if category_id in seen_category_ids:
                raise KnowledgeBaseError(
                    f"{where}: duplicate category id '{category_id}'"
                )
            seen_category_ids.add(category_id)

            label = raw_category.get("label")
            if not isinstance(label, str) or not label.strip():
                raise KnowledgeBaseError(
                    f"{where}: {cwhere}.label must be a non-empty string"
                )
            label = label.strip()

            cat_description = raw_category.get("description", "")
            if not isinstance(cat_description, str):
                raise KnowledgeBaseError(
                    f"{where}: {cwhere}.description must be a string"
                )

            severity = raw_category.get("severity")
            if not _is_int(severity) or not (1 <= severity <= 5):
                raise KnowledgeBaseError(
                    f"{where}: {cwhere}.severity must be an integer between 1 and 5 "
                    f"(got {severity!r})"
                )

            default_action = raw_category.get("default_action")
            if not isinstance(default_action, str) or default_action not in ACTIONS:
                raise KnowledgeBaseError(
                    f"{where}: {cwhere}.default_action must be one of "
                    f"{', '.join(ACTIONS)} (got {default_action!r})"
                )

            raw_terms = raw_category.get("terms")
            if not isinstance(raw_terms, list):
                raise KnowledgeBaseError(
                    f"{where}: {cwhere}.terms must be a list of strings"
                )
            terms: list[str] = []
            for term_index, raw_term in enumerate(raw_terms):
                twhere = f"{cwhere}.terms[{term_index}]"
                if not isinstance(raw_term, str) or not raw_term.strip():
                    raise KnowledgeBaseError(
                        f"{where}: {twhere} must be a non-empty string"
                    )
                term = raw_term.strip()
                tokens = normalizer.normalize_term(term)
                if not tokens:
                    raise KnowledgeBaseError(
                        f"{where}: {twhere} ({term!r}) normalizes to an empty term"
                    )
                normalized = " ".join(tokens)
                if normalized in seen_terms:
                    other_category, other_term = seen_terms[normalized]
                    raise KnowledgeBaseError(
                        f"{where}: duplicate lexicon term '{term}' in category "
                        f"'{category_id}' normalizes to '{normalized}', which is "
                        f"already configured as '{other_term}' in category "
                        f"'{other_category}'"
                    )
                seen_terms[normalized] = (category_id, term)
                terms.append(term)

            categories.append(
                Category(
                    id=category_id,
                    label=label,
                    description=cat_description,
                    severity=severity,
                    default_action=default_action,
                    terms=tuple(terms),
                )
            )

        # ---- rules ----
        raw_rules = data.get("rules")
        if raw_rules is None:
            raise KnowledgeBaseError(f"{where}: missing required field 'rules'")
        if not isinstance(raw_rules, list):
            raise KnowledgeBaseError(f"{where}: 'rules' must be a list")
        if not raw_rules:
            raise KnowledgeBaseError(f"{where}: 'rules' must contain at least one rule")

        rules: list[Rule] = []
        seen_rule_ids: set[str] = set()
        category_ids = [category.id for category in categories]

        for index, raw_rule in enumerate(raw_rules):
            rwhere = f"rules[{index}]"
            if not isinstance(raw_rule, Mapping):
                raise KnowledgeBaseError(f"{where}: {rwhere} must be an object")

            rule_id = raw_rule.get("id")
            if not isinstance(rule_id, str) or not rule_id.strip():
                raise KnowledgeBaseError(
                    f"{where}: {rwhere}.id must be a non-empty string"
                )
            rule_id = rule_id.strip()
            if rule_id in seen_rule_ids:
                raise KnowledgeBaseError(f"{where}: duplicate rule id '{rule_id}'")
            seen_rule_ids.add(rule_id)

            rule_name = raw_rule.get("name")
            if not isinstance(rule_name, str) or not rule_name.strip():
                raise KnowledgeBaseError(
                    f"{where}: {rwhere}.name must be a non-empty string"
                )
            rule_name = rule_name.strip()

            priority = raw_rule.get("priority")
            if not _is_int(priority):
                raise KnowledgeBaseError(
                    f"{where}: {rwhere}.priority must be an integer (got {priority!r})"
                )

            action = raw_rule.get("action")
            if not isinstance(action, str) or action not in ACTIONS:
                raise KnowledgeBaseError(
                    f"{where}: {rwhere}.action must be one of {', '.join(ACTIONS)} "
                    f"(got {action!r})"
                )

            explanation = raw_rule.get("explanation")
            if not isinstance(explanation, str) or not explanation.strip():
                raise KnowledgeBaseError(
                    f"{where}: {rwhere}.explanation must be a non-empty string"
                )
            explanation = explanation.strip()

            raw_conditions = raw_rule.get("conditions")
            if not isinstance(raw_conditions, list) or not raw_conditions:
                raise KnowledgeBaseError(
                    f"{where}: {rwhere}.conditions must be a non-empty list"
                )
            conditions: list[Condition] = []
            for cond_index, raw_condition in enumerate(raw_conditions):
                cond_where = f"{rwhere}.conditions[{cond_index}]"
                if not isinstance(raw_condition, Mapping):
                    raise KnowledgeBaseError(
                        f"{where}: {cond_where} must be an object"
                    )
                fact = raw_condition.get("fact")
                if not isinstance(fact, str) or fact not in SUPPORTED_FACTS:
                    raise KnowledgeBaseError(
                        f"{where}: {cond_where}.fact must be one of "
                        f"{', '.join(SUPPORTED_FACTS)} (got {fact!r})"
                    )
                operator = raw_condition.get("operator")
                if not isinstance(operator, str) or operator not in SUPPORTED_OPERATORS:
                    raise KnowledgeBaseError(
                        f"{where}: {cond_where}.operator must be one of "
                        f"{', '.join(SUPPORTED_OPERATORS)} (got {operator!r})"
                    )
                if "value" not in raw_condition:
                    raise KnowledgeBaseError(
                        f"{where}: {cond_where} is missing required field 'value'"
                    )
                value = raw_condition["value"]

                if operator in (">", ">=", "<", "<="):
                    if isinstance(value, bool) or not isinstance(value, (int, float)):
                        raise KnowledgeBaseError(
                            f"{where}: {cond_where}.value must be numeric for "
                            f"operator '{operator}' (got {value!r})"
                        )
                elif operator in ("in", "not_in"):
                    if not isinstance(value, list):
                        raise KnowledgeBaseError(
                            f"{where}: {cond_where}.value must be a list "
                            f"for operator '{operator}'"
                        )
                    if not all(_is_scalar_condition_value(item) for item in value):
                        raise KnowledgeBaseError(
                            f"{where}: {cond_where}.value list must contain "
                            "only strings, numbers, or booleans"
                        )
                elif not _is_scalar_condition_value(value):
                    raise KnowledgeBaseError(
                        f"{where}: {cond_where}.value must be a string, number, "
                        "or boolean"
                    )

                if fact in ("category_detected", "categories_detected") and operator in (
                    "contains",
                    "not_contains",
                ):
                    if not isinstance(value, str) or value not in category_ids:
                        raise KnowledgeBaseError(
                            f"{where}: {cond_where} references unknown category "
                            f"{value!r}; known categories: {', '.join(category_ids)}"
                        )

                conditions.append(Condition(fact=fact, operator=operator, value=value))

            rules.append(
                Rule(
                    id=rule_id,
                    name=rule_name,
                    priority=priority,
                    conditions=tuple(conditions),
                    action=action,
                    explanation=explanation,
                )
            )

        return cls(
            schema_version=schema_version,
            name=name.strip(),
            description=description,
            normalization=normalization,
            categories=categories,
            rules=rules,
            source_path=Path(source) if source != "<memory>" else None,
            raw=dict(data),
        )

    # ------------------------------------------------------------------ access
    @property
    def category_ids(self) -> list[str]:
        return [category.id for category in self.categories]

    @property
    def rule_ids(self) -> list[str]:
        return [rule.id for rule in self.rules]

    def get_category(self, category_id: str) -> Category | None:
        return self._categories_by_id.get(category_id)

    def category(self, category_id: str) -> Category:
        try:
            return self._categories_by_id[category_id]
        except KeyError as exc:
            raise KeyError(f"Unknown category id: {category_id!r}") from exc

    def get_rule(self, rule_id: str) -> Rule | None:
        return self._rules_by_id.get(rule_id)

    def rule(self, rule_id: str) -> Rule:
        try:
            return self._rules_by_id[rule_id]
        except KeyError as exc:
            raise KeyError(f"Unknown rule id: {rule_id!r}") from exc

    @property
    def terms(self) -> list[tuple[str, str]]:
        """Return ``(term, category_id)`` pairs in category/file order."""
        pairs: list[tuple[str, str]] = []
        for category in self.categories:
            for term in category.terms:
                pairs.append((term, category.id))
        return pairs

    @property
    def term_count(self) -> int:
        return sum(len(category.terms) for category in self.categories)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "name": self.name,
            "description": self.description,
            "normalization": self.normalization.to_dict(),
            "categories": [category.to_dict() for category in self.categories],
            "rules": [rule.to_dict() for rule in self.rules],
        }

    def reload(self) -> "KnowledgeBase":
        """Reload and re-validate this knowledge base from its source file."""
        if self.source_path is None:
            raise KnowledgeBaseError("This knowledge base has no source file to reload")
        fresh = KnowledgeBase.load(self.source_path)
        self.schema_version = fresh.schema_version
        self.name = fresh.name
        self.description = fresh.description
        self.normalization = fresh.normalization
        self.categories = fresh.categories
        self.rules = fresh.rules
        self.raw = fresh.raw
        self._categories_by_id = fresh._categories_by_id
        self._rules_by_id = fresh._rules_by_id
        return self

    # ----------------------------------------------------------- builder hooks
    def build_normalizer(self) -> Normalizer:
        return Normalizer(self.normalization)

    def build_matcher(self):
        from .matcher import Matcher

        return Matcher.from_knowledge_base(self)

    def build_graph(self):
        from .knowledge_graph import build_knowledge_graph

        return build_knowledge_graph(self)

    def build_engine(
        self,
        warn_min_severity: int = 1,
        block_min_severity: int = 4,
    ):
        from .inference_engine import InferenceEngine

        return InferenceEngine(
            self,
            warn_min_severity=warn_min_severity,
            block_min_severity=block_min_severity,
        )

    def analyze_message(
        self,
        message: str,
        warn_min_severity: int = 1,
        block_min_severity: int = 4,
    ):
        return self.build_engine(
            warn_min_severity=warn_min_severity,
            block_min_severity=block_min_severity,
        ).analyze_message(message)

    # ------------------------------------------------------------------ dunder
    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"KnowledgeBase(name={self.name!r}, categories={len(self.categories)}, "
            f"rules={len(self.rules)}, terms={self.term_count})"
        )


def load_knowledge_base(path: str | Path) -> KnowledgeBase:
    """Convenience wrapper around :meth:`KnowledgeBase.load`."""
    return KnowledgeBase.load(path)
