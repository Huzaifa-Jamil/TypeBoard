"""Trie-based whole-word and multi-word phrase matcher.

The matcher deliberately avoids raw substring scanning.  Configured terms are
normalized and tokenized with the same :class:`~expert_system.normalizer.Normalizer`
used for user messages, inserted into a token trie, and matched against whole
token sequences only.  Consequently ``"ass"`` matches the token ``ass`` but
never the harmless word ``class``.

Supported matching behaviour:

* Case-insensitive (handled by normalization).
* Whole-word and whole-phrase matching on token boundaries.
* Multiple simultaneous matches for a message (all evidence is retained).
* Repeated occurrences of the same term are consolidated with an occurrence
  count while retaining the first span.
* Optional per-position token variants (used for elongated characters such as
  ``helll`` -> ``hell``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Iterable, Sequence

from .normalizer import NormalizedText, Normalizer

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .knowledge_base import KnowledgeBase

__all__ = ["TermEntry", "Match", "TrieNode", "Matcher"]


@dataclass(frozen=True)
class TermEntry:
    """A single configured lexicon term and its owning category."""

    term: str
    category_id: str
    normalized_tokens: tuple[str, ...]

    @property
    def normalized_term(self) -> str:
        return " ".join(self.normalized_tokens)

    @property
    def is_phrase(self) -> bool:
        return len(self.normalized_tokens) > 1


@dataclass
class Match:
    """A match of one configured lexicon term in a normalized message."""

    term: str
    category_id: str
    normalized_tokens: tuple[str, ...]
    start: int
    end: int  # exclusive token index
    occurrences: int = 1

    @property
    def normalized_term(self) -> str:
        return " ".join(self.normalized_tokens)

    @property
    def token_length(self) -> int:
        return len(self.normalized_tokens)

    @property
    def is_phrase(self) -> bool:
        return len(self.normalized_tokens) > 1

    def to_dict(self) -> dict[str, object]:
        return {
            "term": self.term,
            "category_id": self.category_id,
            "normalized_term": self.normalized_term,
            "start": self.start,
            "end": self.end,
            "occurrences": self.occurrences,
            "is_phrase": self.is_phrase,
        }


class TrieNode:
    """A node in a token trie; ``entries`` are terms ending at this node."""

    __slots__ = ("children", "entries")

    def __init__(self) -> None:
        self.children: dict[str, "TrieNode"] = {}
        self.entries: list[TermEntry] = []


class Matcher:
    """Whole-word / whole-phrase matcher backed by a hand-built token trie."""

    def __init__(self, normalizer: Normalizer | None = None):
        self.normalizer = normalizer or Normalizer()
        self.root = TrieNode()
        self.entries: list[TermEntry] = []

    # ------------------------------------------------------------------ build
    @classmethod
    def from_knowledge_base(
        cls, knowledge_base: "KnowledgeBase", normalizer: Normalizer | None = None
    ) -> "Matcher":
        normalizer = normalizer or Normalizer(knowledge_base.normalization)
        matcher = cls(normalizer)
        for category in knowledge_base.categories:
            for term in category.terms:
                matcher.add_term(term, category.id)
        return matcher

    def add_term(self, term: str, category_id: str) -> TermEntry | None:
        """Insert a configured term into the trie and return its entry.

        Terms that normalize to no tokens are ignored (and should already have
        been rejected by knowledge-base validation).
        """
        if not isinstance(term, str) or not term.strip():
            return None
        tokens = tuple(self.normalizer.normalize_term(term))
        if not tokens:
            return None
        entry = TermEntry(term=term, category_id=category_id, normalized_tokens=tokens)
        node = self.root
        for token in tokens:
            node = node.children.setdefault(token, TrieNode())
        node.entries.append(entry)
        self.entries.append(entry)
        return entry

    # ------------------------------------------------------------------ match
    def find_matches(
        self,
        tokens: Sequence[str],
        token_variants: Sequence[Sequence[str]] | None = None,
    ) -> list[Match]:
        """Find all configured terms in a sequence of normalized tokens.

        ``tokens`` are the canonical tokens.  ``token_variants`` optionally
        supplies acceptable alternate forms for each position (used by the
        normalizer for collapsed repeated characters).  If omitted, each token
        is matched only in its canonical form.
        """
        if not tokens:
            return []
        if token_variants is None:
            variants: Sequence[Sequence[str]] = [(token,) for token in tokens]
        else:
            variants = token_variants

        n = len(tokens)
        by_key: dict[tuple[str, str], Match] = {}

        for start in range(n):
            current: set[TrieNode] = {self.root}
            for position in range(start, n):
                if not current:
                    break
                forms = variants[position] if position < len(variants) else (tokens[position],)
                nxt: list[TrieNode] = []
                seen_nodes: set[int] = set()
                for node in current:
                    for form in forms:
                        child = node.children.get(form)
                        if child is not None and id(child) not in seen_nodes:
                            seen_nodes.add(id(child))
                            nxt.append(child)
                if not nxt:
                    break
                current = set(nxt)
                end = position + 1
                for node in current:
                    for entry in node.entries:
                        key = (entry.category_id, entry.normalized_term)
                        existing = by_key.get(key)
                        if existing is None:
                            by_key[key] = Match(
                                term=entry.term,
                                category_id=entry.category_id,
                                normalized_tokens=entry.normalized_tokens,
                                start=start,
                                end=end,
                                occurrences=1,
                            )
                        else:
                            existing.occurrences += 1

        matches = list(by_key.values())
        # Deterministic ordering: earliest start, longest match first, then
        # normalized term and category id.
        matches.sort(
            key=lambda m: (
                m.start,
                -(m.end - m.start),
                m.normalized_term,
                m.category_id,
            )
        )
        return matches

    match_tokens = find_matches

    def match_text(self, text: str | NormalizedText) -> list[Match]:
        """Normalize raw text (or accept an existing NormalizedText) and match."""
        normalized = text if isinstance(text, NormalizedText) else self.normalizer.normalize(text)
        return self.find_matches(normalized.tokens, normalized.token_variants)

    # ------------------------------------------------------------------ utils
    @property
    def terms(self) -> list[TermEntry]:
        return list(self.entries)

    def __len__(self) -> int:
        return len(self.entries)

    def __contains__(self, term: str) -> bool:
        tokens = tuple(self.normalizer.normalize_term(term))
        node = self.root
        for token in tokens:
            node = node.children.get(token)
            if node is None:
                return False
        return bool(node.entries)

    def has_any_match(self, text: str) -> bool:
        return bool(self.match_text(text))
