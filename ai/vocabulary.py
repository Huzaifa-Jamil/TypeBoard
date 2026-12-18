"""Vocabulary construction and token-ID conversion.

Special tokens are always reserved at fixed IDs:

======  =========  ====
Token   Meaning    ID
======  =========  ====
<PAD>   padding    0
<UNK>   unknown    1
<BOS>   begin      2
======  =========  ====

Ordinary tokens are appended deterministically: descending frequency, then
ascending token text for ties.  This avoids relying on dictionary/set
iteration order, which can vary between processes.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from .tokenizer import (
    BOS_TOKEN,
    PAD_TOKEN,
    SPECIAL_TOKENS,
    UNK_TOKEN,
    Tokenizer,
    is_word_token,
)

__all__ = ["Vocabulary", "Vocab"]


class Vocabulary:
    """Bidirectional token <-> integer-ID mapping with reserved special tokens."""

    def __init__(
        self,
        tokens: Iterable[str],
        counts: Mapping[str, int] | None = None,
        special_tokens: Sequence[str] = SPECIAL_TOKENS,
    ) -> None:
        if not isinstance(tokens, Iterable):
            raise TypeError("tokens must be an iterable of strings")
        specials = list(special_tokens)
        if len(set(specials)) != len(specials):
            raise ValueError("special_tokens must be unique")
        for special in specials:
            if not isinstance(special, str) or not special:
                raise ValueError("special tokens must be non-empty strings")

        ordinary: list[str] = []
        seen: set[str] = set()
        for token in tokens:
            if not isinstance(token, str) or not token:
                raise ValueError(f"vocabulary tokens must be non-empty strings (got {token!r})")
            if token in seen:
                continue
            seen.add(token)
            if token not in specials:
                ordinary.append(token)

        self.special_tokens: tuple[str, ...] = tuple(specials)
        self.itos: list[str] = specials + ordinary
        self.stoi: dict[str, int] = {token: index for index, token in enumerate(self.itos)}
        self.counts: dict[str, int] = {}
        if counts is not None:
            if not isinstance(counts, Mapping):
                raise TypeError("counts must be a mapping of token -> integer count")
            for token, count in counts.items():
                if token in self.stoi:
                    self.counts[token] = int(count)

        self.pad_id = self.stoi[PAD_TOKEN]
        self.unk_id = self.stoi[UNK_TOKEN]
        self.bos_id = self.stoi[BOS_TOKEN]
        self.special_ids: frozenset[int] = frozenset(self.stoi[t] for t in self.special_tokens)

    # ------------------------------------------------------------------ build
    @classmethod
    def from_counts(
        cls,
        counts: Mapping[str, int],
        min_frequency: int = 1,
        max_size: int | None = None,
        special_tokens: Sequence[str] = SPECIAL_TOKENS,
    ) -> "Vocabulary":
        """Build a deterministic vocabulary from token frequencies."""
        if not isinstance(counts, Mapping):
            raise TypeError("counts must be a mapping of token -> integer count")
        if isinstance(min_frequency, bool) or not isinstance(min_frequency, int):
            raise ValueError("min_frequency must be an integer")
        if min_frequency < 1:
            raise ValueError("min_frequency must be at least 1")
        if max_size is not None:
            if isinstance(max_size, bool) or not isinstance(max_size, int) or max_size < 1:
                raise ValueError("max_size must be a positive integer or None")
            if max_size < len(special_tokens):
                raise ValueError("max_size cannot be smaller than the number of special tokens")

        cleaned: list[tuple[str, int]] = []
        for token, count in counts.items():
            if not isinstance(token, str) or not token:
                raise ValueError(f"invalid vocabulary token: {token!r}")
            if token in special_tokens:
                continue
            if isinstance(count, bool) or not isinstance(count, int):
                raise ValueError(f"count for {token!r} must be an integer")
            if count >= min_frequency:
                cleaned.append((token, count))

        cleaned.sort(key=lambda item: (-item[1], item[0]))
        if max_size is not None:
            cleaned = cleaned[: max_size - len(special_tokens)]

        tokens = [token for token, _ in cleaned]
        selected_counts = {token: count for token, count in cleaned}
        return cls(tokens, counts=selected_counts, special_tokens=special_tokens)

    @classmethod
    def from_tokens(
        cls,
        tokens: Iterable[str],
        min_frequency: int = 1,
        max_size: int | None = None,
        special_tokens: Sequence[str] = SPECIAL_TOKENS,
    ) -> "Vocabulary":
        return cls.from_counts(
            Counter(tokens),
            min_frequency=min_frequency,
            max_size=max_size,
            special_tokens=special_tokens,
        )

    @classmethod
    def from_texts(
        cls,
        texts: Iterable[str],
        tokenizer: Tokenizer | None = None,
        min_frequency: int = 1,
        max_size: int | None = None,
        special_tokens: Sequence[str] = SPECIAL_TOKENS,
    ) -> "Vocabulary":
        tokenizer = tokenizer or Tokenizer()
        counter: Counter[str] = Counter()
        for text in texts:
            counter.update(tokenizer.tokenize(text))
        return cls.from_counts(
            counter,
            min_frequency=min_frequency,
            max_size=max_size,
            special_tokens=special_tokens,
        )

    @classmethod
    def from_list(
        cls,
        tokens: Sequence[str],
        counts: Mapping[str, int] | None = None,
        special_tokens: Sequence[str] = SPECIAL_TOKENS,
    ) -> "Vocabulary":
        """Rebuild a vocabulary from saved metadata (validates duplicates)."""
        if len(set(tokens)) != len(tokens):
            raise ValueError("saved vocabulary contains duplicate tokens")
        return cls(tokens, counts=counts, special_tokens=special_tokens)

    # ----------------------------------------------------------------- lookup
    def id(self, token: str) -> int:
        return self.stoi.get(token, self.unk_id)

    def token(self, token_id: int) -> str:
        try:
            index = int(token_id)
            if index < 0:
                raise IndexError
            return self.itos[index]
        except (IndexError, ValueError, TypeError) as exc:
            raise IndexError(f"Vocabulary ID out of range: {token_id!r}") from exc

    def token_or_unk(self, token_id: int) -> str:
        try:
            index = int(token_id)
            if index < 0:
                return UNK_TOKEN
            return self.itos[index]
        except (IndexError, ValueError, TypeError):
            return UNK_TOKEN

    def encode(
        self,
        tokens: Iterable[str],
        add_bos: bool = False,
        allow_special: bool = True,
    ) -> list[int]:
        """Convert tokens to IDs, mapping unknown tokens to ``<UNK>``."""
        ids: list[int] = []
        if add_bos:
            ids.append(self.bos_id)
        for token in tokens:
            if not isinstance(token, str):
                raise TypeError(f"token must be a string (got {token!r})")
            if token in self.special_tokens:
                if allow_special:
                    ids.append(self.stoi[token])
                else:
                    ids.append(self.unk_id)
            else:
                ids.append(self.stoi.get(token, self.unk_id))
        return ids

    def decode(self, ids: Iterable[int], skip_special: bool = True) -> list[str]:
        result: list[str] = []
        for token_id in ids:
            token = self.token(token_id)
            if skip_special and token in self.special_tokens:
                continue
            result.append(token)
        return result

    def decode_text(self, ids: Iterable[int], skip_special: bool = True) -> str:
        return " ".join(self.decode(ids, skip_special=skip_special))

    def is_special_id(self, token_id: int) -> bool:
        return int(token_id) in self.special_ids

    # ------------------------------------------------------------------ props
    @property
    def word_tokens(self) -> list[str]:
        """Ordinary word tokens (no special tokens, no punctuation)."""
        return [token for token in self.itos if is_word_token(token)]

    @property
    def word_ids(self) -> list[int]:
        return [self.stoi[token] for token in self.word_tokens]

    @property
    def vocabulary_size(self) -> int:
        return len(self.itos)

    def to_list(self) -> list[str]:
        return list(self.itos)

    def to_dict(self) -> dict[str, Any]:
        return {
            "tokens": list(self.itos),
            "counts": dict(self.counts),
            "special_tokens": list(self.special_tokens),
        }

    def __len__(self) -> int:
        return len(self.itos)

    def __contains__(self, token: object) -> bool:
        return token in self.stoi

    def __iter__(self):
        return iter(self.itos)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"Vocabulary(size={len(self)}, special_tokens={self.special_tokens!r})"


# Friendly alias used by some callers.
Vocab = Vocabulary
