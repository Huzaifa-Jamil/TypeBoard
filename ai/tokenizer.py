"""Deterministic text normalization and tokenization for the TypeBoard ANN.

This tokenizer is implemented from scratch for the semester project.  It does
not use NLTK, spaCy, or a pre-trained tokenizer.

Pipeline
--------
1. Unicode NFKC compatibility normalization.
2. Case folding (``casefold``), including curly apostrophe canonicalization.
3. Whitespace normalization.
4. Tokenization that keeps words with internal apostrophes together
   (``don't``), keeps individual punctuation marks as their own tokens, and
   ignores underscores.

Special tokens (``<PAD>``, ``<UNK>``, ``<BOS>``) are never produced by
tokenizing ordinary text; they are reserved by the vocabulary.
"""

from __future__ import annotations

import re
import unicodedata

__all__ = [
    "PAD_TOKEN",
    "UNK_TOKEN",
    "BOS_TOKEN",
    "SPECIAL_TOKENS",
    "Tokenizer",
    "DEFAULT_TOKENIZER",
    "normalize_text",
    "tokenize",
    "tokenize_sentences",
    "split_sentences",
    "is_special_token",
    "is_word_token",
]

PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"
BOS_TOKEN = "<BOS>"
SPECIAL_TOKENS: tuple[str, ...] = (PAD_TOKEN, UNK_TOKEN, BOS_TOKEN)

_APOSTROPHES = "'\u2018\u2019\u02bc\u2032"
_WHITESPACE_RE = re.compile(r"\s+", re.UNICODE)
# A word is one or more Unicode word characters (underscore excluded), with
# optional internal apostrophes.  Punctuation is emitted as separate tokens.
_WORD_OR_PUNCT_RE = re.compile(
    r"[^\W_]+(?:['\u2019][^\W_]+)*|[^\w\s]",
    re.UNICODE,
)
_WORD_RE = re.compile(r"[^\W_]+(?:['\u2019][^\W_]+)*", re.UNICODE)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+", re.UNICODE)


def _canonical_apostrophes(text: str) -> str:
    for apostrophe in _APOSTROPHES:
        text = text.replace(apostrophe, "'")
    return text


def normalize_text(text: str | None) -> str:
    """Return NFKC-normalized, case-folded, whitespace-normalized text."""
    if text is None:
        return ""
    if not isinstance(text, str):
        text = str(text)
    value = unicodedata.normalize("NFKC", text).casefold()
    value = _canonical_apostrophes(value)
    return _WHITESPACE_RE.sub(" ", value).strip()


def tokenize(text: str | None) -> list[str]:
    """Tokenize text into words and individual punctuation tokens."""
    normalized = normalize_text(text)
    if not normalized:
        return []
    return _WORD_OR_PUNCT_RE.findall(normalized)


def split_sentences(text: str | None) -> list[str]:
    """Split text into sentences on newlines and sentence-ending punctuation.

    Lines whose first non-space character is ``#`` are treated as comments and
    skipped (used by the bundled corpus header).  Empty fragments are removed.
    """
    if text is None:
        return []
    if not isinstance(text, str):
        text = str(text)

    sentences: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        for fragment in _SENTENCE_SPLIT_RE.split(line):
            fragment = fragment.strip()
            if fragment:
                sentences.append(fragment)
    return sentences


def tokenize_sentences(text: str | None) -> list[list[str]]:
    """Return one token list per non-empty sentence."""
    result: list[list[str]] = []
    for sentence in split_sentences(text):
        tokens = tokenize(sentence)
        if tokens:
            result.append(tokens)
    return result


def is_special_token(token: str) -> bool:
    return token in SPECIAL_TOKENS


def is_word_token(token: str) -> bool:
    """True for ordinary word tokens (not special tokens or punctuation)."""
    return bool(token) and token not in SPECIAL_TOKENS and _WORD_RE.fullmatch(token) is not None


class Tokenizer:
    """Reusable tokenizer object with convenience methods."""

    special_tokens: tuple[str, ...] = SPECIAL_TOKENS

    def normalize(self, text: str | None) -> str:
        return normalize_text(text)

    def tokenize(self, text: str | None) -> list[str]:
        return tokenize(text)

    __call__ = tokenize

    def split_sentences(self, text: str | None) -> list[str]:
        return split_sentences(text)

    def tokenize_sentences(self, text: str | None) -> list[list[str]]:
        return tokenize_sentences(text)

    def is_special(self, token: str) -> bool:
        return is_special_token(token)

    def is_word(self, token: str) -> bool:
        return is_word_token(token)


DEFAULT_TOKENIZER = Tokenizer()
