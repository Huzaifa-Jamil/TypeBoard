"""Text normalization and tokenization for the TypeBoard expert system.

The normalizer is intentionally transparent and configurable from
``data/knowledge_base.json``.  It implements, in order:

1. Unicode NFKC normalization and case folding.
2. Apostrophe canonicalisation (``you're`` -> ``youre``) so that phrases with
   and without apostrophes tokenize consistently.
3. Whitespace collapsing.
4. An optional, conservative leet-speak character map (``sh1t`` -> ``shit``).
5. Optional collapsing of separator obfuscation inside single-character runs
   (``s.h.i.t`` -> ``shit``).  Only runs of single characters joined by the
   configured separator characters are collapsed, so ordinary words such as
   ``e-mail`` are not merged.
6. Tokenization on Unicode word characters (underscores excluded).
7. Optional collapsing of long repeated-character runs.  The primary token is
   formed by collapsing a run of at least ``collapse_min_run`` equal characters
   to one character (``shiiit`` -> ``shit``).  A secondary variant that collapses
   the same run to two characters is retained for matching so that elongated
   words with an original double letter (``helll`` -> ``hell``) still match.

The normalizer never executes arbitrary code and performs no network or file
I/O.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Mapping

__all__ = [
    "NormalizationConfig",
    "NormalizedText",
    "Normalizer",
    "normalize",
    "normalize_text",
    "normalize_term",
    "tokenize",
]

_APOSTROPHES = "'\u2018\u2019\u02bc\u2032"
_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)
_WHITESPACE_RE = re.compile(r"\s+", re.UNICODE)


@dataclass(frozen=True)
class NormalizationConfig:
    """Configuration for :class:`Normalizer`, loaded from the knowledge base."""

    leet_map: dict[str, str] = field(default_factory=dict)
    collapse_repeated_chars: bool = True
    collapse_min_run: int = 3
    strip_separator_obfuscation: bool = True
    separator_chars: str = ".-_*"

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any] | None) -> "NormalizationConfig":
        """Build and validate a configuration from a JSON-like mapping."""
        if data is None:
            return cls()
        if not isinstance(data, Mapping):
            raise ValueError("normalization must be a JSON object")
        allowed = {
            "leet_map",
            "collapse_repeated_chars",
            "collapse_min_run",
            "strip_separator_obfuscation",
            "separator_chars",
        }
        unknown = sorted(set(data.keys()) - allowed)
        if unknown:
            raise ValueError(
                "unknown normalization setting(s): " + ", ".join(str(k) for k in unknown)
            )

        raw_leet = data.get("leet_map", {})
        if not isinstance(raw_leet, Mapping):
            raise ValueError("normalization.leet_map must be an object")
        leet_map: dict[str, str] = {}
        for key, value in raw_leet.items():
            if not isinstance(key, str) or len(key) != 1:
                raise ValueError(
                    f"normalization.leet_map keys must be single characters (got {key!r})"
                )
            if not isinstance(value, str) or len(value) != 1:
                raise ValueError(
                    "normalization.leet_map values must be single characters "
                    f"(got {value!r} for {key!r})"
                )
            leet_map[key.casefold()] = value.casefold()

        collapse = data.get("collapse_repeated_chars", True)
        if not isinstance(collapse, bool):
            raise ValueError("normalization.collapse_repeated_chars must be true or false")

        min_run = data.get("collapse_min_run", 3)
        if isinstance(min_run, bool) or not isinstance(min_run, int):
            raise ValueError("normalization.collapse_min_run must be an integer")
        if min_run < 2:
            raise ValueError("normalization.collapse_min_run must be at least 2")

        strip_sep = data.get("strip_separator_obfuscation", True)
        if not isinstance(strip_sep, bool):
            raise ValueError(
                "normalization.strip_separator_obfuscation must be true or false"
            )

        sep_chars = data.get("separator_chars", ".-_*")
        if not isinstance(sep_chars, str):
            raise ValueError("normalization.separator_chars must be a string")
        if strip_sep and not sep_chars:
            raise ValueError(
                "normalization.separator_chars cannot be empty when separator "
                "obfuscation stripping is enabled"
            )

        return cls(
            leet_map=leet_map,
            collapse_repeated_chars=collapse,
            collapse_min_run=min_run,
            strip_separator_obfuscation=strip_sep,
            separator_chars=sep_chars,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "leet_map": dict(self.leet_map),
            "collapse_repeated_chars": self.collapse_repeated_chars,
            "collapse_min_run": self.collapse_min_run,
            "strip_separator_obfuscation": self.strip_separator_obfuscation,
            "separator_chars": self.separator_chars,
        }


@dataclass(frozen=True)
class NormalizedText:
    """Original message together with its canonical normalized representation."""

    original: str
    normalized_text: str
    tokens: list[str]
    # One tuple of acceptable token forms per token position.  Most positions
    # contain a single canonical form; tokens with a long repeated run may have
    # a secondary variant (collapse-to-two) for matching elongated words.
    token_variants: list[tuple[str, ...]] = field(default_factory=list)

    @property
    def is_empty(self) -> bool:
        return not self.tokens

    def __str__(self) -> str:  # pragma: no cover - convenience for debugging
        return self.normalized_text


class Normalizer:
    """Configurable, deterministic text normalizer and tokenizer."""

    def __init__(self, config: NormalizationConfig | Mapping[str, Any] | None = None):
        if config is None:
            self.config = NormalizationConfig()
        elif isinstance(config, NormalizationConfig):
            self.config = config
        else:
            self.config = NormalizationConfig.from_mapping(config)

        cfg = self.config
        # str.translate needs a mapping of ordinals to strings; build it from
        # the validated single-character leet map.  Keys are case-folded to
        # match the case-folded text stream.
        self._leet_table = {
            ord(str(k).casefold()[:1]): str(v).casefold() for k, v in cfg.leet_map.items()
        }

        self._separator_re: re.Pattern[str] | None = None
        self._separator_strip_re: re.Pattern[str] | None = None
        if cfg.strip_separator_obfuscation and cfg.separator_chars:
            escaped = "".join(re.escape(ch) for ch in sorted(set(cfg.separator_chars)))
            sep_class = f"[{escaped}]"
            # A run of at least three single word characters separated by the
            # configured separator characters, not embedded in a longer word.
            self._separator_re = re.compile(
                rf"(?<!\w)(?:\w{sep_class}){{2,}}\w(?!\w)", re.UNICODE
            )
            self._separator_strip_re = re.compile(sep_class, re.UNICODE)

        min_run = cfg.collapse_min_run
        self._repeat_re = re.compile(r"(.)\1{" + str(min_run - 1) + r",}", re.DOTALL)

    # ------------------------------------------------------------------ public
    def preprocess_text(self, text: str | None) -> str:
        """Return the canonical pre-tokenization text string."""
        if text is None:
            return ""
        if not isinstance(text, str):
            text = str(text)

        # 1. Unicode compatibility normalization and case folding.
        value = unicodedata.normalize("NFKC", text).casefold()

        # 2. Remove apostrophes so contractions normalize consistently:
        #    "you're" -> "youre", "i'll" -> "ill".
        for apostrophe in _APOSTROPHES:
            value = value.replace(apostrophe, "")

        # 3. Collapse whitespace.
        value = _WHITESPACE_RE.sub(" ", value).strip()

        # 4. Apply the configured leet-speak map conservatively per token so
        #    purely numeric/version/code tokens (e.g. "455", "1.0.0") and
        #    email addresses are not turned into false-positive words.
        if self._leet_table:
            value = re.sub(r"\S+", self._translate_leet_chunk, value)

        # 5. Collapse separator-obfuscated single-character runs.
        if self._separator_re is not None and self._separator_strip_re is not None:
            value = self._separator_re.sub(
                lambda match: self._separator_strip_re.sub("", match.group(0)),
                value,
            )

        return value

    def _translate_leet_chunk(self, match: re.Match[str]) -> str:
        chunk = match.group(0)
        # Skip email-like tokens (e.g. user@domain.com).
        if re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", chunk):
            return chunk
        # Skip purely numeric/version/date/code tokens (e.g. 455, 4-5-5, 1.0.0).
        stripped = re.sub(r"[.\-/:,+%()]+", "", chunk)
        if stripped and stripped.isdigit():
            return chunk
        return chunk.translate(self._leet_table)

    def _raw_tokens(self, text: str | None) -> list[str]:
        value = self.preprocess_text(text)
        return _TOKEN_RE.findall(value)

    def _collapse_to_one(self, token: str) -> str:
        if not self.config.collapse_repeated_chars:
            return token
        return self._repeat_re.sub(r"\1", token)

    def _collapse_to_two(self, token: str) -> str:
        if not self.config.collapse_repeated_chars:
            return token
        return self._repeat_re.sub(r"\1\1", token)

    def token_variants(self, text: str | None) -> list[tuple[str, ...]]:
        """Return per-token acceptable canonical forms for matching."""
        variants: list[tuple[str, ...]] = []
        for raw in self._raw_tokens(text):
            primary = self._collapse_to_one(raw)
            if not primary:
                continue
            forms = [primary]
            secondary = self._collapse_to_two(raw)
            if secondary and secondary != primary:
                forms.append(secondary)
            variants.append(tuple(forms))
        return variants

    def tokenize(self, text: str | None) -> list[str]:
        """Tokenize text into canonical tokens (primary form only)."""
        tokens: list[str] = []
        for raw in self._raw_tokens(text):
            token = self._collapse_to_one(raw)
            if token:
                tokens.append(token)
        return tokens

    def normalize_term(self, term: str | None) -> list[str]:
        """Normalize a configured word or phrase consistently with messages."""
        return self.tokenize(term)

    def normalize(self, text: str | None) -> NormalizedText:
        """Return the full :class:`NormalizedText` representation of ``text``."""
        original = "" if text is None else (text if isinstance(text, str) else str(text))
        variants = self.token_variants(original)
        tokens = [forms[0] for forms in variants]
        return NormalizedText(
            original=original,
            normalized_text=" ".join(tokens),
            tokens=tokens,
            token_variants=variants,
        )

    def normalize_text(self, text: str | None) -> str:
        """Return the normalized text as a single space-joined token string."""
        return self.normalize(text).normalized_text


# ---------------------------------------------------------------------------
# Module-level convenience helpers using a default configuration.
# ---------------------------------------------------------------------------
def normalize(text: str | None, config: NormalizationConfig | Mapping[str, Any] | None = None) -> NormalizedText:
    return Normalizer(config).normalize(text)


def normalize_text(text: str | None, config: NormalizationConfig | Mapping[str, Any] | None = None) -> str:
    return Normalizer(config).normalize_text(text)


def tokenize(text: str | None, config: NormalizationConfig | Mapping[str, Any] | None = None) -> list[str]:
    return Normalizer(config).tokenize(text)


def normalize_term(term: str | None, config: NormalizationConfig | Mapping[str, Any] | None = None) -> list[str]:
    return Normalizer(config).normalize_term(term)
