"""Dataset construction for the next-word prediction ANN.

Each training example is a fixed-length context of token IDs and one target
next-token ID.  Short contexts are left-padded with ``<PAD>``.  The special
``<BOS>`` token is prepended to each sentence so the model can learn how
sentences begin.

Train/validation splitting is done at the **sentence level** whenever possible
to reduce leakage from overlapping context windows of the same sentence.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, Sequence

import numpy as np

from .tokenizer import Tokenizer, is_word_token
from .vocabulary import Vocabulary

__all__ = [
    "Dataset",
    "DatasetSplit",
    "build_examples",
    "make_examples",
    "split_dataset",
    "prepare_datasets",
    "prepare_datasets_from_tokenized",
    "read_corpus_text",
]


@dataclass
class Dataset:
    """Context/target arrays for next-token prediction."""

    contexts: np.ndarray
    targets: np.ndarray

    def __post_init__(self) -> None:
        self.contexts = np.asarray(self.contexts, dtype=np.int64)
        self.targets = np.asarray(self.targets, dtype=np.int64)
        if self.contexts.ndim != 2:
            raise ValueError(
                f"contexts must have shape (examples, context_length); got {self.contexts.shape}"
            )
        if self.targets.ndim != 1:
            raise ValueError(f"targets must have shape (examples,); got {self.targets.shape}")
        if len(self.contexts) != len(self.targets):
            raise ValueError(
                f"contexts and targets length mismatch: {len(self.contexts)} vs {len(self.targets)}"
            )

    @property
    def context_length(self) -> int:
        return int(self.contexts.shape[1])

    def __len__(self) -> int:
        return int(self.contexts.shape[0])

    def subset(self, indices: Sequence[int] | np.ndarray) -> "Dataset":
        indices = np.asarray(indices, dtype=np.int64)
        return Dataset(self.contexts[indices], self.targets[indices])

    def batches(
        self,
        batch_size: int,
        shuffle: bool = False,
        rng: np.random.Generator | random.Random | None = None,
    ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """Yield mini-batches, optionally shuffled deterministically."""
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        n = len(self)
        if n == 0:
            return
        if shuffle:
            if rng is None:
                rng = np.random.default_rng(0)
            if isinstance(rng, np.random.Generator):
                order = rng.permutation(n)
            else:
                order = list(range(n))
                rng.shuffle(order)
                order = np.asarray(order, dtype=np.int64)
        else:
            order = np.arange(n)
        for start in range(0, n, batch_size):
            idx = order[start : start + batch_size]
            yield self.contexts[idx], self.targets[idx]


@dataclass
class DatasetSplit:
    """Train and validation datasets produced by a deterministic split."""

    train: Dataset
    validation: Dataset

    @property
    def val(self) -> Dataset:
        return self.validation


def _normalize_sentence(sentence: Sequence[str] | str, tokenizer: Tokenizer) -> list[str]:
    if isinstance(sentence, str):
        return tokenizer.tokenize(sentence)
    return list(sentence)


def build_examples(
    token_sequences: Iterable[Sequence[str] | str],
    vocabulary: Vocabulary,
    context_length: int,
    add_bos: bool = True,
    skip_unknown_targets: bool = True,
    skip_non_word_targets: bool = True,
    tokenizer: Tokenizer | None = None,
) -> Dataset:
    """Build context/target examples from tokenized (or raw) sentences.

    For every position after the first token, the preceding ``context_length``
    IDs form the context and the current token is the target.  Contexts are
    left-padded with ``<PAD>`` when the sentence is shorter than the context
    window.  Targets that map to ``<UNK>`` are skipped by default because
    predicting the unknown token is not useful for next-word suggestions.
    Punctuation tokens remain in the context but are skipped as targets by
    default so the model is trained to predict words.
    """
    if isinstance(context_length, bool) or not isinstance(context_length, int) or context_length < 1:
        raise ValueError("context_length must be a positive integer")
    if not isinstance(vocabulary, Vocabulary):
        raise TypeError("vocabulary must be a Vocabulary instance")
    tokenizer = tokenizer or Tokenizer()

    pad_id = vocabulary.pad_id
    contexts: list[list[int]] = []
    targets: list[int] = []

    for raw_sentence in token_sequences:
        tokens = _normalize_sentence(raw_sentence, tokenizer)
        if not tokens:
            continue
        ids = vocabulary.encode(tokens, add_bos=add_bos)
        if len(ids) <= 1:
            continue
        for target_index in range(1, len(ids)):
            target = ids[target_index]
            if skip_unknown_targets and target == vocabulary.unk_id:
                continue
            if target in (vocabulary.pad_id, vocabulary.bos_id):
                continue
            token_offset = 1 if add_bos else 0
            target_token = tokens[target_index - token_offset]
            if skip_non_word_targets and not is_word_token(target_token):
                continue
            start = max(0, target_index - context_length)
            context = ids[start:target_index]
            if len(context) < context_length:
                context = [pad_id] * (context_length - len(context)) + context
            contexts.append(context)
            targets.append(target)

    if contexts:
        context_array = np.asarray(contexts, dtype=np.int64)
    else:
        context_array = np.zeros((0, context_length), dtype=np.int64)
    target_array = np.asarray(targets, dtype=np.int64)
    return Dataset(context_array, target_array)


make_examples = build_examples


def split_dataset(
    dataset: Dataset,
    validation_fraction: float = 0.1,
    seed: int = 42,
) -> DatasetSplit:
    """Split examples deterministically (fallback when sentence splitting is impractical)."""
    if not (0.0 <= float(validation_fraction) <= 1.0):
        raise ValueError("validation_fraction must be between 0 and 1")
    n = len(dataset)
    if n == 0:
        return DatasetSplit(dataset, dataset)
    if n == 1 or validation_fraction == 0.0:
        return DatasetSplit(dataset, Dataset(dataset.contexts[:0], dataset.targets[:0]))

    val_count = int(round(n * float(validation_fraction)))
    val_count = max(1, min(val_count, n - 1))
    order = list(range(n))
    random.Random(seed).shuffle(order)
    val_indices = sorted(order[:val_count])
    train_indices = sorted(order[val_count:])
    return DatasetSplit(dataset.subset(train_indices), dataset.subset(val_indices))


def prepare_datasets_from_tokenized(
    sentences: Sequence[Sequence[str]],
    vocabulary: Vocabulary,
    context_length: int,
    validation_fraction: float = 0.1,
    seed: int = 42,
    add_bos: bool = True,
    skip_unknown_targets: bool = True,
    skip_non_word_targets: bool = True,
) -> DatasetSplit:
    """Split tokenized sentences, then build examples to avoid window leakage."""
    if isinstance(context_length, bool) or not isinstance(context_length, int) or context_length < 1:
        raise ValueError("context_length must be a positive integer")
    if not (0.0 <= float(validation_fraction) <= 1.0):
        raise ValueError("validation_fraction must be between 0 and 1")

    sentences = [list(sentence) for sentence in sentences if sentence]
    if not sentences:
        empty = Dataset(np.zeros((0, context_length), dtype=np.int64), np.zeros(0, dtype=np.int64))
        return DatasetSplit(empty, empty)

    if len(sentences) >= 2 and validation_fraction > 0.0:
        order = list(range(len(sentences)))
        random.Random(seed).shuffle(order)
        val_count = int(round(len(sentences) * float(validation_fraction)))
        val_count = max(1, min(val_count, len(sentences) - 1))
        val_set = set(order[:val_count])
        train_sentences = [s for i, s in enumerate(sentences) if i not in val_set]
        val_sentences = [s for i, s in enumerate(sentences) if i in val_set]

        # Keep exact duplicate sentences out of validation when unique
        # validation sentences exist, matching Trainer._split_tokenized_sentences.
        train_keys = {tuple(s) for s in train_sentences}
        duplicates = [s for s in val_sentences if tuple(s) in train_keys]
        unique_val = [s for s in val_sentences if tuple(s) not in train_keys]
        if unique_val:
            train_sentences.extend(duplicates)
            val_sentences = unique_val
        train = build_examples(
            train_sentences,
            vocabulary,
            context_length,
            add_bos=add_bos,
            skip_unknown_targets=skip_unknown_targets,
            skip_non_word_targets=skip_non_word_targets,
        )
        validation = build_examples(
            val_sentences,
            vocabulary,
            context_length,
            add_bos=add_bos,
            skip_unknown_targets=skip_unknown_targets,
            skip_non_word_targets=skip_non_word_targets,
        )
        if len(train) > 0 and (len(validation) > 0 or validation_fraction == 0.0):
            return DatasetSplit(train, validation)

    # Very small corpus or all validation targets unknown: fall back to an
    # example-level split so the pipeline still works.
    all_examples = build_examples(
        sentences,
        vocabulary,
        context_length,
        add_bos=add_bos,
        skip_unknown_targets=skip_unknown_targets,
        skip_non_word_targets=skip_non_word_targets,
    )
    return split_dataset(all_examples, validation_fraction, seed)


def prepare_datasets(
    text: str | Sequence[Sequence[str]],
    vocabulary: Vocabulary,
    context_length: int,
    validation_fraction: float = 0.1,
    seed: int = 42,
    tokenizer: Tokenizer | None = None,
) -> DatasetSplit:
    """Prepare datasets from raw corpus text or already-tokenized sentences."""
    tokenizer = tokenizer or Tokenizer()
    if isinstance(text, str):
        sentences = tokenizer.tokenize_sentences(text)
    else:
        sentences = [list(sentence) for sentence in text]
    return prepare_datasets_from_tokenized(
        sentences,
        vocabulary,
        context_length,
        validation_fraction=validation_fraction,
        seed=seed,
    )


def read_corpus_text(path: str | Path) -> str:
    """Read a UTF-8 corpus, preserving newlines and skipping comment-only lines."""
    source = Path(path)
    try:
        text = source.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Corpus file not found: {source}") from exc
    except UnicodeDecodeError as exc:
        raise ValueError(f"Corpus file is not valid UTF-8: {source}") from exc
    lines = [line for line in text.splitlines() if line.strip() and not line.lstrip().startswith("#")]
    return "\n".join(lines)
