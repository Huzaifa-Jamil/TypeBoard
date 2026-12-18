"""Unit tests for ANN dataset construction and deterministic splitting."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai.dataset import (  # noqa: E402
    Dataset,
    build_examples,
    prepare_datasets,
    prepare_datasets_from_tokenized,
    read_corpus_text,
    split_dataset,
)
from ai.vocabulary import Vocabulary  # noqa: E402


class DatasetTests(unittest.TestCase):
    def setUp(self) -> None:
        self.vocab = Vocabulary(["the", "cat", "sat", "on", "mat", "."])

    def test_build_examples_with_bos_padding_and_nonword_target_filter(self) -> None:
        dataset = build_examples(
            [["the", "cat", "sat", "."]],
            self.vocab,
            context_length=2,
        )
        # IDs: [BOS, the, cat, sat, '.']; final punctuation target is skipped.
        pad, bos = self.vocab.pad_id, self.vocab.bos_id
        the, cat, sat = (self.vocab.id(t) for t in ("the", "cat", "sat"))
        self.assertEqual(dataset.context_length, 2)
        self.assertEqual(len(dataset), 3)
        self.assertEqual(
            dataset.contexts.tolist(),
            [[pad, bos], [bos, the], [the, cat]],
        )
        self.assertEqual(dataset.targets.tolist(), [the, cat, sat])

    def test_build_examples_can_include_punctuation_targets(self) -> None:
        dataset = build_examples(
            [["the", "cat", "sat", "."]],
            self.vocab,
            context_length=2,
            skip_non_word_targets=False,
        )
        self.assertEqual(len(dataset), 4)
        self.assertEqual(dataset.targets[-1], self.vocab.id("."))
        self.assertEqual(
            dataset.contexts[-1].tolist(),
            [self.vocab.id("cat"), self.vocab.id("sat")],
        )

    def test_build_examples_without_bos(self) -> None:
        dataset = build_examples(
            [["the", "cat", "sat"]],
            self.vocab,
            context_length=2,
            add_bos=False,
        )
        pad = self.vocab.pad_id
        the, cat, sat = (self.vocab.id(t) for t in ("the", "cat", "sat"))
        self.assertEqual(dataset.contexts.tolist(), [[pad, the], [the, cat]])
        self.assertEqual(dataset.targets.tolist(), [cat, sat])

    def test_unknown_targets_skipped_by_default(self) -> None:
        vocab = Vocabulary(["the", "cat", "sat"])
        dataset = build_examples(
            [["the", "unicorn", "cat"]],
            vocab,
            context_length=2,
        )
        the, unk, cat = vocab.id("the"), vocab.unk_id, vocab.id("cat")
        self.assertEqual(dataset.targets.tolist(), [the, cat])
        self.assertEqual(
            dataset.contexts.tolist(),
            [[vocab.pad_id, vocab.bos_id], [the, unk]],
        )

    def test_unknown_targets_can_be_kept(self) -> None:
        vocab = Vocabulary(["the", "cat", "sat"])
        dataset = build_examples(
            [["the", "unicorn", "cat"]],
            vocab,
            context_length=2,
            skip_unknown_targets=False,
        )
        self.assertEqual(
            dataset.targets.tolist(),
            [vocab.id("the"), vocab.unk_id, vocab.id("cat")],
        )

    def test_single_word_sentence_yields_bos_example_and_empty_input(self) -> None:
        vocab = Vocabulary(["cat"])
        one_word = build_examples([["cat"]], vocab, context_length=3)
        self.assertEqual(len(one_word), 1)
        self.assertEqual(
            one_word.contexts.tolist(),
            [[vocab.pad_id, vocab.pad_id, vocab.bos_id]],
        )
        self.assertEqual(one_word.targets.tolist(), [vocab.id("cat")])
        empty = build_examples([[]], vocab, context_length=3)
        self.assertEqual(len(empty), 0)
        self.assertEqual(empty.contexts.shape, (0, 3))
        self.assertEqual(empty.targets.shape, (0,))
        none = build_examples([], vocab, context_length=3)
        self.assertEqual(len(none), 0)
        self.assertEqual(none.contexts.shape, (0, 3))

    def test_invalid_configuration_and_inputs(self) -> None:
        with self.assertRaises(ValueError):
            build_examples([["cat", "the"]], self.vocab, 0)
        with self.assertRaises(TypeError):
            build_examples([["cat", "the"]], "not-a-vocab", 2)  # type: ignore[arg-type]

    def test_dataset_shape_validation(self) -> None:
        with self.assertRaises(ValueError):
            Dataset(np.zeros((2, 3), dtype=np.int64), np.zeros(3, dtype=np.int64))
        with self.assertRaises(ValueError):
            Dataset(np.zeros(3, dtype=np.int64), np.zeros(3, dtype=np.int64))
        with self.assertRaises(ValueError):
            Dataset(np.zeros((2, 3), dtype=np.int64), np.zeros((2, 1), dtype=np.int64))

    def test_batches_cover_all_examples_and_shuffle_deterministically(self) -> None:
        dataset = build_examples(
            [["the", "cat", "sat", "on", "the", "mat"]],
            self.vocab,
            context_length=2,
        )
        seen_targets = []
        for batch_contexts, batch_targets in dataset.batches(2):
            self.assertEqual(len(batch_contexts), len(batch_targets))
            self.assertLessEqual(len(batch_targets), 2)
            seen_targets.extend(batch_targets.tolist())
        self.assertEqual(sorted(seen_targets), sorted(dataset.targets.tolist()))

        first = list(dataset.batches(2, shuffle=True, rng=np.random.default_rng(5)))
        second = list(dataset.batches(2, shuffle=True, rng=np.random.default_rng(5)))
        for (c1, t1), (c2, t2) in zip(first, second):
            np.testing.assert_array_equal(c1, c2)
            np.testing.assert_array_equal(t1, t2)
        self.assertEqual(sorted(np.concatenate([t for _, t in first]).tolist()), sorted(seen_targets))

    def test_split_dataset_deterministic_and_disjoint(self) -> None:
        dataset = build_examples(
            [["the", "cat", "sat"], ["the", "cat", "sat"], ["the", "cat", "mat"]],
            self.vocab,
            context_length=2,
        )
        first = split_dataset(dataset, validation_fraction=0.34, seed=11)
        second = split_dataset(dataset, validation_fraction=0.34, seed=11)
        np.testing.assert_array_equal(first.train.contexts, second.train.contexts)
        np.testing.assert_array_equal(first.validation.targets, second.validation.targets)
        self.assertGreater(len(first.validation), 0)
        self.assertEqual(len(first.train) + len(first.validation), len(dataset))
        none = split_dataset(dataset, validation_fraction=0.0, seed=11)
        self.assertEqual(len(none.validation), 0)
        self.assertEqual(len(none.train), len(dataset))
        with self.assertRaises(ValueError):
            split_dataset(dataset, validation_fraction=1.5)

    def test_prepare_datasets_splits_at_sentence_level(self) -> None:
        vocab = Vocabulary(["a", "b", "c", "d", "e", "f", "g", "h"])
        sentences = [["a", "b"], ["c", "d"], ["e", "f"], ["g", "h"]]
        split = prepare_datasets_from_tokenized(
            sentences, vocab, context_length=2, validation_fraction=0.5, seed=7
        )
        # Each 2-token sentence contributes two word targets (first token from
        # the BOS context and second token from the first-token context).
        self.assertEqual(len(split.train), 4)
        self.assertEqual(len(split.validation), 4)
        train_targets = set(split.train.targets.tolist())
        val_targets = set(split.validation.targets.tolist())
        # The target sets must be disjoint because whole sentences were
        # assigned to splits.
        self.assertEqual(len(train_targets), 4)
        self.assertEqual(len(val_targets), 4)
        self.assertTrue(train_targets.isdisjoint(val_targets))
        self.assertEqual(len(train_targets | val_targets), 8)

        again = prepare_datasets_from_tokenized(
            sentences, vocab, context_length=2, validation_fraction=0.5, seed=7
        )
        np.testing.assert_array_equal(split.train.contexts, again.train.contexts)
        np.testing.assert_array_equal(split.validation.contexts, again.validation.contexts)

    def test_prepare_datasets_accepts_raw_text(self) -> None:
        vocab = Vocabulary(["hello", "world", "again", "friend"])
        split = prepare_datasets(
            "Hello world. Again friend.", vocab, context_length=2, validation_fraction=0.5
        )
        # Two sentences, each with two word targets, give four examples total.
        self.assertEqual(len(split.train) + len(split.validation), 4)

    def test_prepare_datasets_empty_input(self) -> None:
        split = prepare_datasets_from_tokenized([], self.vocab, context_length=2)
        self.assertEqual(len(split.train), 0)
        self.assertEqual(len(split.validation), 0)
        self.assertEqual(split.train.contexts.shape, (0, 2))

    def test_read_corpus_text_skips_comments_and_blank_lines(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "corpus.txt"
            path.write_text(
                "# header comment\n\nFirst sentence.\n  # another comment\nSecond sentence.\n",
                encoding="utf-8",
            )
            text = read_corpus_text(path)
            self.assertEqual(text, "First sentence.\nSecond sentence.")
            with self.assertRaises(FileNotFoundError):
                read_corpus_text(Path(temp_dir) / "missing.txt")

    def test_read_corpus_text_reports_bad_utf8(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "bad.txt"
            path.write_bytes(b"\xff\xfe\x00bad")
            with self.assertRaises(ValueError):
                read_corpus_text(path)


if __name__ == "__main__":
    unittest.main()
