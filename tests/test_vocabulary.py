"""Unit tests for the TypeBoard ANN vocabulary."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai.tokenizer import BOS_TOKEN, PAD_TOKEN, UNK_TOKEN  # noqa: E402
from ai.vocabulary import Vocabulary  # noqa: E402


class VocabularyTests(unittest.TestCase):
    def test_special_tokens_are_reserved_first(self) -> None:
        vocab = Vocabulary.from_counts({"cat": 3, "dog": 2, PAD_TOKEN: 99, UNK_TOKEN: 99})
        self.assertEqual(vocab.itos[:3], ["<PAD>", "<UNK>", "<BOS>"])
        self.assertEqual(vocab.pad_id, 0)
        self.assertEqual(vocab.unk_id, 1)
        self.assertEqual(vocab.bos_id, 2)
        self.assertEqual(vocab.special_ids, frozenset({0, 1, 2}))
        # Special tokens in counts are ignored, not duplicated.
        self.assertEqual(len(vocab), 5)
        self.assertEqual(vocab.itos.count("<PAD>"), 1)

    def test_deterministic_frequency_ordering(self) -> None:
        vocab = Vocabulary.from_counts({"beta": 2, "alpha": 2, "gamma": 5, "delta": 2})
        self.assertEqual(vocab.itos[3:], ["gamma", "alpha", "beta", "delta"])
        again = Vocabulary.from_counts({"delta": 2, "gamma": 5, "alpha": 2, "beta": 2})
        self.assertEqual(vocab.itos, again.itos)

    def test_min_frequency_filter(self) -> None:
        vocab = Vocabulary.from_counts({"the": 10, "cat": 2, "rare": 1}, min_frequency=2)
        self.assertIn("the", vocab)
        self.assertIn("cat", vocab)
        self.assertNotIn("rare", vocab)
        self.assertEqual(vocab.id("rare"), vocab.unk_id)

    def test_max_size(self) -> None:
        vocab = Vocabulary.from_counts({"a": 5, "b": 4, "c": 3, "d": 2}, max_size=5)
        self.assertEqual(len(vocab), 5)
        self.assertEqual(vocab.itos[3:], ["a", "b"])
        with self.assertRaises(ValueError):
            Vocabulary.from_counts({"a": 1}, max_size=2)

    def test_from_tokens_and_texts(self) -> None:
        vocab = Vocabulary.from_tokens(["cat", "cat", "dog", ".", "cat"])
        # cat count 3; "." and dog both count 1, ties sort by token text.
        self.assertEqual(vocab.itos[3:], ["cat", ".", "dog"])
        text_vocab = Vocabulary.from_texts(["Hello world!", "Hello there."], min_frequency=2)
        self.assertIn("hello", text_vocab)
        self.assertNotIn("world", text_vocab)
        self.assertNotIn("!", text_vocab)

    def test_encode_maps_unknown_to_unk(self) -> None:
        vocab = Vocabulary(["cat", "dog"])
        ids = vocab.encode(["cat", "unicorn", "dog"])
        self.assertEqual(ids, [vocab.id("cat"), vocab.unk_id, vocab.id("dog")])
        self.assertEqual(ids[1], 1)

    def test_encode_add_bos_and_special_permission(self) -> None:
        vocab = Vocabulary(["cat"])
        ids = vocab.encode(["cat"], add_bos=True)
        self.assertEqual(ids[0], vocab.bos_id)
        self.assertEqual(ids[1], vocab.id("cat"))
        ids = vocab.encode(["<UNK>", "cat"], allow_special=False)
        self.assertEqual(ids, [vocab.unk_id, vocab.id("cat")])
        ids = vocab.encode(["<PAD>", "cat"])
        self.assertEqual(ids, [vocab.pad_id, vocab.id("cat")])

    def test_decode_skips_special_tokens(self) -> None:
        vocab = Vocabulary(["cat"])
        ids = [vocab.pad_id, vocab.bos_id, vocab.id("cat"), vocab.unk_id]
        self.assertEqual(vocab.decode(ids), ["cat"])
        self.assertEqual(vocab.decode(ids, skip_special=False), ["<PAD>", "<BOS>", "cat", "<UNK>"])
        self.assertEqual(
            vocab.decode_text([vocab.id("cat"), vocab.unk_id]), "cat"
        )
        self.assertEqual(
            vocab.decode_text([vocab.id("cat"), vocab.unk_id], skip_special=False),
            "cat <UNK>",
        )

    def test_token_lookup_bounds(self) -> None:
        vocab = Vocabulary(["cat"])
        self.assertEqual(vocab.token(vocab.id("cat")), "cat")
        self.assertEqual(vocab.token_or_unk(999), UNK_TOKEN)
        with self.assertRaises(IndexError):
            vocab.token(999)
        with self.assertRaises(IndexError):
            vocab.token(-1)

    def test_word_tokens_filter_punctuation(self) -> None:
        vocab = Vocabulary(["cat", ".", "dog", ","])
        self.assertEqual(vocab.word_tokens, ["cat", "dog"])
        self.assertEqual(vocab.word_ids, [vocab.id("cat"), vocab.id("dog")])

    def test_from_list_rejects_duplicates(self) -> None:
        with self.assertRaises(ValueError):
            Vocabulary.from_list(["<PAD>", "<UNK>", "<BOS>", "cat", "cat"])

    def test_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            Vocabulary(["cat", ""])
        with self.assertRaises(ValueError):
            Vocabulary([123])  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            Vocabulary.from_counts({"a": 1}, min_frequency=0)
        with self.assertRaises(ValueError):
            Vocabulary.from_counts({"a": True})
        with self.assertRaises(TypeError):
            Vocabulary.from_counts(["not", "a", "mapping"])  # type: ignore[arg-type]

    def test_to_dict_and_round_trip(self) -> None:
        vocab = Vocabulary.from_counts({"cat": 2, "dog": 1})
        payload = vocab.to_dict()
        rebuilt = Vocabulary.from_list(payload["tokens"], payload["counts"])
        self.assertEqual(rebuilt.itos, vocab.itos)
        self.assertEqual(rebuilt.counts, vocab.counts)
        self.assertEqual(list(vocab), vocab.itos)
        self.assertIn("cat", vocab)
        self.assertNotIn("bird", vocab)
        self.assertEqual(vocab.vocabulary_size, len(vocab))

    def test_bos_constant_matches(self) -> None:
        vocab = Vocabulary([])
        self.assertEqual(vocab.token(vocab.bos_id), BOS_TOKEN)


if __name__ == "__main__":
    unittest.main()
