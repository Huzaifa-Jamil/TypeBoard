"""Unit tests for the TypeBoard ANN tokenizer."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai.tokenizer import (  # noqa: E402
    BOS_TOKEN,
    PAD_TOKEN,
    SPECIAL_TOKENS,
    UNK_TOKEN,
    Tokenizer,
    is_special_token,
    is_word_token,
    normalize_text,
    split_sentences,
    tokenize,
    tokenize_sentences,
)


class TokenizerTests(unittest.TestCase):
    def test_normalize_whitespace_and_case(self) -> None:
        self.assertEqual(normalize_text("  Hello   WORLD\t\n"), "hello world")
        self.assertEqual(normalize_text(None), "")
        self.assertEqual(normalize_text(""), "")

    def test_unicode_nfkc_and_casefold(self) -> None:
        # Full-width Latin letters normalize to ASCII via NFKC.
        self.assertEqual(tokenize("\uff48\uff45\uff4c\uff4c\uff4f"), ["hello"])
        # German sharp s becomes 'ss' under casefold.
        self.assertEqual(tokenize("Stra\u00dfe"), ["strasse"])
        self.assertEqual(tokenize("CAF\u00c9"), ["caf\u00e9"])

    def test_curly_apostrophes_canonicalized(self) -> None:
        self.assertEqual(tokenize("I\u2019m don\u2019t"), ["i'm", "don't"])
        self.assertEqual(tokenize("don't"), tokenize("don\u2019t"))

    def test_punctuation_is_separate_token(self) -> None:
        self.assertEqual(tokenize("Hello, world!"), ["hello", ",", "world", "!"])
        self.assertEqual(tokenize("Wait... really?"), ["wait", ".", ".", ".", "really", "?"])
        self.assertEqual(tokenize("(test)"), ["(", "test", ")"])

    def test_numbers_and_contractions(self) -> None:
        self.assertEqual(tokenize("I have 2 cats in 2024."), ["i", "have", "2", "cats", "in", "2024", "."])
        self.assertEqual(tokenize("It's a test."), ["it's", "a", "test", "."])

    def test_empty_and_whitespace_tokens(self) -> None:
        self.assertEqual(tokenize("   "), [])
        self.assertEqual(tokenize(None), [])
        self.assertEqual(tokenize("___"), [])

    def test_special_tokens_helpers(self) -> None:
        for token in SPECIAL_TOKENS:
            self.assertTrue(is_special_token(token))
            self.assertFalse(is_word_token(token))
        self.assertFalse(is_special_token("hello"))
        self.assertTrue(is_word_token("hello"))
        self.assertTrue(is_word_token("don't"))
        self.assertFalse(is_word_token(","))
        self.assertEqual(SPECIAL_TOKENS, (PAD_TOKEN, UNK_TOKEN, BOS_TOKEN))

    def test_split_sentences(self) -> None:
        text = "First sentence. Second one! Is this third? Yes."
        self.assertEqual(
            split_sentences(text),
            ["First sentence.", "Second one!", "Is this third?", "Yes."],
        )

    def test_split_sentences_skips_comments_and_blank_lines(self) -> None:
        text = "# comment line\n\nHello there. Another line\n  # indented comment\nLast one."
        self.assertEqual(split_sentences(text), ["Hello there.", "Another line", "Last one."])

    def test_split_sentences_does_not_split_decimals(self) -> None:
        self.assertEqual(split_sentences("It costs 3.50 today."), ["It costs 3.50 today."])

    def test_tokenize_sentences(self) -> None:
        result = tokenize_sentences("Hi there! How are you?")
        self.assertEqual(result, [["hi", "there", "!"], ["how", "are", "you", "?"]])

    def test_tokenizer_class_matches_functions(self) -> None:
        tokenizer = Tokenizer()
        self.assertEqual(tokenizer.tokenize("Hello there!"), tokenize("Hello there!"))
        self.assertEqual(tokenizer.normalize("A  B"), normalize_text("A  B"))
        self.assertEqual(tokenizer.tokenize_sentences("One. Two."), [["one", "."], ["two", "."]])
        self.assertTrue(tokenizer.is_word("word"))
        self.assertTrue(tokenizer.is_special("<UNK>"))


if __name__ == "__main__":
    unittest.main()
