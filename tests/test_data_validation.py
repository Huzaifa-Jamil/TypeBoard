"""Offline data/model consistency tests for the bundled TypeBoard resources.

These tests are intentionally fast and have no network dependency.  They verify
that the bundled configuration, corpus, dictionary, knowledge base, model
weights, and model metadata are present, valid, and mutually consistent so
that a broken data edit or retrain cannot silently ship.
"""

from __future__ import annotations

import json
import math
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai import (  # noqa: E402
    ARCHITECTURE,
    BOS_TOKEN,
    MODEL_META_NAME,
    MODEL_SCHEMA_VERSION,
    MODEL_WEIGHTS_NAME,
    PAD_TOKEN,
    SPECIAL_TOKENS,
    UNK_TOKEN,
    load_model_from_dir,
    tokenize,
    tokenize_sentences,
)
from expert_system import (  # noqa: E402
    InferenceEngine,
    KnowledgeBase,
    build_knowledge_graph,
)

CONFIG_PATH = ROOT / "config.json"
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
CORPUS_PATH = DATA_DIR / "corpus.txt"
DICTIONARY_PATH = DATA_DIR / "dictionary.txt"
KB_PATH = DATA_DIR / "knowledge_base.json"
META_PATH = MODELS_DIR / MODEL_META_NAME
WEIGHTS_PATH = MODELS_DIR / MODEL_WEIGHTS_NAME

# The user-requested practice sentence (see data/corpus.txt and models/README.md).
PRACTICE_SENTENCE = (
    "Sir rasool baksh viva la raha han maghanim gr sa contact kr ka repor "
    "submit krwa dan allahafiz."
)
PRACTICE_TOKENS = tuple(tokenize(PRACTICE_SENTENCE))

REQUIRED_CONFIG_SECTIONS = ("app_name", "version", "model", "prediction", "moderation", "paths")
REQUIRED_MODEL_KEYS = (
    "context_length",
    "embedding_dim",
    "hidden_dim",
    "batch_size",
    "learning_rate",
    "epochs",
    "min_frequency",
    "validation_fraction",
    "seed",
)
REQUIRED_PREDICTION_KEYS = (
    "top_k",
    "context_length_min",
    "context_length_max",
    "top_k_min",
    "top_k_max",
)
REQUIRED_MODERATION_KEYS = ("warn_min_severity", "block_min_severity")
REQUIRED_PATH_KEYS = (
    "bundled_corpus",
    "bundled_dictionary",
    "bundled_knowledge_base",
    "model_weights",
    "model_meta",
)

_WORD_RE = re.compile(r"^[a-z]+(?:'[a-z]+)*$")


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


class ConfigValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))

    def test_config_is_valid_json_object(self) -> None:
        self.assertTrue(CONFIG_PATH.is_file(), "config.json is missing")
        self.assertIsInstance(self.config, dict)

    def test_required_sections_and_keys(self) -> None:
        for section in REQUIRED_CONFIG_SECTIONS:
            self.assertIn(section, self.config, f"config.json missing top-level key {section!r}")
        self.assertIsInstance(self.config["app_name"], str)
        self.assertTrue(self.config["app_name"].strip())
        self.assertIsInstance(self.config["version"], str)
        for key in REQUIRED_MODEL_KEYS:
            self.assertIn(key, self.config["model"], f"config.model missing {key!r}")
        for key in REQUIRED_PREDICTION_KEYS:
            self.assertIn(key, self.config["prediction"], f"config.prediction missing {key!r}")
        for key in REQUIRED_MODERATION_KEYS:
            self.assertIn(key, self.config["moderation"], f"config.moderation missing {key!r}")
        for key in REQUIRED_PATH_KEYS:
            self.assertIn(key, self.config["paths"], f"config.paths missing {key!r}")
            self.assertIsInstance(self.config["paths"][key], str)

    def test_model_config_values_are_sane(self) -> None:
        model = self.config["model"]
        self.assertTrue(_is_int(model["context_length"]))
        self.assertGreaterEqual(model["context_length"], 1)
        self.assertLessEqual(model["context_length"], 8)
        for key in ("embedding_dim", "hidden_dim", "batch_size", "epochs", "min_frequency"):
            self.assertTrue(_is_int(model[key]), f"model.{key} must be an integer")
            self.assertGreater(model[key], 0, f"model.{key} must be positive")
        self.assertTrue(_is_number(model["learning_rate"]))
        self.assertGreater(model["learning_rate"], 0.0)
        self.assertLessEqual(model["learning_rate"], 1.0)
        self.assertTrue(_is_number(model["validation_fraction"]))
        self.assertGreaterEqual(model["validation_fraction"], 0.0)
        self.assertLess(model["validation_fraction"], 1.0)
        self.assertTrue(_is_int(model["seed"]))

    def test_prediction_and_moderation_ranges(self) -> None:
        prediction = self.config["prediction"]
        model = self.config["model"]
        self.assertTrue(_is_int(prediction["top_k"]))
        self.assertGreaterEqual(prediction["top_k"], prediction["top_k_min"])
        self.assertLessEqual(prediction["top_k"], prediction["top_k_max"])
        self.assertGreaterEqual(prediction["top_k_min"], 1)
        self.assertLessEqual(prediction["top_k_max"], 10)
        self.assertGreaterEqual(prediction["context_length_min"], 1)
        self.assertLessEqual(prediction["context_length_max"], 8)
        self.assertLessEqual(prediction["context_length_min"], prediction["context_length_max"])
        self.assertGreaterEqual(model["context_length"], prediction["context_length_min"])
        self.assertLessEqual(model["context_length"], prediction["context_length_max"])

        moderation = self.config["moderation"]
        for key in REQUIRED_MODERATION_KEYS:
            self.assertTrue(_is_int(moderation[key]))
            self.assertGreaterEqual(moderation[key], 1)
            self.assertLessEqual(moderation[key], 5)
        self.assertLessEqual(moderation["warn_min_severity"], moderation["block_min_severity"])

    def test_configured_bundled_paths_exist(self) -> None:
        paths = self.config["paths"]
        expected = {
            "bundled_corpus": DATA_DIR / paths["bundled_corpus"],
            "bundled_dictionary": DATA_DIR / paths["bundled_dictionary"],
            "bundled_knowledge_base": DATA_DIR / paths["bundled_knowledge_base"],
            "model_weights": MODELS_DIR / paths["model_weights"],
            "model_meta": MODELS_DIR / paths["model_meta"],
        }
        for key, path in expected.items():
            with self.subTest(key=key):
                self.assertTrue(path.is_file(), f"{key} points to missing file: {path}")
        self.assertEqual(paths["bundled_corpus"], CORPUS_PATH.name)
        self.assertEqual(paths["bundled_dictionary"], DICTIONARY_PATH.name)
        self.assertEqual(paths["bundled_knowledge_base"], KB_PATH.name)
        self.assertEqual(paths["model_weights"], MODEL_WEIGHTS_NAME)
        self.assertEqual(paths["model_meta"], MODEL_META_NAME)


class CorpusValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.text = CORPUS_PATH.read_text(encoding="utf-8")
        cls.sentences = tokenize_sentences(cls.text)
        cls.raw_lines = [
            line.strip()
            for line in cls.text.splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ]

    def test_corpus_is_utf8_non_empty_and_tokenizes(self) -> None:
        self.assertTrue(CORPUS_PATH.is_file())
        self.assertGreater(len(self.text), 0)
        self.assertGreaterEqual(len(self.sentences), 100)
        total_tokens = sum(len(sentence) for sentence in self.sentences)
        self.assertGreater(total_tokens, 500)
        for sentence in self.sentences:
            self.assertTrue(sentence)

    def test_corpus_contains_practice_sentence(self) -> None:
        matching = [
            line for line in self.raw_lines if tuple(tokenize(line)) == PRACTICE_TOKENS
        ]
        self.assertGreaterEqual(
            len(matching),
            1,
            "data/corpus.txt must contain the practice sentence documented in models/README.md",
        )
        self.assertEqual(PRACTICE_TOKENS[0], "sir")
        self.assertEqual(PRACTICE_TOKENS[-1], ".")


class DictionaryValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        raw_lines = DICTIONARY_PATH.read_text(encoding="utf-8").splitlines()
        cls.words = [
            line.strip()
            for line in raw_lines
            if line.strip() and not line.lstrip().startswith("#")
        ]

    def test_dictionary_is_non_empty(self) -> None:
        self.assertTrue(DICTIONARY_PATH.is_file())
        self.assertGreaterEqual(len(self.words), 100)

    def test_dictionary_words_are_unique_single_normalized_words(self) -> None:
        normalized = [word.casefold() for word in self.words]
        self.assertEqual(
            len(normalized),
            len(set(normalized)),
            "dictionary contains duplicate words after normalization",
        )
        for word in self.words:
            with self.subTest(word=word):
                self.assertEqual(word, word.strip())
                self.assertIsNone(re.search(r"\s", word), "dictionary entries must be one word")
                self.assertRegex(word.casefold(), _WORD_RE)


class KnowledgeBaseValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.raw = json.loads(KB_PATH.read_text(encoding="utf-8"))
        cls.kb = KnowledgeBase.load(KB_PATH)

    def test_knowledge_base_loads_with_categories_and_rules(self) -> None:
        self.assertEqual(self.kb.schema_version, 1)
        self.assertGreaterEqual(len(self.kb.categories), 5)
        self.assertGreaterEqual(len(self.kb.rules), 7)
        self.assertGreater(self.kb.term_count, 0)
        ids = [category.id for category in self.kb.categories]
        self.assertEqual(len(ids), len(set(ids)), "category IDs must be unique")
        for required in ("profanity", "insult", "harassment", "threat", "unsafe_phrase"):
            self.assertIn(required, ids)
        rule_ids = [rule.id for rule in self.kb.rules]
        self.assertEqual(len(rule_ids), len(set(rule_ids)), "rule IDs must be unique")
        for category in self.kb.categories:
            self.assertTrue(category.label.strip())
            self.assertTrue(1 <= category.severity <= 5)
            self.assertIn(category.default_action, ("ALLOW", "WARN", "BLOCK"))
            self.assertGreater(len(category.terms), 0)
        for rule in self.kb.rules:
            self.assertTrue(rule.conditions, f"rule {rule.id} has no conditions")
            self.assertIn(rule.action, ("ALLOW", "WARN", "BLOCK"))
            self.assertTrue(rule.explanation.strip())

    def test_knowledge_base_raw_shape_and_actions(self) -> None:
        self.assertIsInstance(self.raw.get("categories"), list)
        self.assertIsInstance(self.raw.get("rules"), list)
        actions = {rule.action for rule in self.kb.rules}
        self.assertIn("ALLOW", actions)
        self.assertIn("WARN", actions)
        self.assertIn("BLOCK", actions)

    def test_knowledge_base_graph_and_engine_work(self) -> None:
        graph = build_knowledge_graph(self.kb)
        self.assertTrue(graph.is_valid)
        self.assertEqual(len(graph.validate()), 0)
        # 49 lexicon terms, 5 categories, 7 rules, 3 decisions, 3 stage nodes.
        self.assertEqual(graph.node_count, 67)
        self.assertEqual(graph.edge_count, 118)
        engine = InferenceEngine(self.kb)
        benign = engine.analyze_message("Have a wonderful day!")
        self.assertEqual(benign.decision, "ALLOW")
        threat = engine.analyze_message("I will kill you")
        self.assertEqual(threat.decision, "BLOCK")
        self.assertEqual(threat.category, "threat")


class ModelValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.meta = json.loads(META_PATH.read_text(encoding="utf-8"))
        cls.config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        cls.predictor = load_model_from_dir(str(MODELS_DIR))

    def test_model_files_exist(self) -> None:
        self.assertTrue(META_PATH.is_file(), f"missing {META_PATH}")
        self.assertTrue(WEIGHTS_PATH.is_file(), f"missing {WEIGHTS_PATH}")
        self.assertEqual(self.meta["weights_file"], WEIGHTS_PATH.name)
        self.assertEqual(self.meta["weights_format"], "text")
        self.assertTrue(WEIGHTS_PATH.read_text(encoding="utf-8").startswith("# TypeBoard ANN"))

    def test_weights_file_is_plain_text_with_expected_sections(self) -> None:
        sections = set()
        with WEIGHTS_PATH.open("r", encoding="utf-8") as handle:
            for line in handle:
                stripped = line.strip()
                if stripped.startswith("[") and stripped.endswith("]"):
                    sections.add(stripped[1:-1].strip())
        self.assertEqual(sections, {"E", "W1", "b1", "W2", "b2"})

    def test_metadata_schema_architecture_and_dimensions(self) -> None:
        meta = self.meta
        self.assertEqual(meta["schema_version"], MODEL_SCHEMA_VERSION)
        self.assertEqual(meta["architecture"], ARCHITECTURE)
        self.assertEqual(meta["architecture"], "embedding-concat-relu-softmax")
        self.assertIsInstance(meta["model_version"], str)
        self.assertTrue(meta["model_version"])
        for field in ("context_length", "embedding_dim", "hidden_dim", "vocab_size", "parameter_count"):
            self.assertTrue(_is_int(meta[field]), f"metadata.{field} must be an integer")
            self.assertGreater(meta[field], 0, f"metadata.{field} must be positive")
        model_cfg = self.config["model"]
        self.assertEqual(meta["context_length"], model_cfg["context_length"])
        self.assertEqual(meta["embedding_dim"], model_cfg["embedding_dim"])
        self.assertEqual(meta["hidden_dim"], model_cfg["hidden_dim"])
        self.assertEqual(meta["special_tokens"], [PAD_TOKEN, UNK_TOKEN, BOS_TOKEN])
        self.assertEqual(list(SPECIAL_TOKENS), [PAD_TOKEN, UNK_TOKEN, BOS_TOKEN])
        self.assertEqual(meta["config"]["context_length"], meta["context_length"])
        self.assertEqual(meta["training"]["embedding_dim"], meta["embedding_dim"])

    def test_public_loader_matches_metadata_dimensions(self) -> None:
        model = self.predictor.model
        self.assertEqual(model.context_length, self.meta["context_length"])
        self.assertEqual(model.embedding_dim, self.meta["embedding_dim"])
        self.assertEqual(model.hidden_dim, self.meta["hidden_dim"])
        self.assertEqual(model.vocab_size, self.meta["vocab_size"])
        self.assertEqual(self.predictor.vocab_size, self.meta["vocab_size"])
        for name in ("E", "W1", "b1", "W2", "b2"):
            self.assertIn(name, model.params)
            self.assertEqual(model.params[name].dtype.kind, "f")

    def test_parameter_count_matches_actual_parameters(self) -> None:
        meta = self.meta
        vocab = meta["vocab_size"]
        context = meta["context_length"]
        embedding = meta["embedding_dim"]
        hidden = meta["hidden_dim"]
        expected = (
            vocab * embedding  # E
            + (context * embedding) * hidden  # W1
            + hidden  # b1
            + hidden * vocab  # W2
            + vocab  # b2
        )
        self.assertEqual(meta["parameter_count"], expected)
        self.assertEqual(self.predictor.model.parameter_count, meta["parameter_count"])
        actual = sum(array.size for array in self.predictor.model.params.values())
        self.assertEqual(actual, meta["parameter_count"])

    def test_vocabulary_size_matches_metadata(self) -> None:
        meta = self.meta
        vocab = meta["vocabulary"]
        self.assertIsInstance(vocab, list)
        self.assertEqual(len(vocab), meta["vocab_size"])
        self.assertEqual(len(set(vocab)), len(vocab), "metadata vocabulary has duplicates")
        self.assertEqual(vocab[:3], [PAD_TOKEN, UNK_TOKEN, BOS_TOKEN])
        self.assertEqual(len(self.predictor.vocabulary), meta["vocab_size"])
        self.assertEqual(self.predictor.vocabulary.to_list(), vocab)
        self.assertEqual(meta["metrics"]["vocab_size"], meta["vocab_size"])
        self.assertTrue(all(isinstance(token, str) and token for token in vocab))

    def test_metrics_are_finite_and_plausible(self) -> None:
        metrics = self.meta["metrics"]
        required = (
            "final_train_loss",
            "final_validation_loss",
            "top1_accuracy",
            "top3_accuracy",
            "perplexity",
            "best_validation_loss",
            "best_epoch",
            "epochs_completed",
            "configured_epochs",
            "vocab_size",
            "num_train_examples",
            "num_validation_examples",
        )
        for key in required:
            self.assertIn(key, metrics, f"metrics missing {key!r}")
        for key in (
            "final_train_loss",
            "final_validation_loss",
            "top1_accuracy",
            "top3_accuracy",
            "perplexity",
            "best_validation_loss",
        ):
            with self.subTest(metric=key):
                self.assertTrue(math.isfinite(metrics[key]), f"{key} must be finite")
        self.assertGreaterEqual(metrics["final_train_loss"], 0.0)
        self.assertGreaterEqual(metrics["final_validation_loss"], 0.0)
        self.assertGreaterEqual(metrics["best_validation_loss"], 0.0)
        self.assertLessEqual(
            metrics["best_validation_loss"],
            metrics["final_validation_loss"] + 1e-9,
            "best validation loss cannot exceed the final validation loss",
        )
        self.assertGreater(metrics["perplexity"], 0.0)
        self.assertTrue(math.isclose(
            metrics["perplexity"],
            math.exp(metrics["final_validation_loss"]),
            rel_tol=1e-6,
        ))
        self.assertGreaterEqual(metrics["top1_accuracy"], 0.0)
        self.assertLessEqual(metrics["top1_accuracy"], 1.0)
        self.assertGreaterEqual(metrics["top3_accuracy"], metrics["top1_accuracy"])
        self.assertLessEqual(metrics["top3_accuracy"], 1.0)
        self.assertGreater(metrics["num_train_examples"], 0)
        self.assertGreater(metrics["num_validation_examples"], 0)
        self.assertGreater(
            metrics["num_train_examples"], metrics["num_validation_examples"]
        )
        self.assertGreaterEqual(metrics["epochs_completed"], 1)
        self.assertLessEqual(metrics["epochs_completed"], metrics["configured_epochs"])
        history = self.meta["history"]
        self.assertEqual(len(history["epochs"]), metrics["epochs_completed"])
        self.assertEqual(len(history["val_loss"]), metrics["epochs_completed"])
        self.assertIn(metrics["best_epoch"], history["epochs"])
        self.assertTrue(math.isfinite(history["train_loss"][-1]))
        self.assertAlmostEqual(
            history["train_loss"][-1], metrics["final_train_loss"], places=12
        )
        self.assertAlmostEqual(
            history["val_loss"][-1], metrics["final_validation_loss"], places=12
        )
        # Learning should reduce training loss over the first epoch.
        self.assertLess(history["train_loss"][-1], history["train_loss"][0])

    def test_bundled_model_produces_valid_word_predictions(self) -> None:
        predictions = self.predictor.predict("I will")
        self.assertEqual(len(predictions), 3)
        probabilities = [item.probability for item in predictions]
        for item in predictions:
            with self.subTest(word=item.word):
                self.assertNotIn(item.word, SPECIAL_TOKENS)
                self.assertNotRegex(item.word, r"^[^\w]+$")
                self.assertTrue(math.isfinite(item.probability))
                self.assertGreaterEqual(item.probability, 0.0)
                self.assertLessEqual(item.probability, 1.0)
        self.assertEqual(probabilities, sorted(probabilities, reverse=True))
        # The documented practice-sentence chain is learnable from the bundled model.
        self.assertEqual(self.predictor.predict("Sir", top_k=1)[0].word, "rasool")


if __name__ == "__main__":
    unittest.main()
