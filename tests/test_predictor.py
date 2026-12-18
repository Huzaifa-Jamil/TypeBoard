"""Unit tests for model persistence, next-word inference, and the trainer."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai.neural_network import NeuralLanguageModel  # noqa: E402
from ai.predictor import (  # noqa: E402
    ARCHITECTURE,
    MODEL_META_NAME,
    MODEL_WEIGHTS_NAME,
    MODEL_SCHEMA_VERSION,
    ModelLoadError,
    NextWordPredictor,
    Prediction,
    load_model,
    load_model_from_dir,
    save_model,
)
from ai.trainer import (  # noqa: E402
    Trainer,
    TrainingConfig,
    load_default_training_config,
)
from ai.vocabulary import Vocabulary  # noqa: E402


def _tiny_corpus() -> str:
    return "\n".join(
        [
            "the cat sat on the mat.",
            "the dog sat on the mat.",
            "the cat sat on the mat.",
            "the dog sat on the mat.",
            "a cat sat on the mat.",
            "a dog sat on the mat.",
            "the cat sat on the mat.",
            "the dog sat on the mat.",
            "a cat sat on the mat.",
            "a dog sat on the mat.",
        ]
    )


def _tiny_config(**overrides) -> TrainingConfig:
    values = dict(
        context_length=2,
        embedding_dim=8,
        hidden_dim=16,
        batch_size=8,
        learning_rate=0.02,
        epochs=3,
        min_frequency=1,
        validation_fraction=0.2,
        seed=3,
    )
    values.update(overrides)
    return TrainingConfig(**values)


class PredictorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.vocabulary = Vocabulary(["the", "cat", "sat", "on", "."])
        self.model = NeuralLanguageModel(
            vocab_size=len(self.vocabulary),
            context_length=3,
            embedding_dim=8,
            hidden_dim=12,
            seed=7,
        )
        self.predictor = NextWordPredictor(self.model, self.vocabulary, top_k=2)

    def test_context_window_uses_bos_and_left_padding(self) -> None:
        vocab = self.vocabulary
        self.assertEqual(
            self.predictor._context_window([]),
            [vocab.pad_id, vocab.pad_id, vocab.bos_id],
        )
        self.assertEqual(
            self.predictor._context_window(["the"]),
            [vocab.pad_id, vocab.bos_id, vocab.id("the")],
        )
        self.assertEqual(
            self.predictor._context_window(["the", "cat"]),
            [vocab.bos_id, vocab.id("the"), vocab.id("cat")],
        )
        # A full or longer context uses the last context_length IDs, no BOS.
        self.assertEqual(
            self.predictor._context_window(["the", "cat", "sat"]),
            [vocab.id("the"), vocab.id("cat"), vocab.id("sat")],
        )
        self.assertEqual(
            self.predictor._context_window(["the", "cat", "sat", "on"]),
            [vocab.id("cat"), vocab.id("sat"), vocab.id("on")],
        )

    def test_predict_returns_only_vocabulary_words(self) -> None:
        predictions = self.predictor.predict("the cat", top_k=20)
        word_tokens = self.vocabulary.word_tokens
        self.assertEqual(len(predictions), len(word_tokens))
        self.assertEqual({p.word for p in predictions}, set(word_tokens))
        self.assertNotIn(".", {p.word for p in predictions})
        self.assertTrue(all(p.word not in self.vocabulary.special_tokens for p in predictions))
        self.assertEqual(
            [p.probability for p in predictions],
            sorted((p.probability for p in predictions), reverse=True),
        )
        self.assertTrue(all(0.0 <= p.probability <= 1.0 for p in predictions))
        self.assertEqual(len({p.token_id for p in predictions}), len(predictions))
        for prediction in predictions:
            self.assertEqual(self.vocabulary.token(prediction.token_id), prediction.word)
            self.assertIn(prediction.word, word_tokens)

    def test_predict_top_k_limit_and_default(self) -> None:
        self.assertEqual(len(self.predictor.predict("the cat")), 2)  # default top_k=2
        self.assertEqual(len(self.predictor.predict("the cat", top_k=1)), 1)
        self.assertEqual(len(self.predictor.predict("the cat", top_k=3)), 3)
        self.assertLessEqual(len(self.predictor.predict("the cat", top_k=999)), 4)

    def test_predict_handles_none_empty_and_unknown_text(self) -> None:
        for context in (None, "", "   ", "completelyunknownword"):
            with self.subTest(context=context):
                predictions = self.predictor.predict(context)
                self.assertEqual(len(predictions), 2)
                self.assertTrue(all(p.word in self.vocabulary.word_tokens for p in predictions))
        none_result = self.predictor.predict(None)
        self.assertEqual(
            [p.token_id for p in none_result],
            [p.token_id for p in self.predictor.predict("")],
        )

    def test_prediction_helpers_and_unpacking(self) -> None:
        predictions = self.predictor.predict("the cat")
        word, probability = predictions[0]
        self.assertEqual(word, predictions[0].word)
        self.assertEqual(probability, predictions[0].probability)
        payload = predictions[0].to_dict()
        self.assertEqual(
            set(payload), {"word", "probability", "token_id"}
        )
        self.assertEqual(
            self.predictor.predict_words("the cat"),
            [p.word for p in predictions],
        )
        self.assertEqual(
            self.predictor.suggest("the cat"),
            predictions,
        )
        self.assertEqual(
            [item["word"] for item in self.predictor.predict_dicts("the cat")],
            [p.word for p in self.suggest_words],
        )

    @property
    def suggest_words(self) -> list[Prediction]:
        return self.predictor.predict("the cat")

    def test_invalid_arguments(self) -> None:
        with self.assertRaises(ValueError):
            NextWordPredictor(self.model, self.vocabulary, top_k=0)
        with self.assertRaises(ValueError):
            NextWordPredictor(self.model, self.vocabulary, top_k=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            NextWordPredictor(self.model, Vocabulary(["only"]))
        with self.assertRaises(TypeError):
            NextWordPredictor("not-a-model", self.vocabulary)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            NextWordPredictor(self.model, "not-a-vocab")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            self.predictor.predict("the", top_k=0)


class PersistenceTests(unittest.TestCase):
    def _make_model_and_vocab(self) -> tuple[NeuralLanguageModel, Vocabulary]:
        vocabulary = Vocabulary(["the", "cat", "sat", "on", "."])
        model = NeuralLanguageModel(
            vocab_size=len(vocabulary),
            context_length=3,
            embedding_dim=8,
            hidden_dim=12,
            seed=11,
        )
        return model, vocabulary

    def _save_baseline(self, directory: Path) -> tuple[Path, Path]:
        model, vocabulary = self._make_model_and_vocab()
        return save_model(
            model,
            vocabulary,
            config={
                "context_length": 3,
                "embedding_dim": 8,
                "hidden_dim": 12,
                "seed": 11,
                "epochs": 4,
            },
            weights_path=directory / MODEL_WEIGHTS_NAME,
            meta_path=directory / MODEL_META_NAME,
            history={"epochs": [1, 2, 3, 4], "train_loss": [1.0, 0.8, 0.6, 0.5]},
            metrics={"top1_accuracy": 0.75, "top3_accuracy": 0.9, "loss": 0.5},
            extra_metadata={"note": "unit-test"},
        )

    def test_save_and_load_round_trip(self) -> None:
        model, vocabulary = self._make_model_and_vocab()
        with tempfile.TemporaryDirectory() as temp_dir:
            directory = Path(temp_dir)
            npz_path, meta_path = save_model(
                model,
                vocabulary,
                config={
                    "context_length": 3,
                    "embedding_dim": 8,
                    "hidden_dim": 12,
                    "seed": 11,
                    "epochs": 4,
                },
                weights_path=directory / MODEL_WEIGHTS_NAME,
                meta_path=directory / MODEL_META_NAME,
                history={"epochs": [1], "train_loss": [1.0]},
                metrics={"top1_accuracy": 0.5},
                extra_metadata={"note": "unit-test"},
            )
            self.assertEqual(npz_path, directory / MODEL_WEIGHTS_NAME)
            self.assertEqual(meta_path, directory / MODEL_META_NAME)
            self.assertTrue(npz_path.is_file())
            self.assertTrue(meta_path.is_file())
            self.assertEqual(list(directory.glob("*.tmp")), [])

            raw_weights = npz_path.read_text(encoding="utf-8")
            self.assertTrue(raw_weights.startswith("# TypeBoard ANN plain-text weights file"))
            self.assertIn("# array_order: E W1 b1 W2 b2", raw_weights)
            for section in ("[E]", "[W1]", "[b1]", "[W2]", "[b2]"):
                self.assertIn(section, raw_weights)
            self.assertIn("shape 8 8", raw_weights)  # E: 8 tokens (3 specials + 5 words) x embedding_dim 8
            self.assertIn("shape 24 12", raw_weights)  # W1: (3*8) x 12

            metadata = json.loads(meta_path.read_text(encoding="utf-8"))
            self.assertEqual(metadata["schema_version"], MODEL_SCHEMA_VERSION)
            self.assertEqual(metadata["architecture"], ARCHITECTURE)
            self.assertEqual(metadata["vocabulary"], vocabulary.itos)
            self.assertEqual(metadata["special_tokens"], list(vocabulary.special_tokens))
            self.assertEqual(metadata["context_length"], 3)
            self.assertEqual(metadata["embedding_dim"], 8)
            self.assertEqual(metadata["hidden_dim"], 12)
            self.assertEqual(metadata["vocab_size"], len(vocabulary))
            self.assertEqual(metadata["config"]["seed"], 11)
            self.assertEqual(metadata["training"]["epochs"], 4)
            self.assertEqual(metadata["metrics"]["top1_accuracy"], 0.5)
            self.assertEqual(metadata["history"]["epochs"], [1])
            self.assertEqual(metadata["note"], "unit-test")
            self.assertEqual(metadata["weights_file"], MODEL_WEIGHTS_NAME)
            self.assertEqual(metadata["weights_format"], "text")
            self.assertEqual(metadata["tokenizer"]["name"], "TypeBoardTokenizer")
            self.assertIn("created_utc", metadata)

            loaded = load_model(npz_path, top_k=4)
            self.assertIsInstance(loaded, NextWordPredictor)
            self.assertEqual(loaded.vocabulary.itos, vocabulary.itos)
            self.assertEqual(loaded.context_length, 3)
            self.assertEqual(loaded.top_k, 4)
            self.assertEqual(loaded.metadata["note"], "unit-test")
            for name, array in model.params.items():
                np.testing.assert_array_equal(loaded.model.params[name], array)

            original_predictor = NextWordPredictor(model, vocabulary, top_k=4)
            np.testing.assert_allclose(
                model.forward(np.array([[1, 2, 3]])),
                loaded.model.forward(np.array([[1, 2, 3]])),
                atol=0.0,
            )
            self.assertEqual(
                original_predictor.predict("the cat"),
                loaded.predict("the cat"),
            )

            by_dir = load_model_from_dir(directory, top_k=2)
            self.assertEqual(by_dir.top_k, 2)
            self.assertEqual(
                by_dir.predict("the cat"),
                NextWordPredictor(model, vocabulary, top_k=2).predict("the cat"),
            )

            explicit = load_model(npz_path, meta_path, top_k=1)
            self.assertEqual(explicit.top_k, 1)

    def test_save_validation(self) -> None:
        model, vocabulary = self._make_model_and_vocab()
        with tempfile.TemporaryDirectory() as temp_dir:
            directory = Path(temp_dir)
            with self.assertRaises(TypeError):
                save_model("model", vocabulary, weights_path=directory / "a.npz", meta_path=directory / "a.json")  # type: ignore[arg-type]
            with self.assertRaises(TypeError):
                save_model(model, "vocab", weights_path=directory / "b.npz", meta_path=directory / "b.json")  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                save_model(
                    model,
                    Vocabulary(["different", "vocab"]),
                    weights_path=directory / "c.npz",
                    meta_path=directory / "c.json",
                )
            broken = self._make_model_and_vocab()[0]
            broken.params["W1"][0, 0] = np.nan
            with self.assertRaises(ValueError):
                save_model(broken, vocabulary, weights_path=directory / "d.npz", meta_path=directory / "d.json")
            self.assertFalse((directory / "d.npz").exists())

    def test_load_errors_are_clear_model_load_errors(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)

            # Missing files
            with self.assertRaises(ModelLoadError):
                load_model(root / "missing.npz", root / "missing.json")

            base = root / "baseline"
            npz_path, meta_path = self._save_baseline(base)
            with self.assertRaises(ModelLoadError):
                load_model(npz_path, root / "absent_meta.json")
            with self.assertRaises(ModelLoadError):
                load_model(root / "absent.npz", meta_path)

            # Invalid JSON metadata
            invalid_dir = root / "invalid_json"
            npz_i, meta_i = self._save_baseline(invalid_dir)
            meta_i.write_text("{not valid json", encoding="utf-8")
            with self.assertRaises(ModelLoadError) as ctx:
                load_model(npz_i, meta_i)
            self.assertIn("not valid JSON", str(ctx.exception))

            # Root is not an object
            root_dir = root / "root_list"
            npz_r, meta_r = self._save_baseline(root_dir)
            meta_r.write_text("[]", encoding="utf-8")
            with self.assertRaises(ModelLoadError):
                load_model(npz_r, meta_r)

            baseline_meta = json.loads(meta_path.read_text(encoding="utf-8"))

            def mutated(name: str, mutate) -> tuple[Path, Path]:
                directory = root / name
                npz, meta = self._save_baseline(directory)
                data = json.loads(meta.read_text(encoding="utf-8"))
                mutate(data)
                meta.write_text(json.dumps(data), encoding="utf-8")
                return npz, meta

            cases = [
                ("bad_schema", lambda d: d.__setitem__("schema_version", 999)),
                ("schema_bool", lambda d: d.__setitem__("schema_version", True)),
                ("bad_architecture", lambda d: d.__setitem__("architecture", "something-else")),
                ("bad_vocab_size", lambda d: d.__setitem__("vocab_size", d["vocab_size"] + 1)),
                ("bad_vocabulary", lambda d: d.__setitem__("vocabulary", "not-a-list")),
                ("missing_vocabulary", lambda d: d.pop("vocabulary")),
                ("duplicate_vocab", lambda d: d["vocabulary"].__setitem__(-1, d["vocabulary"][3])),
                ("bad_hidden_dim", lambda d: d.__setitem__("hidden_dim", d["hidden_dim"] + 1)),
                ("bad_context_length", lambda d: d.__setitem__("context_length", 0)),
                (
                    "missing_special_tokens",
                    lambda d: d.__setitem__("special_tokens", ["<PAD>", "<UNK>"]),
                ),
                (
                    "duplicate_vocab_metadata",
                    lambda d: d.__setitem__("vocabulary", d["vocabulary"] + [d["vocabulary"][-1]]),
                ),
            ]
            for name, mutate in cases:
                with self.subTest(case=name):
                    npz, meta = mutated(name, mutate)
                    with self.assertRaises(ModelLoadError):
                        load_model(npz, meta)

            # Corrupt weights archive
            corrupt_dir = root / "corrupt_npz"
            npz_c, meta_c = self._save_baseline(corrupt_dir)
            npz_c.write_bytes(b"this is not an npz file")
            with self.assertRaises(ModelLoadError):
                load_model(npz_c, meta_c)

            # Missing arrays in a legacy binary weights file
            missing_dir = root / "missing_array"
            _npz_m, meta_m = self._save_baseline(missing_dir)
            model, _ = self._make_model_and_vocab()
            legacy_missing = missing_dir / "incomplete.npz"
            with open(legacy_missing, "wb") as handle:
                np.savez(handle, E=model.params["E"])
            with self.assertRaises(ModelLoadError):
                load_model(legacy_missing, meta_m)

            # Binary data accidentally stored under the text weights filename
            binary_in_text_dir = root / "binary_in_text"
            text_weights_m, meta_t = self._save_baseline(binary_in_text_dir)
            with open(text_weights_m, "wb") as handle:
                np.savez(handle, **model.params)
            with self.assertRaises(ModelLoadError):
                load_model(text_weights_m, meta_t)

            # Sanity: baseline metadata itself is loadable.
            loaded = load_model(npz_path, meta_path)
            self.assertEqual(loaded.metadata["note"], "unit-test")
            self.assertEqual(baseline_meta["schema_version"], 1)

    def test_legacy_npz_weights_and_corrupt_text_weights(self) -> None:
        model, vocabulary = self._make_model_and_vocab()
        with tempfile.TemporaryDirectory() as temp_dir:
            directory = Path(temp_dir)
            binary_dir = directory / "binary"
            npz, meta = save_model(
                model,
                vocabulary,
                weights_path=binary_dir / "legacy.npz",
                meta_path=binary_dir / "legacy_meta.json",
            )
            self.assertTrue(npz.read_bytes().startswith(b"PK"))
            data = json.loads(meta.read_text(encoding="utf-8"))
            self.assertEqual(data["weights_format"], "numpy_npz")
            self.assertEqual(data["weights_file"], "legacy.npz")
            loaded_binary = load_model(npz, meta, top_k=2)
            self.assertEqual(
                loaded_binary.predict("the cat"),
                NextWordPredictor(model, vocabulary, top_k=2).predict("the cat"),
            )

            text_dir = directory / "text"
            weights, text_meta = save_model(
                model,
                vocabulary,
                weights_path=text_dir / MODEL_WEIGHTS_NAME,
                meta_path=text_dir / MODEL_META_NAME,
            )
            original = weights.read_text(encoding="utf-8")
            corruptions = {
                "invalid_number": original.replace("shape 8 8\n", "shape 8 8\nbad ", 1),
                "wrong_shape": original.replace("shape 8 8", "shape 9 8", 1),
                "missing_section": original.split("[b2]")[0],
            }
            for name, content in corruptions.items():
                with self.subTest(corruption=name):
                    case_dir = directory / name
                    case_dir.mkdir()
                    candidate_weights = case_dir / MODEL_WEIGHTS_NAME
                    candidate_meta = case_dir / MODEL_META_NAME
                    candidate_weights.write_text(content, encoding="utf-8")
                    candidate_meta.write_text(
                        text_meta.read_text(encoding="utf-8"), encoding="utf-8"
                    )
                    with self.assertRaises(ModelLoadError):
                        load_model(candidate_weights, candidate_meta)

    def test_reordered_special_tokens_are_rejected(self) -> None:
        model, vocabulary = self._make_model_and_vocab()
        with tempfile.TemporaryDirectory() as temp_dir:
            directory = Path(temp_dir)
            npz, meta = save_model(
                model,
                vocabulary,
                weights_path=directory / MODEL_WEIGHTS_NAME,
                meta_path=directory / MODEL_META_NAME,
            )
            data = json.loads(meta.read_text(encoding="utf-8"))
            # Reordering the reserved tokens would change their fixed IDs and
            # corrupt the mapping, so loading must refuse the metadata.
            data["special_tokens"] = ["<BOS>", "<PAD>", "<UNK>"]
            meta.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaises(ModelLoadError):
                load_model(npz, meta)


class TrainerTests(unittest.TestCase):
    def test_training_config_validation_and_defaults(self) -> None:
        default = load_default_training_config()
        self.assertIsInstance(default, TrainingConfig)
        self.assertEqual(default.context_length, 3)
        self.assertEqual(default.embedding_dim, 32)
        self.assertEqual(default.hidden_dim, 96)
        self.assertEqual(default.epochs, 20)
        self.assertEqual(default.min_frequency, 2)
        self.assertEqual(default.seed, 42)

        config = TrainingConfig.from_mapping({"epochs": 2, "unknown": "ignored"})
        self.assertEqual(config.epochs, 2)
        self.assertEqual(config.context_length, 3)
        payload = config.to_dict()
        rebuilt = TrainingConfig.from_mapping(payload)
        self.assertEqual(rebuilt, config)

        invalid = [
            {"context_length": 0},
            {"embedding_dim": 0},
            {"hidden_dim": 0},
            {"batch_size": 0},
            {"learning_rate": 0.0},
            {"epochs": 0},
            {"min_frequency": 0},
            {"validation_fraction": 1.5},
            {"validation_fraction": -0.1},
            {"seed": 1.5},
            {"weight_decay": -1.0},
            {"clip_norm": 0.0},
            {"epochs": True},
        ]
        for bad in invalid:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    TrainingConfig.from_mapping(bad)
        with self.assertRaises(TypeError):
            TrainingConfig.from_mapping(["not", "mapping"])  # type: ignore[arg-type]

    def test_end_to_end_training_saves_loadable_model(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            directory = Path(temp_dir)
            config = _tiny_config()
            trainer = Trainer(config)
            events: list[dict] = []
            result = trainer.train(
                corpus_text=_tiny_corpus(),
                progress_callback=events.append,
                save=True,
                models_dir=directory,
            )

            self.assertIs(trainer.last_result, result)
            self.assertEqual(result.history.epochs, [1, 2, 3])
            self.assertEqual(len(result.history.train_loss), 3)
            self.assertEqual(len(result.history.val_loss), 3)
            self.assertEqual(len(result.history.train_top1), 3)
            self.assertEqual(len(result.history.val_top3), 3)
            self.assertEqual(len(result.train_dataset) + len(result.validation_dataset), 72 - 12)
            self.assertGreater(len(result.validation_dataset), 0)
            self.assertFalse(result.metrics["validation_used_train_fallback"])
            for key in (
                "final_train_loss",
                "final_validation_loss",
                "validation_loss",
                "training_loss",
                "top1_accuracy",
                "top3_accuracy",
                "train_top1_accuracy",
                "train_top3_accuracy",
                "perplexity",
                "best_validation_loss",
                "best_epoch",
                "epochs_completed",
                "vocab_size",
                "num_train_examples",
                "num_validation_examples",
                "duration_seconds",
            ):
                self.assertIn(key, result.metrics)
            self.assertEqual(result.metrics["epochs_completed"], 3)
            self.assertEqual(result.metrics["vocab_size"], len(result.vocabulary))
            self.assertTrue(np.isfinite(result.metrics["final_train_loss"]))
            self.assertTrue(np.isfinite(result.metrics["final_validation_loss"]))
            self.assertTrue(np.isfinite(result.metrics["best_validation_loss"]))
            self.assertGreaterEqual(result.metrics["top3_accuracy"], result.metrics["top1_accuracy"])

            epoch_events = [e for e in events if e.get("event") == "epoch"]
            done_events = [e for e in events if e.get("event") == "done"]
            self.assertEqual(len(epoch_events), 3)
            self.assertEqual(len(done_events), 1)
            self.assertEqual([e["epoch"] for e in epoch_events], [1, 2, 3])
            self.assertAlmostEqual(epoch_events[-1]["progress"], 1.0)
            self.assertIn("val_top3_accuracy", epoch_events[0])
            self.assertIn("metrics", done_events[0])

            npz_path = directory / MODEL_WEIGHTS_NAME
            meta_path = directory / MODEL_META_NAME
            self.assertTrue(npz_path.is_file())
            self.assertTrue(meta_path.is_file())
            self.assertEqual(result.model_paths, [str(npz_path), str(meta_path)])
            metadata = json.loads(meta_path.read_text(encoding="utf-8"))
            self.assertEqual(metadata["schema_version"], MODEL_SCHEMA_VERSION)
            self.assertEqual(metadata["vocabulary"], result.vocabulary.itos)
            self.assertEqual(metadata["config"]["epochs"], 3)
            self.assertEqual(metadata["metrics"]["top1_accuracy"], result.metrics["top1_accuracy"])
            self.assertEqual(metadata["history"]["epochs"], [1, 2, 3])
            self.assertEqual(metadata["dataset"]["num_train_examples"], len(result.train_dataset))
            self.assertIn("corpus_source", metadata)

            loaded = load_model_from_dir(directory, top_k=3)
            predictions = loaded.predict("the cat")
            self.assertEqual(len(predictions), 3)
            expected_words = set(result.vocabulary.word_tokens)
            self.assertTrue(all(p.word in expected_words for p in predictions))
            self.assertNotIn(".", [p.word for p in predictions])
            self.assertTrue(
                all(p.word not in result.vocabulary.special_tokens for p in predictions)
            )
            self.assertEqual(loaded.metadata["metrics"]["epochs_completed"], 3)

            payload = result.to_dict()
            self.assertEqual(payload["vocabulary_size"], len(result.vocabulary))
            self.assertEqual(payload["config"]["epochs"], 3)
            self.assertIn("history", payload)

    def test_training_is_deterministic_for_same_seed(self) -> None:
        config = _tiny_config(epochs=2)
        first = Trainer(config).train(corpus_text=_tiny_corpus())
        second = Trainer(config).train(corpus_text=_tiny_corpus())
        first_history = first.history.to_dict()
        second_history = second.history.to_dict()
        first_history.pop("duration_seconds")
        second_history.pop("duration_seconds")
        self.assertEqual(first_history, second_history)
        for key in ("final_train_loss", "final_validation_loss", "top1_accuracy", "top3_accuracy"):
            self.assertEqual(first.metrics[key], second.metrics[key])
        for name in first.model.params:
            np.testing.assert_array_equal(first.model.params[name], second.model.params[name])
        # A different seed produces different initial/trained weights.
        third = Trainer(_tiny_config(epochs=2, seed=99)).train(corpus_text=_tiny_corpus())
        self.assertFalse(np.array_equal(first.model.params["E"], third.model.params["E"]))

    def test_should_stop_ends_training_early(self) -> None:
        config = _tiny_config(epochs=5)
        calls: list[int] = []

        def stop() -> bool:
            calls.append(1)
            return len(calls) > 1  # run exactly one epoch

        events: list[dict] = []
        result = Trainer(config).train(
            corpus_text=_tiny_corpus(), should_stop=stop, progress_callback=events.append
        )
        self.assertEqual(result.history.epochs, [1])
        self.assertEqual(result.metrics["epochs_completed"], 1)
        self.assertEqual(result.metrics["configured_epochs"], 5)
        self.assertEqual(len([e for e in events if e["event"] == "epoch"]), 1)
        self.assertEqual(len([e for e in events if e["event"] == "done"]), 1)

        stopped_immediately = Trainer(_tiny_config(epochs=3)).train(
            corpus_text=_tiny_corpus(), should_stop=lambda: True
        )
        self.assertEqual(stopped_immediately.metrics["epochs_completed"], 0)
        self.assertEqual(stopped_immediately.history.epochs, [0])
        self.assertTrue(np.isfinite(stopped_immediately.metrics["final_train_loss"]))

    def test_trainer_input_errors_are_clear(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            missing = Path(temp_dir) / "does_not_exist.txt"
            with self.assertRaises(FileNotFoundError):
                Trainer(_tiny_config()).train(corpus_path=missing)
        with self.assertRaises(ValueError):
            Trainer(_tiny_config()).train(corpus_text="# comment only\n\n")
        with self.assertRaises(ValueError):
            Trainer(_tiny_config()).train(corpus_text="")
        with self.assertRaises(ValueError):
            # Every token is below the min_frequency threshold.
            Trainer(_tiny_config(min_frequency=99)).train(corpus_text="one two three only once.")

    def test_trainer_prepare_corpus_vocabulary_and_splits(self) -> None:
        trainer = Trainer(_tiny_config())
        vocabulary, train_dataset, validation_dataset = trainer.prepare_corpus(
            corpus_text=_tiny_corpus()
        )
        self.assertIn("the", vocabulary)
        self.assertIn("cat", vocabulary)
        self.assertIn("dog", vocabulary)
        self.assertNotIn(".", vocabulary.word_tokens)
        self.assertEqual(len(trainer.sentences), 10)
        self.assertEqual(len(train_dataset), 48)
        self.assertEqual(len(validation_dataset), 12)
        self.assertGreater(len(train_dataset), 0)
        self.assertGreater(len(validation_dataset), 0)
        # Dataset targets are word tokens only, never punctuation/special tokens.
        for dataset in (train_dataset, validation_dataset):
            target_tokens = {vocabulary.token(int(t)) for t in dataset.targets}
            self.assertTrue(all(token in vocabulary.word_tokens for token in target_tokens))

    def test_repeated_sentences_stay_in_training_and_not_validation(self) -> None:
        repeated = "Sir rasool baksh viva la raha han maghanim gr sa contact kr ka repor submit krwa dan allahafiz."
        unique_lines = [
            f"The {adjective} team checked section {number} before lunch."
            for number, adjective in enumerate(
                ["red", "blue", "green", "calm", "bright", "quiet", "steady", "early", "local", "final"],
                start=1,
            )
        ]
        corpus_text = "\n".join([repeated] * 30 + unique_lines)
        trainer = Trainer(_tiny_config(validation_fraction=0.2, seed=3))
        sentences = [
            sentence
            for sentence in trainer.tokenizer.tokenize_sentences(corpus_text)
            if sentence
        ]
        train_sentences, validation_sentences = trainer._split_tokenized_sentences(sentences)
        repeated_tokens = trainer.tokenizer.tokenize(repeated)
        self.assertEqual(sum(s == repeated_tokens for s in train_sentences), 30)
        self.assertEqual(sum(s == repeated_tokens for s in validation_sentences), 0)
        self.assertGreater(len(validation_sentences), 0)
        self.assertEqual(
            {tuple(s) for s in train_sentences} & {tuple(s) for s in validation_sentences},
            set(),
        )
        vocabulary, train_dataset, validation_dataset = trainer.prepare_corpus(
            corpus_text=corpus_text
        )
        self.assertGreater(len(train_dataset), 0)
        self.assertGreater(len(validation_dataset), 0)
        self.assertEqual(
            {tuple(s) for s in train_sentences} & {tuple(s) for s in validation_sentences},
            set(),
        )
        self.assertIn("sir", vocabulary)


if __name__ == "__main__":
    unittest.main()
