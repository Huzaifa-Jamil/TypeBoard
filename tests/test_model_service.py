"""Unit tests for :mod:`app.model_service` (isolated, offline, fast)."""

from __future__ import annotations

import json
import math
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai import (  # noqa: E402
    MODEL_META_NAME,
    MODEL_WEIGHTS_NAME,
    NeuralLanguageModel,
    Prediction,
    TrainingResult,
    Vocabulary,
    is_word_token,
    save_model,
)
from app.model_service import LOGGER_NAME, ModelService  # noqa: E402
from app.paths import AppPaths  # noqa: E402
from app.settings import Settings, load_default_config  # noqa: E402


TINY_CORPUS = "\n".join(
    [
        "the cat sat on the mat.",
        "the dog sat on the mat.",
        "the cat ran to the door.",
        "the dog ran to the door.",
        "a cat sat on a mat.",
        "a dog sat on a mat.",
        "the bird flew over the tree.",
        "the bird sang in the tree.",
        "a boy read a book.",
        "a girl read a book.",
        "the cat and the dog sat.",
        "the boy and the girl ran.",
    ]
)


def _make_settings(
    paths: AppPaths,
    *,
    context_length: int = 2,
    epochs: int = 2,
    top_k: int = 3,
) -> Settings:
    """Create tiny but valid Settings so tests train in milliseconds."""
    defaults = load_default_config(paths)
    defaults = json.loads(json.dumps(defaults))  # deep copy
    defaults.setdefault("model", {}).update(
        {
            "context_length": context_length,
            "embedding_dim": 8,
            "hidden_dim": 16,
            "batch_size": 8,
            "learning_rate": 0.02,
            "epochs": epochs,
            "min_frequency": 1,
            "validation_fraction": 0.2,
            "seed": 3,
        }
    )
    defaults.setdefault("prediction", {}).update(
        {
            "top_k": top_k,
            "context_length_min": 1,
            "context_length_max": 8,
            "top_k_min": 1,
            "top_k_max": 10,
        }
    )
    return Settings(defaults=defaults, context_length=context_length, top_k=top_k)


class ModelServiceTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

        # Isolated bundle with empty data/models folders so tests never
        # accidentally pick up the project's bundled model unless intended.
        self.bundle = self.root / "bundle"
        (self.bundle / "data").mkdir(parents=True)
        (self.bundle / "models").mkdir(parents=True)
        self.user = self.root / "user"

        self.paths = AppPaths(bundle=self.bundle, user=self.user)
        self.settings = _make_settings(self.paths)
        self.service = ModelService(self.paths, self.settings)

        self.corpus_path = self.root / "tiny_corpus.txt"
        self.corpus_path.write_text(TINY_CORPUS, encoding="utf-8")

    # ----------------------------------------------------------------- helpers
    def _copy_bundled_model(self, directory: Path) -> tuple[Path, Path]:
        directory.mkdir(parents=True, exist_ok=True)
        weights = directory / MODEL_WEIGHTS_NAME
        meta = directory / MODEL_META_NAME
        shutil.copyfile(ROOT / "models" / MODEL_WEIGHTS_NAME, weights)
        shutil.copyfile(ROOT / "models" / MODEL_META_NAME, meta)
        return weights, meta

    def _assert_finite_metrics(self, metrics: dict) -> None:
        for key in (
            "final_train_loss",
            "final_validation_loss",
            "top1_accuracy",
            "top3_accuracy",
            "perplexity",
        ):
            self.assertIn(key, metrics)
            self.assertTrue(
                math.isfinite(float(metrics[key])),
                f"{key} is not finite: {metrics[key]!r}",
            )

    # ---------------------------------------------------------- initial state
    def test_initial_state_and_properties(self) -> None:
        service = self.service
        self.assertIsNone(service.predictor)
        self.assertFalse(service.is_loaded)
        self.assertIsNone(service.model_context_length)
        self.assertIsNone(service.error)
        self.assertIsNone(service.warning)
        self.assertEqual(service.metadata, {})
        self.assertIsNone(service.weights_path)
        self.assertIsNone(service.meta_path)
        self.assertIsNone(service._context_length)
        status = service.describe_status()
        self.assertFalse(status["loaded"])
        self.assertIsNone(status["context_length"])
        self.assertEqual(status["metrics"], {})

    # -------------------------------------------------------- missing / corrupt
    def test_missing_model_returns_false_with_friendly_error(self) -> None:
        with self.assertLogs(LOGGER_NAME, level="WARNING") as logs:
            loaded = self.service.load()

        self.assertFalse(loaded)
        self.assertFalse(self.service.is_loaded)
        self.assertIsNone(self.service.predictor)
        self.assertEqual(self.service.metadata, {})
        self.assertIsNone(self.service.weights_path)
        self.assertIsNone(self.service.meta_path)
        self.assertIsNone(self.service.model_context_length)
        self.assertIsNone(self.service.warning)
        self.assertIsNotNone(self.service.error)
        self.assertIn("No trained model", self.service.error)
        self.assertIn("train", self.service.error.lower())
        self.assertTrue(
            any("Could not load model from" in line for line in logs.output),
            logs.output,
        )

    def test_corrupt_weights_and_metadata_fail_cleanly_and_clear_state(self) -> None:
        user_models = self.paths.user_models_dir
        weights, meta = self._copy_bundled_model(user_models)

        # Sanity: a valid user model loads without warning/error.
        self.assertTrue(self.service.load())
        self.assertTrue(self.service.is_loaded)
        self.assertIsNone(self.service.error)
        self.assertIsNone(self.service.warning)

        # Corrupt plain-text weights.
        weights.write_text("this is not a valid weights file\n", encoding="utf-8")
        with self.assertLogs(LOGGER_NAME, level="WARNING") as logs:
            self.assertFalse(self.service.load())
        self.assertFalse(self.service.is_loaded)
        self.assertIsNone(self.service.predictor)
        self.assertEqual(self.service.metadata, {})
        self.assertIsNone(self.service.weights_path)
        self.assertIsNone(self.service.meta_path)
        self.assertIsNone(self.service.model_context_length)
        self.assertIsNone(self.service.warning)
        self.assertIsNotNone(self.service.error)
        self.assertIn("corrupt or incompatible", self.service.error)
        self.assertTrue(
            any("Could not load model from" in line for line in logs.output),
            logs.output,
        )

        # Restore valid weights, then corrupt the metadata JSON.
        self._copy_bundled_model(user_models)
        self.assertTrue(self.service.load())
        self.assertIsNone(self.service.error)
        meta.write_text("{ definitely not valid json", encoding="utf-8")
        with self.assertLogs(LOGGER_NAME, level="WARNING") as logs:
            self.assertFalse(self.service.load())
        self.assertFalse(self.service.is_loaded)
        self.assertIsNone(self.service.predictor)
        self.assertEqual(self.service.metadata, {})
        self.assertIsNone(self.service.weights_path)
        self.assertIsNone(self.service.meta_path)
        self.assertIsNone(self.service.model_context_length)
        self.assertIn("corrupt or incompatible", self.service.error)
        self.assertIn("JSON", self.service.error)
        self.assertTrue(
            any("not valid JSON" in line or "Could not load model from" in line for line in logs.output),
            logs.output,
        )

    # ---------------------------------------------------------- bundled model
    def test_bundled_model_loads_and_predicts_word_tokens(self) -> None:
        paths = AppPaths(bundle=ROOT, user=self.root / "bundled_user")
        settings = _make_settings(paths, context_length=3)
        service = ModelService(paths, settings)

        self.assertTrue(service.load())
        self.assertTrue(service.is_loaded)
        self.assertIsNotNone(service.predictor)
        self.assertIsNone(service.error)
        # The missing user model falls back to the bundled model with a warning.
        self.assertIsNotNone(service.warning)
        self.assertIn("fallback", service.warning.lower())
        self.assertEqual(service.weights_path, ROOT / "models" / MODEL_WEIGHTS_NAME)
        self.assertEqual(service.meta_path, ROOT / "models" / MODEL_META_NAME)
        self.assertEqual(service.model_context_length, 3)
        self.assertEqual(service.metadata["context_length"], 3)
        self.assertIn("vocabulary", service.metadata)
        self.assertIn("metrics", service.metadata)

        predictions = service.predict("The cat")
        self.assertEqual(len(predictions), 3)
        self.assertTrue(all(isinstance(item, Prediction) for item in predictions))
        for item in predictions:
            self.assertTrue(is_word_token(item.word), item.word)
            self.assertNotIn(item.word, {"<PAD>", "<UNK>", "<BOS>"})
            self.assertNotIn(item.word, ".,!?;:")
            self.assertTrue(0.0 <= item.probability <= 1.0)
        probabilities = [item.probability for item in predictions]
        self.assertEqual(probabilities, sorted(probabilities, reverse=True))

    def test_load_top_k_predict_top_k_and_reload_alias(self) -> None:
        paths = AppPaths(bundle=ROOT, user=self.root / "topk_user")
        settings = _make_settings(paths, top_k=3)
        service = ModelService(paths, settings)

        self.assertTrue(service.load(top_k=2))
        self.assertEqual(service.predictor.top_k, 2)
        self.assertEqual(len(service.predict("the cat")), 2)
        self.assertEqual(len(service.predict("the cat", top_k=4)), 4)
        # Invalid top_k falls back safely; oversized top_k is clamped to top_k_max.
        self.assertEqual(len(service.predict("the cat", top_k=0)), 2)
        self.assertEqual(len(service.predict("the cat", top_k="bad")), 2)  # type: ignore[arg-type]
        self.assertEqual(len(service.predict("the cat", top_k=999)), 10)

        self.assertTrue(service.reload(top_k=1))
        self.assertEqual(service.predictor.top_k, 1)
        self.assertEqual(len(service.predict("the cat")), 1)

    def test_corrupt_user_model_falls_back_to_bundled_with_warning(self) -> None:
        user_models = self.paths.user_models_dir
        weights, _ = self._copy_bundled_model(user_models)
        weights.write_text("corrupted weights\n", encoding="utf-8")

        paths = AppPaths(bundle=ROOT, user=self.user)
        service = ModelService(paths, self.settings)
        with self.assertLogs(LOGGER_NAME, level="WARNING") as logs:
            self.assertTrue(service.load())

        self.assertTrue(service.is_loaded)
        self.assertIsNone(service.error)
        self.assertIsNotNone(service.warning)
        self.assertIn("fallback", service.warning.lower())
        self.assertEqual(service.weights_path, ROOT / "models" / MODEL_WEIGHTS_NAME)
        self.assertEqual(service.meta_path, ROOT / "models" / MODEL_META_NAME)
        self.assertEqual(service.model_context_length, 3)
        self.assertTrue(
            any("Could not load model from" in line for line in logs.output),
            logs.output,
        )
        predictions = service.predict("the cat")
        self.assertEqual(len(predictions), 3)
        self.assertTrue(all(is_word_token(item.word) for item in predictions))

    # ---------------------------------------------------------- safe predict
    def test_predict_is_safe_when_unloaded_or_predictor_fails(self) -> None:
        for text in ("hello", None, ["the", "cat"], ""):
            self.assertEqual(self.service.predict(text), [])
            self.assertEqual(self.service.predict(text, top_k=0), [])
        self.assertFalse(self.service.is_loaded)

        class Boom:
            top_k = 3

            def predict(self, text, top_k=None):
                raise RuntimeError("boom")

        self.service.predictor = Boom()  # type: ignore[assignment]
        with self.assertLogs(LOGGER_NAME, level="ERROR") as logs:
            self.assertEqual(self.service.predict("anything"), [])
        self.assertTrue(
            any("Next-word prediction failed" in line for line in logs.output),
            logs.output,
        )

        class Mixed:
            top_k = 5

            def predict(self, text, top_k=None):
                return [
                    Prediction("<UNK>", 0.5, 1),
                    Prediction("!", 0.3, 2),
                    Prediction("cat", 0.2, 3),
                ]

        self.service.predictor = Mixed()  # type: ignore[assignment]
        self.assertEqual([p.word for p in self.service.predict("x")], ["cat"])

    # --------------------------------------------------------------- training
    def test_online_training_learns_words_missing_from_vocabulary(self) -> None:
        self.service.train(self.corpus_path, epochs=1)
        predictor = self.service.predictor
        self.assertIsNotNone(predictor)
        vocabulary = predictor.vocabulary
        model = predictor.model
        new_word = "zorblatt"
        self.assertNotIn(new_word, vocabulary)

        old_embedding_shape = model.params["E"].shape
        old_output_shape = model.params["W2"].shape
        old_bias_shape = model.params["b2"].shape

        steps = self.service.online_train_on_tokens(["the", "cat", new_word], start_index=2)
        self.assertEqual(steps, 1)
        self.assertEqual(self.service.online_updates, 1)
        self.assertIn(new_word, vocabulary)
        self.assertEqual(model.vocab_size, len(vocabulary))
        self.assertEqual(model.params["E"].shape, (old_embedding_shape[0] + 1, old_embedding_shape[1]))
        self.assertEqual(model.params["W2"].shape, (old_output_shape[0], old_output_shape[1] + 1))
        self.assertEqual(model.params["b2"].shape, (old_bias_shape[0] + 1,))

        predictions = self.service.predict("the cat")
        self.assertTrue(all(is_word_token(item.word) for item in predictions))

        # The grown model must save and load back with the new vocabulary.
        self.service.save_weights_to_user_dir()
        self.assertTrue(self.service.load())
        self.assertIn(new_word, self.service.predictor.vocabulary)

    def test_predict_never_suggests_the_word_being_typed(self) -> None:
        self.service.train(self.corpus_path, epochs=1)
        baseline = self.service.predict("the cat", top_k=1)
        self.assertTrue(baseline)
        current = baseline[0].word

        suggestions = self.service.predict(f"the cat {current}", top_k=5)
        self.assertNotIn(current, [item.word for item in suggestions])

    def test_fresh_personal_model_starts_empty_and_grows_while_typing(self) -> None:
        predictor = self.service.start_fresh_personal_model()
        self.assertEqual(len(predictor.vocabulary), 3)  # special tokens only
        self.assertEqual(predictor.vocabulary.word_tokens, [])
        self.assertEqual(self.service.predict("hello"), [])

        typed = ["hello", "huzaifa", "how", "are"]
        steps = self.service.online_train_on_tokens(typed, start_index=0)
        self.assertEqual(steps, len(typed))
        self.assertEqual(predictor.vocabulary.word_tokens, typed)
        self.assertEqual(predictor.model.vocab_size, len(predictor.vocabulary))

        suggestions = self.service.predict("hello huzaifa ", top_k=5)
        self.assertNotIn("huzaifa", [item.word for item in suggestions])

        # The personal model is persisted and reloadable.
        self.service.save_weights_to_user_dir()
        self.assertTrue((self.paths.user_models_dir / MODEL_WEIGHTS_NAME).is_file())
        self.assertTrue(self.service.load())
        self.assertIn("huzaifa", self.service.predictor.vocabulary)

    def test_train_tiny_corpus_saves_text_artifacts_and_reloads(self) -> None:
        events: list[dict] = []
        result = self.service.train(self.corpus_path, progress_callback=events.append)
        self.assertIsInstance(result, TrainingResult)

        user_models = self.paths.user_models_dir
        weights = user_models / MODEL_WEIGHTS_NAME
        meta = user_models / MODEL_META_NAME
        self.assertTrue(weights.is_file())
        self.assertTrue(meta.is_file())
        self.assertFalse((user_models / "model.npz").exists())

        weights_text = weights.read_text(encoding="utf-8")
        self.assertTrue(weights_text.startswith("# TypeBoard ANN plain-text weights file"))
        metadata = json.loads(meta.read_text(encoding="utf-8"))
        self.assertEqual(metadata["weights_format"], "text")
        self.assertEqual(metadata["weights_file"], MODEL_WEIGHTS_NAME)
        self.assertEqual(metadata["config"]["epochs"], 2)
        self.assertEqual(metadata["config"]["context_length"], 2)
        self.assertEqual(metadata["config"]["embedding_dim"], 8)
        self.assertEqual(metadata["config"]["hidden_dim"], 16)
        self.assertEqual(metadata["config"]["seed"], 3)
        self.assertEqual(metadata["hidden_dim"], 16)
        self._assert_finite_metrics(metadata["metrics"])
        self._assert_finite_metrics(result.metrics)
        self.assertEqual(result.metrics["epochs_completed"], 2)
        self.assertEqual(len(result.history.epochs), 2)
        self.assertGreater(result.metrics["num_train_examples"], 0)
        self.assertGreaterEqual(
            result.metrics["top3_accuracy"], result.metrics["top1_accuracy"]
        )

        self.assertTrue(self.service.is_loaded)
        self.assertIsNotNone(self.service.predictor)
        self.assertIsNone(self.service.error)
        self.assertIsNone(self.service.warning)
        self.assertEqual(self.service.weights_path, weights)
        self.assertEqual(self.service.meta_path, meta)
        self.assertEqual(self.service.model_context_length, 2)
        self.assertEqual(self.service.metadata["config"]["epochs"], 2)

        predictions = self.service.predict("the cat")
        self.assertGreater(len(predictions), 0)
        self.assertLessEqual(len(predictions), 3)
        for item in predictions:
            self.assertTrue(is_word_token(item.word), item.word)
            self.assertTrue(0.0 <= item.probability <= 1.0)
        probabilities = [item.probability for item in predictions]
        self.assertEqual(probabilities, sorted(probabilities, reverse=True))

        epoch_events = [event for event in events if event.get("event") == "epoch"]
        done_events = [event for event in events if event.get("event") == "done"]
        self.assertEqual(len(epoch_events), 2)
        self.assertEqual(len(done_events), 1)
        self.assertEqual(done_events[0]["metrics"]["epochs_completed"], 2)

    def test_training_uses_settings_context_length_and_epochs_override(self) -> None:
        settings = _make_settings(self.paths, context_length=4, epochs=2)
        service = ModelService(self.paths, settings)
        result = service.train(self.corpus_path, epochs=1)

        self.assertEqual(result.config.context_length, 4)
        self.assertEqual(result.config.epochs, 1)
        self.assertEqual(len(result.history.epochs), 1)
        self.assertTrue(service.is_loaded)
        self.assertEqual(service.model_context_length, 4)
        self.assertEqual(service.predictor.context_length, 4)

        meta = json.loads(
            (self.paths.user_models_dir / MODEL_META_NAME).read_text(encoding="utf-8")
        )
        self.assertEqual(meta["context_length"], 4)
        self.assertEqual(meta["config"]["context_length"], 4)
        self.assertEqual(meta["training"]["context_length"], 4)
        self.assertEqual(meta["config"]["epochs"], 1)
        self.assertEqual(meta["metrics"]["epochs_completed"], 1)
        self.assertEqual(meta["vocab_size"], service.predictor.vocab_size)

    def test_training_with_external_models_dir_reloads_new_model(self) -> None:
        external = self.root / "external_models"
        self.service.train(self.corpus_path, epochs=1, models_dir=external)

        self.assertTrue((external / MODEL_WEIGHTS_NAME).is_file())
        self.assertTrue((external / MODEL_META_NAME).is_file())
        self.assertFalse((self.paths.user_models_dir / MODEL_WEIGHTS_NAME).exists())
        self.assertTrue(self.service.is_loaded)
        self.assertIsNone(self.service.error)
        self.assertEqual(self.service.weights_path, external / MODEL_WEIGHTS_NAME)
        self.assertEqual(self.service.meta_path, external / MODEL_META_NAME)
        self.assertEqual(self.service.metadata["config"]["epochs"], 1)
        self.assertEqual(self.service.model_context_length, 2)

    def test_invalid_epochs_override_raises_and_does_not_train(self) -> None:
        for bad in (0, -1, True, 1.5, "2"):
            with self.subTest(epochs=bad):
                with self.assertLogs(LOGGER_NAME, level="ERROR"):
                    with self.assertRaises(ValueError):
                        self.service.train(self.corpus_path, epochs=bad)  # type: ignore[arg-type]
        self.assertFalse(self.paths.user_models_dir.exists())
        self.assertFalse(self.service.is_loaded)

    def test_training_failure_propagates_after_logging(self) -> None:
        missing = self.root / "missing_corpus.txt"
        with self.assertLogs(LOGGER_NAME, level="ERROR") as logs:
            with self.assertRaises(FileNotFoundError):
                self.service.train(corpus_path=missing)
        self.assertTrue(
            any("ANN training failed" in line for line in logs.output), logs.output
        )
        self.assertFalse(self.service.is_loaded)

        invalid = self.root / "comments_only.txt"
        invalid.write_text("# comment only\n\n# another comment\n", encoding="utf-8")
        with self.assertLogs(LOGGER_NAME, level="ERROR"):
            with self.assertRaises(ValueError):
                self.service.train(corpus_path=invalid)
        self.assertFalse((self.paths.user_models_dir / MODEL_WEIGHTS_NAME).exists())
        self.assertFalse((self.paths.user_models_dir / MODEL_META_NAME).exists())

    # ---------------------------------------------------------- legacy artifacts
    def test_loads_legacy_npz_weights_and_reports_paths(self) -> None:
        vocabulary = Vocabulary(["the", "cat", "sat", "on", "mat"])
        model = NeuralLanguageModel(
            vocab_size=len(vocabulary),
            context_length=2,
            embedding_dim=8,
            hidden_dim=16,
            seed=5,
        )
        user_models = self.paths.user_models_dir
        npz_path, meta_path = save_model(
            model,
            vocabulary,
            config={
                "context_length": 2,
                "embedding_dim": 8,
                "hidden_dim": 16,
                "seed": 5,
            },
            weights_path=user_models / "model.npz",
            meta_path=user_models / MODEL_META_NAME,
        )
        self.assertTrue(npz_path.read_bytes().startswith(b"PK"))
        self.assertTrue(self.service.load(top_k=2))
        self.assertTrue(self.service.is_loaded)
        self.assertEqual(self.service.weights_path, npz_path)
        self.assertEqual(self.service.meta_path, meta_path)
        self.assertIsNone(self.service.error)
        self.assertIsNone(self.service.warning)
        self.assertEqual(self.service.model_context_length, 2)

        predictions = self.service.predict("the cat")
        self.assertEqual(len(predictions), 2)
        for item in predictions:
            self.assertIn(item.word, vocabulary.word_tokens)

    # ----------------------------------------------------------- corpus import
    def test_import_corpus_validates_sanitizes_and_avoids_overwrite(self) -> None:
        source_dir = self.root / "incoming"
        source_dir.mkdir()
        source = source_dir / "my notes (1).txt"
        content = "# header comment\nthe cat sat on the mat.\n"
        source.write_bytes(content.encode("utf-8"))

        destination = self.service.import_corpus(source)
        self.assertTrue(destination.is_file())
        self.assertEqual(destination.parent, self.paths.user_corpus_dir)
        self.assertTrue(destination.name.startswith("my_notes"))
        self.assertNotIn(" ", destination.name)
        self.assertNotIn("(", destination.name)
        self.assertEqual(destination.read_bytes(), content.encode("utf-8"))

        second = self.service.import_corpus(str(source))
        self.assertNotEqual(second, destination)
        self.assertEqual(second.parent, self.paths.user_corpus_dir)
        self.assertTrue(second.stem.startswith(destination.stem))
        self.assertEqual(second.read_bytes(), content.encode("utf-8"))
        self.assertEqual(destination.read_bytes(), content.encode("utf-8"))

        # Filename sanitization blocks traversal and Windows device names.
        self.assertEqual(
            ModelService._sanitize_corpus_filename("..\\..\\evil.txt"), "evil.txt"
        )
        self.assertEqual(
            ModelService._sanitize_corpus_filename("../../etc/passwd"), "passwd"
        )
        self.assertEqual(
            ModelService._sanitize_corpus_filename("CON.txt"), "_CON.txt"
        )

        nested = source_dir / "sub" / ".." / "evil.txt"
        nested.write_text("the cat sat on the mat.\n", encoding="utf-8")
        evil_dest = self.service.import_corpus(nested)
        self.assertEqual(evil_dest.parent, self.paths.user_corpus_dir)
        self.assertEqual(evil_dest.name, "evil.txt")

    def test_import_corpus_rejects_invalid_sources(self) -> None:
        with self.assertRaises(FileNotFoundError):
            self.service.import_corpus(self.root / "does_not_exist.txt")

        directory = self.root / "a_directory"
        directory.mkdir()
        with self.assertRaises(ValueError):
            self.service.import_corpus(directory)

        non_utf8 = self.root / "bad_utf8.txt"
        non_utf8.write_bytes(b"\xff\xfe\x00\x01")
        with self.assertRaises(ValueError):
            self.service.import_corpus(non_utf8)

        comments = self.root / "comments.txt"
        comments.write_text("# only comments\n# nothing else\n\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            self.service.import_corpus(comments)

        punctuation_only = self.root / "punctuation.txt"
        punctuation_only.write_text("... !!! ???\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            self.service.import_corpus(punctuation_only)

        with self.assertRaises(ValueError):
            self.service.import_corpus(None)  # type: ignore[arg-type]

        self.assertFalse(self.paths.user_corpus_dir.exists())

    # ------------------------------------------------------------ default corpus
    def test_default_corpus_path_prefers_bundled_then_falls_back(self) -> None:
        bundled_corpus = self.paths.bundled_data_dir / "corpus.txt"
        bundled_corpus.write_text(TINY_CORPUS, encoding="utf-8")
        self.assertEqual(self.service.default_corpus_path(), bundled_corpus)

        bundled_corpus.unlink()
        self.paths.user_data_dir.mkdir(parents=True, exist_ok=True)
        self.paths.user_corpus_file.write_text(TINY_CORPUS, encoding="utf-8")
        with mock.patch(
            "app.model_service.ai.default_corpus_path",
            return_value=self.root / "absent_ai_default.txt",
        ):
            self.assertEqual(
                self.service.default_corpus_path(), self.paths.user_corpus_file
            )

        self.paths.user_corpus_file.unlink()
        with mock.patch(
            "app.model_service.ai.default_corpus_path",
            side_effect=RuntimeError("no ai default"),
        ):
            self.assertEqual(self.service.default_corpus_path(), bundled_corpus)


if __name__ == "__main__":
    unittest.main()
