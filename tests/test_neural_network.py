"""Unit tests for the from-scratch NumPy next-word ANN and optimizer."""

from __future__ import annotations

import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai.dataset import Dataset, build_examples  # noqa: E402
from ai.metrics import (  # noqa: E402
    evaluate_model,
    mean_cross_entropy,
    perplexity,
    perplexity_from_loss,
    rank_predictions,
    top1_accuracy,
    top3_accuracy,
    top_k_accuracy,
)
from ai.neural_network import (  # noqa: E402
    NeuralLanguageModel,
    cross_entropy,
    cross_entropy_from_logits,
    log_softmax,
    relu,
    softmax,
)
from ai.optimizer import Adam  # noqa: E402
from ai.vocabulary import Vocabulary  # noqa: E402


class MathAndLossTests(unittest.TestCase):
    def test_relu(self) -> None:
        np.testing.assert_array_equal(relu(np.array([-2.0, 0.0, 3.0])), np.array([0.0, 0.0, 3.0]))

    def test_softmax_rows_sum_to_one_and_are_stable(self) -> None:
        logits = np.array([[1000.0, 1001.0, 999.0], [0.0, 0.0, 0.0], [-5.0, 0.0, 5.0]])
        probs = softmax(logits)
        self.assertEqual(probs.shape, logits.shape)
        self.assertTrue(np.all(np.isfinite(probs)))
        np.testing.assert_allclose(probs.sum(axis=1), np.ones(3), atol=1e-12)
        self.assertTrue(np.all(probs >= 0.0))
        np.testing.assert_allclose(probs[1], [1 / 3, 1 / 3, 1 / 3], atol=1e-12)

    def test_log_softmax_matches_log_of_softmax(self) -> None:
        logits = np.array([[1.0, 2.0, 3.0], [-2.0, 0.0, 2.0]])
        np.testing.assert_allclose(log_softmax(logits), np.log(softmax(logits)), atol=1e-12)
        np.testing.assert_allclose(np.exp(log_softmax(logits)).sum(axis=1), np.ones(2), atol=1e-12)

    def test_nonfinite_or_scalar_logits_rejected(self) -> None:
        with self.assertRaises(ValueError):
            softmax(np.array([1.0, np.nan]))
        with self.assertRaises(ValueError):
            softmax(np.array([np.inf, 1.0]))
        with self.assertRaises(ValueError):
            softmax(np.array(1.0))

    def test_cross_entropy_from_logits_matches_manual_formula(self) -> None:
        logits = np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]])
        targets = np.array([2, 0])
        probs = softmax(logits)
        expected = -np.mean(np.log(probs[np.arange(2), targets]))
        value = cross_entropy_from_logits(logits, targets)
        self.assertTrue(np.isfinite(value))
        self.assertAlmostEqual(value, float(expected), places=12)
        self.assertAlmostEqual(cross_entropy(probs, targets), float(expected), places=12)

    def test_cross_entropy_clips_zero_probability(self) -> None:
        probs = np.array([[0.0, 1.0]])
        value = cross_entropy(probs, np.array([0]))
        self.assertTrue(np.isfinite(value))
        self.assertGreater(value, 0)

    def test_cross_entropy_rejects_bad_shapes_and_targets(self) -> None:
        with self.assertRaises(ValueError):
            cross_entropy_from_logits(np.zeros((2, 2)), np.array([0]))
        with self.assertRaises(ValueError):
            cross_entropy_from_logits(np.zeros((2, 2)), np.array([0, 2]))
        with self.assertRaises((ValueError, TypeError)):
            cross_entropy_from_logits(np.zeros((2, 2)), np.array([0.0, 1.0]))
        with self.assertRaises(ValueError):
            cross_entropy_from_logits(np.zeros(3), np.array([0]))
        with self.assertRaises(ValueError):
            cross_entropy_from_logits(np.zeros((0, 3)), np.zeros(0, dtype=np.int64))


class NeuralNetworkTests(unittest.TestCase):
    def _small_model(self, seed: int = 3) -> NeuralLanguageModel:
        return NeuralLanguageModel(
            vocab_size=7,
            context_length=2,
            embedding_dim=4,
            hidden_dim=5,
            seed=seed,
        )

    def test_initialization_deterministic_and_shapes(self) -> None:
        first = self._small_model(seed=9)
        second = self._small_model(seed=9)
        other = self._small_model(seed=10)
        for name in ("E", "W1", "b1", "W2", "b2"):
            np.testing.assert_array_equal(first.params[name], second.params[name])
            self.assertEqual(first.params[name].shape, second.params[name].shape)
            self.assertTrue(np.all(np.isfinite(first.params[name])))
        self.assertFalse(np.array_equal(first.params["E"], other.params["E"]))
        self.assertEqual(first.params["E"].shape, (7, 4))
        self.assertEqual(first.params["W1"].shape, (8, 5))
        self.assertEqual(first.params["b1"].shape, (5,))
        self.assertEqual(first.params["W2"].shape, (5, 7))
        self.assertEqual(first.params["b2"].shape, (7,))
        self.assertEqual(
            first.parameter_count, 7 * 4 + 8 * 5 + 5 + 5 * 7 + 7
        )

    def test_invalid_constructor_arguments(self) -> None:
        for kwargs in (
            {"vocab_size": 0},
            {"vocab_size": 5, "context_length": 0},
            {"vocab_size": 5, "embedding_dim": 0},
            {"vocab_size": 5, "hidden_dim": 0},
            {"vocab_size": True},
            {"vocab_size": 5, "seed": False},
        ):
            with self.assertRaises(ValueError):
                NeuralLanguageModel(**kwargs)  # type: ignore[arg-type]

    def test_forward_shape_and_probabilities(self) -> None:
        model = self._small_model()
        contexts = np.array([[2, 3], [4, 5], [6, 1]], dtype=np.int64)
        probs = model.forward(contexts)
        self.assertEqual(probs.shape, (3, 7))
        self.assertTrue(np.all(np.isfinite(probs)))
        self.assertTrue(np.all(probs >= 0.0))
        np.testing.assert_allclose(probs.sum(axis=1), np.ones(3), atol=1e-12)
        probs_again, logits = model.forward(contexts, return_logits=True)
        np.testing.assert_array_equal(probs, probs_again)
        np.testing.assert_allclose(probs, softmax(logits), atol=1e-12)

    def test_forward_context_validation(self) -> None:
        model = self._small_model()
        with self.assertRaises(ValueError):
            model.forward(np.zeros((2, 3), dtype=np.int64))  # wrong context length
        with self.assertRaises(ValueError):
            model.forward(np.zeros(2, dtype=np.int64))  # wrong rank
        with self.assertRaises(ValueError):
            model.forward(np.array([[7, 1]], dtype=np.int64))  # out of range
        with self.assertRaises(ValueError):
            model.forward(np.array([[-1, 1]], dtype=np.int64))  # out of range
        with self.assertRaises(TypeError):
            model.forward(np.array([[1.0, 2.0]]))  # non-integer dtype
        empty = model.forward(np.zeros((0, 2), dtype=np.int64))
        self.assertEqual(empty.shape, (0, 7))
        self.assertEqual(model.predict_top_k(np.zeros((0, 2), dtype=np.int64)), [])

    def test_loss_is_finite_and_matches_manual(self) -> None:
        model = self._small_model()
        contexts = np.array([[1, 2], [2, 1]])
        targets = np.array([3, 0])
        loss = model.loss(contexts, targets)
        probs = model.forward(contexts)
        expected = -np.mean(np.log(probs[np.arange(2), targets]))
        self.assertTrue(np.isfinite(loss))
        self.assertAlmostEqual(loss, float(expected), places=12)
        with self.assertRaises(ValueError):
            model.loss(np.zeros((0, 2), dtype=np.int64), np.zeros(0, dtype=np.int64))

    def test_gradients_have_correct_shapes_and_are_finite(self) -> None:
        model = self._small_model()
        contexts = np.array([[1, 2], [2, 2], [3, 4]])
        targets = np.array([5, 0, 6])
        loss, grads = model.loss_and_gradients(contexts, targets)
        self.assertTrue(np.isfinite(loss))
        self.assertEqual(set(grads.keys()), set(model.params.keys()))
        for name, grad in grads.items():
            self.assertEqual(grad.shape, model.params[name].shape)
            self.assertTrue(np.all(np.isfinite(grad)))
            self.assertGreater(float(np.linalg.norm(grad)), 0.0)
        backward_grads = model.backward(contexts, targets)
        for name in grads:
            np.testing.assert_allclose(grads[name], backward_grads[name], atol=1e-15)

    def test_gradients_match_numerical_finite_differences(self) -> None:
        model = self._small_model(seed=3)
        contexts = np.array([[2, 2], [3, 5]], dtype=np.int64)
        targets = np.array([1, 4], dtype=np.int64)
        _, analytic = model.loss_and_gradients(contexts, targets)

        def numeric(name: str, index: tuple[int, ...], eps: float = 1e-6) -> float:
            original = model.params[name][index]
            model.params[name][index] = original + eps
            plus = model.loss(contexts, targets)
            model.params[name][index] = original - eps
            minus = model.loss(contexts, targets)
            model.params[name][index] = original
            return (plus - minus) / (2.0 * eps)

        checks = [
            ("E", (2, 1)),  # repeated token ID accumulates embedding gradient
            ("E", (3, 0)),
            ("E", (5, 2)),
            ("W1", (0, 0)),
            ("W1", (5, 3)),
            ("b1", (2,)),
            ("W2", (1, 4)),
            ("b2", (4,)),
        ]
        for name, index in checks:
            with self.subTest(parameter=name, index=index):
                numerical = numeric(name, index)
                self.assertTrue(np.isfinite(numerical))
                self.assertAlmostEqual(analytic[name][index], numerical, delta=2e-6)

    def test_predict_top_k_excludes_ids(self) -> None:
        model = self._small_model()
        contexts = np.array([[1, 2], [3, 4]], dtype=np.int64)
        top = model.predict_top_k(contexts, k=3, exclude_ids=[0, 1, 2])
        self.assertEqual(len(top), 2)
        probs = model.forward(contexts)
        for row, items in enumerate(top):
            self.assertLessEqual(len(items), 3)
            self.assertTrue(all(token_id not in (0, 1, 2) for token_id, _ in items))
            self.assertEqual(len({token_id for token_id, _ in items}), len(items))
            probabilities = [p for _, p in items]
            self.assertEqual(probabilities, sorted(probabilities, reverse=True))
            for token_id, probability in items:
                self.assertAlmostEqual(probability, float(probs[row, token_id]), places=12)
            allowed_sorted = sorted(
                (int(i) for i in range(7) if i not in (0, 1, 2)),
                key=lambda i: (-float(probs[row, i]), i),
            )
            self.assertEqual([token_id for token_id, _ in items], allowed_sorted[:3])
        with self.assertRaises(ValueError):
            model.predict_top_k(contexts, k=0)
        # Excluding every token yields no prediction items.
        self.assertEqual(model.predict_top_k(contexts[:1], k=2, exclude_ids=range(7)), [[]])

    def test_text_weights_round_trip_and_error_handling(self) -> None:
        model = self._small_model(seed=13)
        with tempfile.TemporaryDirectory() as temp_dir:
            directory = Path(temp_dir)
            path = directory / "model_weights.txt"
            returned = model.save_text(path)
            self.assertEqual(returned, path)
            raw = path.read_text(encoding="utf-8")
            self.assertTrue(raw.startswith("# TypeBoard ANN plain-text weights file"))
            self.assertIn("# format_version: 1", raw)
            self.assertIn("# array_order: E W1 b1 W2 b2", raw)
            for section in ("[E]", "[W1]", "[b1]", "[W2]", "[b2]"):
                self.assertIn(section, raw)
            self.assertEqual(list(directory.glob("*.tmp")), [])

            loaded = NeuralLanguageModel.from_text(
                path, vocab_size=7, context_length=2, embedding_dim=4, hidden_dim=5
            )
            for name in model.params:
                np.testing.assert_allclose(loaded.params[name], model.params[name], rtol=0, atol=0)
            contexts = np.array([[1, 2], [3, 4]])
            np.testing.assert_array_equal(loaded.forward(contexts), model.forward(contexts))

            # save_weights/from_weights default to plain text for .txt paths.
            canonical = directory / "weights.txt"
            model.save_weights(canonical)
            via_dispatch = NeuralLanguageModel.from_weights(
                canonical, vocab_size=7, context_length=2, embedding_dim=4, hidden_dim=5
            )
            np.testing.assert_allclose(via_dispatch.params["W2"], model.params["W2"], atol=0)

            bad_utf8 = directory / "bad_utf8.txt"
            bad_utf8.write_bytes(b"\xff\xfe\x00")
            with self.assertRaises(ValueError):
                NeuralLanguageModel.from_text(
                    bad_utf8, vocab_size=7, context_length=2, embedding_dim=4, hidden_dim=5
                )
            with self.assertRaises(FileNotFoundError):
                NeuralLanguageModel.from_text(
                    directory / "missing.txt",
                    vocab_size=7,
                    context_length=2,
                    embedding_dim=4,
                    hidden_dim=5,
                )

            mutations = {
                "wrong_version": raw.replace("# format_version: 1", "# format_version: 99"),
                "bad_section_name": raw.replace("[b2]", "[b3]"),
                "duplicate_section": raw + "\n[E]\nshape 1 1\n1\n",
                "missing_section": raw.split("[b2]")[0],
                "bad_shape": raw.replace("shape 7 4", "shape 8 4", 1),
                "bad_number": raw.replace("shape 7 4\n", "shape 7 4\nnot-a-number ", 1),
                "nan_value": raw.replace("shape 7 4\n", "shape 7 4\nnan ", 1),
                "no_header": "1 2 3\n",
            }
            for case, content in mutations.items():
                with self.subTest(case=case):
                    candidate = directory / f"{case}.txt"
                    candidate.write_text(content, encoding="utf-8")
                    with self.assertRaises(ValueError):
                        NeuralLanguageModel.from_text(
                            candidate,
                            vocab_size=7,
                            context_length=2,
                            embedding_dim=4,
                            hidden_dim=5,
                        )

    def test_weights_dispatch_uses_npz_only_for_npz_suffix(self) -> None:
        model = self._small_model(seed=8)
        with tempfile.TemporaryDirectory() as temp_dir:
            directory = Path(temp_dir)
            text_path = directory / "w.txt"
            binary_path = directory / "w.npz"
            self.assertEqual(model.save_weights(text_path), text_path)
            self.assertEqual(model.save_weights(binary_path), binary_path)
            self.assertTrue(text_path.read_bytes().startswith(b"# TypeBoard"))
            self.assertTrue(binary_path.read_bytes().startswith(b"PK"))
            for path in (text_path, binary_path):
                loaded = NeuralLanguageModel.from_weights(
                    path, vocab_size=7, context_length=2, embedding_dim=4, hidden_dim=5
                )
                np.testing.assert_allclose(loaded.params["E"], model.params["E"], atol=0)

    def test_parameter_round_trip_and_npz_validation(self) -> None:
        model = self._small_model(seed=5)
        copied = model.get_parameters()
        copied["E"][0, 0] += 123.0
        self.assertNotEqual(model.params["E"][0, 0], copied["E"][0, 0])
        other = self._small_model(seed=6)
        other.set_parameters(model.get_parameters())
        np.testing.assert_array_equal(other.params["E"], model.params["E"])
        with self.assertRaises(ValueError):
            other.set_parameters({"E": model.params["E"]})
        bad = model.get_parameters()
        bad["b2"] = bad["b2"][:-1]
        with self.assertRaises(ValueError):
            other.set_parameters(bad)

        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "weights.npz"
            model.save_npz(path)
            loaded = NeuralLanguageModel.from_npz(
                path,
                vocab_size=7,
                context_length=2,
                embedding_dim=4,
                hidden_dim=5,
            )
            for name in model.params:
                np.testing.assert_array_equal(loaded.params[name], model.params[name])
            contexts = np.array([[1, 2]])
            np.testing.assert_array_equal(loaded.forward(contexts), model.forward(contexts))

            corrupt = Path(temp_dir) / "corrupt.npz"
            corrupt.write_bytes(b"not a real npz archive")
            with self.assertRaises(ValueError):
                NeuralLanguageModel.from_npz(
                    corrupt, vocab_size=7, context_length=2, embedding_dim=4, hidden_dim=5
                )
            missing_key = Path(temp_dir) / "missing_key.npz"
            np.savez(missing_key, E=model.params["E"])
            with self.assertRaises(ValueError):
                NeuralLanguageModel.from_npz(
                    missing_key, vocab_size=7, context_length=2, embedding_dim=4, hidden_dim=5
                )
            with self.assertRaises(FileNotFoundError):
                NeuralLanguageModel.from_npz(
                    Path(temp_dir) / "absent.npz",
                    vocab_size=7,
                    context_length=2,
                    embedding_dim=4,
                    hidden_dim=5,
                )


class OptimizerTests(unittest.TestCase):
    def test_adam_first_step_bias_correction(self) -> None:
        parameter = np.array([1.0])
        params = {"p": parameter}
        optimizer = Adam(params, learning_rate=0.01)
        optimizer.step({"p": np.array([2.0])})
        # Bias-corrected first step has magnitude approximately learning_rate.
        self.assertAlmostEqual(float(parameter[0]), 0.99, places=5)
        self.assertEqual(optimizer.t, 1)
        self.assertTrue(np.all(np.isfinite(optimizer.m["p"])))
        self.assertTrue(np.all(np.isfinite(optimizer.v["p"])))

    def test_adam_handles_zero_gradient_and_updates_in_place(self) -> None:
        parameter = np.array([2.0, -1.0])
        params = {"p": parameter}
        optimizer = Adam(params, learning_rate=0.001, weight_decay=0.0)
        optimizer.step({"p": np.zeros(2)})
        np.testing.assert_array_equal(parameter, np.array([2.0, -1.0]))
        optimizer.step({"p": np.array([0.5, -0.5])})
        self.assertLess(parameter[0], 2.0)
        self.assertGreater(parameter[1], -1.0)
        self.assertIs(params["p"], parameter)

    def test_adam_clipping_bounds_update(self) -> None:
        first = np.array([0.0])
        second = np.array([0.0])
        optimizer = Adam(
            {"a": first, "b": second}, learning_rate=0.01, clip_norm=1.0
        )
        # Unclipped global norm is sqrt(3^2 + 4^2) = 5; clipping scales by 1/5.
        optimizer.step({"a": np.array([3.0]), "b": np.array([4.0])})
        self.assertLessEqual(abs(float(first[0])), 0.0100001)
        self.assertLessEqual(abs(float(second[0])), 0.0100001)
        # Adam normalizes by the bias-corrected second moment, so each
        # coordinate decreases by approximately learning_rate after global
        # norm clipping (positive gradient means descent).
        self.assertAlmostEqual(float(first[0]), -0.01, places=5)
        self.assertAlmostEqual(float(second[0]), -0.01, places=5)

    def test_adam_state_round_trip(self) -> None:
        parameter = np.array([1.0])
        optimizer = Adam({"p": parameter}, learning_rate=0.01)
        optimizer.step({"p": np.array([1.0])})
        state = optimizer.state_dict()
        restored_param = np.array([99.0])
        restored = Adam({"p": restored_param}, learning_rate=0.5)
        restored.load_state_dict(state)
        restored_param[:] = parameter
        self.assertEqual(restored.t, optimizer.t)
        np.testing.assert_array_equal(restored.m["p"], optimizer.m["p"])
        np.testing.assert_array_equal(restored.v["p"], optimizer.v["p"])

    def test_adam_validation(self) -> None:
        optimizer = Adam({"p": np.array([1.0])})
        with self.assertRaises(ValueError):
            optimizer.step({"wrong": np.array([1.0])})
        with self.assertRaises(ValueError):
            optimizer.step({"p": np.array([1.0, 2.0])})
        with self.assertRaises(ValueError):
            optimizer.step({"p": np.array([np.nan])})
        for kwargs in (
            {"learning_rate": 0.0},
            {"learning_rate": -1.0},
            {"beta1": 1.0},
            {"beta2": -0.1},
            {"epsilon": 0.0},
            {"weight_decay": -0.1},
            {"clip_norm": 0.0},
        ):
            with self.assertRaises(ValueError):
                Adam({"p": np.array([1.0])}, **kwargs)


class OverfitAndMetricsTests(unittest.TestCase):
    def test_tiny_synthetic_overfit_decreases_loss(self) -> None:
        vocab = Vocabulary.from_tokens(["the", "cat", "sat", "on", "mat"])
        dataset = build_examples(
            [["the", "cat", "sat", "on", "the", "mat"]], vocab, context_length=2
        )
        self.assertGreater(len(dataset), 0)
        model = NeuralLanguageModel(
            vocab_size=len(vocab),
            context_length=2,
            embedding_dim=8,
            hidden_dim=24,
            seed=1,
        )
        initial_loss = model.loss(dataset.contexts, dataset.targets)
        optimizer = Adam(model.params, learning_rate=0.02)
        losses = [initial_loss]
        for _ in range(200):
            loss, gradients = model.loss_and_gradients(dataset.contexts, dataset.targets)
            optimizer.step(gradients)
            losses.append(loss)
        final_loss = model.loss(dataset.contexts, dataset.targets)
        self.assertTrue(all(np.isfinite(losses)))
        self.assertLess(final_loss, initial_loss * 0.4)
        self.assertLess(final_loss, 0.5)

    def test_accuracy_metrics_hand_computed(self) -> None:
        probs = np.array(
            [
                [0.7, 0.2, 0.1],
                [0.1, 0.6, 0.3],
                [0.2, 0.3, 0.5],
            ]
        )
        targets = np.array([0, 2, 2])
        self.assertAlmostEqual(top1_accuracy(probs, targets), 2 / 3)
        self.assertAlmostEqual(top3_accuracy(probs, targets), 1.0)
        self.assertAlmostEqual(top_k_accuracy(probs, targets, k=2), 1.0)
        self.assertAlmostEqual(top_k_accuracy(probs, targets, k=3), 1.0)
        # Excluding ID 0 removes row 1's only correct top-1 answer.
        self.assertAlmostEqual(top1_accuracy(probs, targets, exclude_ids=[0]), 1 / 3)
        with self.assertRaises(ValueError):
            top_k_accuracy(probs, targets, k=0)
        with self.assertRaises(ValueError):
            top_k_accuracy(probs, np.array([0, 1]), k=1)
        self.assertEqual(top_k_accuracy(probs[:0], targets[:0]), 0.0)

    def test_cross_entropy_and_perplexity_metrics(self) -> None:
        probs = np.array([[0.7, 0.2, 0.1], [0.1, 0.6, 0.3], [0.2, 0.3, 0.5]])
        targets = np.array([0, 2, 2])
        expected = float(-np.mean(np.log([0.7, 0.3, 0.5])))
        self.assertAlmostEqual(mean_cross_entropy(probs, targets), expected, places=12)
        self.assertAlmostEqual(perplexity(probs, targets), math.exp(expected), places=10)
        self.assertAlmostEqual(perplexity_from_loss(expected), math.exp(expected), places=10)
        self.assertEqual(perplexity_from_loss(1000.0), float("inf"))
        self.assertEqual(perplexity_from_loss(float("nan")), float("inf"))

    def test_rank_predictions_orders_and_excludes(self) -> None:
        probs = np.array([[0.1, 0.5, 0.4]])
        ranked = rank_predictions(probs, k=3)[0]
        self.assertEqual([index for index, _ in ranked], [1, 2, 0])
        ranked_without_1 = rank_predictions(probs, k=3, exclude_ids=[1])[0]
        self.assertEqual([index for index, _ in ranked_without_1], [2, 0])
        with self.assertRaises(ValueError):
            rank_predictions(probs, k=0)

    def test_evaluate_model_against_manual_scores(self) -> None:
        vocab = Vocabulary.from_tokens(["the", "cat", "sat"])
        dataset = build_examples([["the", "cat", "sat"]], vocab, context_length=2)
        model = NeuralLanguageModel(
            vocab_size=len(vocab), context_length=2, embedding_dim=4, hidden_dim=6, seed=2
        )
        report = evaluate_model(model, dataset, batch_size=2, exclude_ids=vocab.special_ids)
        probs = model.forward(dataset.contexts)
        expected_loss = cross_entropy(probs, dataset.targets)
        self.assertEqual(report["num_examples"], len(dataset))
        self.assertAlmostEqual(report["loss"], expected_loss, places=12)
        self.assertAlmostEqual(
            report["top1_accuracy"],
            top1_accuracy(probs, dataset.targets, exclude_ids=vocab.special_ids),
        )
        self.assertAlmostEqual(
            report["top3_accuracy"],
            top3_accuracy(probs, dataset.targets, exclude_ids=vocab.special_ids),
        )
        self.assertGreaterEqual(report["top3_accuracy"], report["top1_accuracy"])
        self.assertAlmostEqual(report["perplexity"], math.exp(report["loss"]), places=8)

        empty = evaluate_model(model, Dataset(np.zeros((0, 2), dtype=np.int64), np.zeros(0, dtype=np.int64)))
        self.assertEqual(empty["num_examples"], 0)
        self.assertEqual(empty["top1_accuracy"], 0.0)
        self.assertTrue(math.isnan(empty["loss"]))


if __name__ == "__main__":
    unittest.main()
