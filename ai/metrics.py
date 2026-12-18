"""Evaluation metrics for the next-word prediction ANN.

Includes top-1/top-3 accuracy, mean cross-entropy, perplexity, and a batched
model evaluator.  All metrics are computed by our own NumPy code.
"""

from __future__ import annotations

from typing import Any, Iterable, Sequence

import numpy as np

from .neural_network import cross_entropy

__all__ = [
    "top_k_accuracy",
    "top1_accuracy",
    "top3_accuracy",
    "mean_cross_entropy",
    "perplexity",
    "perplexity_from_loss",
    "rank_predictions",
    "evaluate_model",
]


def _validate_probabilities(probabilities: Any, targets: Any) -> tuple[np.ndarray, np.ndarray]:
    probs = np.asarray(probabilities, dtype=np.float64)
    if probs.ndim != 2:
        raise ValueError(f"probabilities must be 2-D; got shape {probs.shape}")
    if not np.all(np.isfinite(probs)):
        raise ValueError("probabilities contain NaN or infinite values")
    target_array = np.asarray(targets)
    if target_array.ndim != 1:
        raise ValueError(f"targets must be 1-D; got shape {target_array.shape}")
    if len(target_array) != len(probs):
        raise ValueError("probabilities and targets length mismatch")
    if not np.issubdtype(target_array.dtype, np.integer):
        raise TypeError("targets must have an integer dtype")
    target_array = target_array.astype(np.int64, copy=False)
    if len(target_array) and (target_array.min() < 0 or target_array.max() >= probs.shape[1]):
        raise ValueError("target IDs out of range for probabilities")
    return probs, target_array


def _excluded_set(exclude_ids: Iterable[int] | None, vocab_size: int) -> list[int]:
    if not exclude_ids:
        return []
    return sorted({int(i) for i in exclude_ids if 0 <= int(i) < vocab_size})


def _top_k_hits(
    probs: np.ndarray, targets: np.ndarray, k: int, excluded: Sequence[int]
) -> np.ndarray:
    if len(targets) == 0:
        return np.zeros(0, dtype=bool)
    masked = probs.copy()
    if excluded:
        masked[:, list(excluded)] = -np.inf
    valid_count = masked.shape[1] - len(excluded)
    if valid_count <= 0:
        return np.zeros(len(targets), dtype=bool)
    k_eff = max(1, min(int(k), valid_count))
    order = np.argsort(-masked, axis=1, kind="stable")[:, :k_eff]
    return np.any(order == targets[:, None], axis=1)


def top_k_accuracy(
    probabilities: Any,
    targets: Any,
    k: int = 1,
    exclude_ids: Iterable[int] | None = None,
    *,
    ignore_ids: Iterable[int] | None = None,
) -> float:
    """Fraction of examples whose target appears in the top-k allowed tokens."""
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("k must be a positive integer")
    probs, target_array = _validate_probabilities(probabilities, targets)
    if len(target_array) == 0:
        return 0.0
    excluded = _excluded_set(ignore_ids if ignore_ids is not None else exclude_ids, probs.shape[1])
    hits = _top_k_hits(probs, target_array, k, excluded)
    return float(np.mean(hits))


def top1_accuracy(
    probabilities: Any,
    targets: Any,
    exclude_ids: Iterable[int] | None = None,
) -> float:
    return top_k_accuracy(probabilities, targets, k=1, exclude_ids=exclude_ids)


def top3_accuracy(
    probabilities: Any,
    targets: Any,
    exclude_ids: Iterable[int] | None = None,
) -> float:
    return top_k_accuracy(probabilities, targets, k=3, exclude_ids=exclude_ids)


def mean_cross_entropy(probabilities: Any, targets: Any, epsilon: float = 1e-12) -> float:
    """Mean categorical cross-entropy from probabilities."""
    return cross_entropy(probabilities, targets, epsilon=epsilon)


def perplexity_from_loss(loss: float) -> float:
    """Perplexity = exp(cross-entropy loss)."""
    if not np.isfinite(loss):
        return float("inf")
    if loss >= 700.0:
        return float("inf")
    return float(np.exp(loss))


def perplexity(probabilities: Any, targets: Any, epsilon: float = 1e-12) -> float:
    """Perplexity computed from predicted probabilities and targets."""
    return perplexity_from_loss(mean_cross_entropy(probabilities, targets, epsilon=epsilon))


def rank_predictions(
    probabilities: Any,
    k: int = 3,
    exclude_ids: Iterable[int] | None = None,
) -> list[list[tuple[int, float]]]:
    """Rank token IDs by probability for each row, excluding specified IDs."""
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("k must be a positive integer")
    probs = np.asarray(probabilities, dtype=np.float64)
    if probs.ndim != 2 or not np.all(np.isfinite(probs)):
        raise ValueError("probabilities must be a finite 2-D array")
    excluded = _excluded_set(exclude_ids, probs.shape[1])
    masked = probs.copy()
    if excluded:
        masked[:, excluded] = -np.inf
    order = np.argsort(-masked, axis=1, kind="stable")
    results: list[list[tuple[int, float]]] = []
    for row in range(probs.shape[0]):
        items: list[tuple[int, float]] = []
        for column in order[row, :k]:
            if not np.isfinite(masked[row, column]):
                continue
            items.append((int(column), float(probs[row, column])))
        results.append(items)
    return results


def evaluate_model(
    model: Any,
    contexts: Any,
    targets: Any | None = None,
    batch_size: int = 256,
    exclude_ids: Iterable[int] | None = None,
) -> dict[str, float | int]:
    """Evaluate a model on a dataset in batches.

    ``contexts`` may be a :class:`~ai.dataset.Dataset` (then ``targets`` is
    omitted) or the context-ID array with ``targets`` supplied separately.
    """
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if targets is None:
        context_array = np.asarray(contexts.contexts)
        target_array = np.asarray(contexts.targets)
    else:
        context_array = np.asarray(contexts)
        target_array = np.asarray(targets)
    if context_array.ndim != 2:
        raise ValueError("contexts must be 2-D")
    if len(context_array) != len(target_array):
        raise ValueError("contexts and targets length mismatch")

    n = len(context_array)
    if n == 0:
        return {
            "loss": float("nan"),
            "top1_accuracy": 0.0,
            "top3_accuracy": 0.0,
            "perplexity": float("nan"),
            "num_examples": 0,
        }

    excluded = _excluded_set(exclude_ids, model.vocab_size)
    total_loss = 0.0
    top1_hits = 0
    top3_hits = 0
    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        batch_contexts = context_array[start:end]
        batch_targets = target_array[start:end].astype(np.int64, copy=False)
        probs = model.forward(batch_contexts)
        batch_loss = cross_entropy(probs, batch_targets)
        batch_size_actual = end - start
        total_loss += batch_loss * batch_size_actual
        top1_hits += int(np.sum(_top_k_hits(probs, batch_targets, 1, excluded)))
        top3_hits += int(np.sum(_top_k_hits(probs, batch_targets, 3, excluded)))

    mean_loss = float(total_loss / n)
    return {
        "loss": mean_loss,
        "top1_accuracy": float(top1_hits / n),
        "top3_accuracy": float(top3_hits / n),
        "perplexity": perplexity_from_loss(mean_loss),
        "num_examples": int(n),
    }
