"""Feed-forward next-word prediction ANN implemented from scratch with NumPy.

Architecture (exactly as documented for the project)::

    context token IDs (B, C)
        -> embedding lookup E[ids]                      (B, C, D)
        -> concatenate embeddings                       (B, C*D)
        -> hidden affine transform + ReLU               (B, H)
        -> output affine transform + softmax            (B, V)

where B = batch size, C = context length, D = embedding dimension,
H = hidden units and V = vocabulary size.

NumPy is used only for array storage, matrix multiplication and element-wise
math.  Initialization, the forward pass, stable softmax, cross-entropy,
backpropagation (including embedding gradient accumulation) and parameter
updates (in :mod:`ai.optimizer`) are implemented in our own code.
"""

from __future__ import annotations

import io
import os
import zipfile
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

__all__ = [
    "relu",
    "softmax",
    "log_softmax",
    "cross_entropy",
    "cross_entropy_from_logits",
    "NeuralLanguageModel",
    "NeuralNetwork",
    "FeedForwardANN",
    "WEIGHTS_TEXT_FORMAT_VERSION",
    "PARAMETER_ORDER",
]

WEIGHTS_TEXT_FORMAT_VERSION = 1
PARAMETER_ORDER: tuple[str, ...] = ("E", "W1", "b1", "W2", "b2")


def _as_float_array(values: Any, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains NaN or infinite values")
    return array


def relu(pre_activation: np.ndarray) -> np.ndarray:
    """Element-wise Rectified Linear Unit: max(0, x)."""
    return np.maximum(np.asarray(pre_activation, dtype=np.float64), 0.0)


def log_softmax(logits: Any) -> np.ndarray:
    """Numerically stable log-softmax along the last axis."""
    array = _as_float_array(logits, "logits")
    if array.ndim == 0:
        raise ValueError("logits must have at least one dimension")
    shifted = array - np.max(array, axis=-1, keepdims=True)
    return shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))


def softmax(logits: Any) -> np.ndarray:
    """Numerically stable softmax along the last axis (probabilities sum to 1)."""
    array = _as_float_array(logits, "logits")
    if array.ndim == 0:
        raise ValueError("logits must have at least one dimension")
    shifted = array - np.max(array, axis=-1, keepdims=True)
    exponentials = np.exp(shifted)
    return exponentials / np.sum(exponentials, axis=-1, keepdims=True)


def _validate_targets(
    targets: Any, vocab_size: int, expected_length: int | None = None
) -> np.ndarray:
    target_array = np.asarray(targets)
    if target_array.ndim != 1:
        raise ValueError(f"targets must be 1-D; got shape {target_array.shape}")
    if not np.issubdtype(target_array.dtype, np.integer):
        raise TypeError(f"targets must have an integer dtype; got {target_array.dtype}")
    if expected_length is not None and len(target_array) != expected_length:
        raise ValueError(
            f"targets length {len(target_array)} does not match batch size {expected_length}"
        )
    if len(target_array) and (target_array.min() < 0 or target_array.max() >= vocab_size):
        raise ValueError(f"targets must be in [0, {vocab_size - 1}]")
    return target_array.astype(np.int64, copy=False)


def cross_entropy_from_logits(logits: Any, targets: Any) -> float:
    """Mean categorical cross-entropy from logits using stable log-softmax."""
    logits_array = _as_float_array(logits, "logits")
    if logits_array.ndim != 2:
        raise ValueError(f"logits must be 2-D; got shape {logits_array.shape}")
    target_array = _validate_targets(targets, logits_array.shape[1], logits_array.shape[0])
    if len(target_array) == 0:
        raise ValueError("cannot compute cross-entropy on an empty batch")
    log_probs = log_softmax(logits_array)
    losses = -log_probs[np.arange(len(target_array)), target_array]
    value = float(np.mean(losses))
    if not np.isfinite(value):
        raise FloatingPointError("cross-entropy loss is not finite")
    return value


def cross_entropy(probabilities: Any, targets: Any, epsilon: float = 1e-12) -> float:
    """Mean cross-entropy from probabilities (clipped for numerical stability)."""
    probs = _as_float_array(probabilities, "probabilities")
    if probs.ndim != 2:
        raise ValueError(f"probabilities must be 2-D; got shape {probs.shape}")
    target_array = _validate_targets(targets, probs.shape[1], probs.shape[0])
    if len(target_array) == 0:
        raise ValueError("cannot compute cross-entropy on an empty batch")
    if epsilon <= 0:
        raise ValueError("epsilon must be positive")
    clipped = np.clip(probs[np.arange(len(target_array)), target_array], epsilon, 1.0)
    value = float(-np.mean(np.log(clipped)))
    if not np.isfinite(value):
        raise FloatingPointError("cross-entropy loss is not finite")
    return value


class NeuralLanguageModel:
    """Compact feed-forward neural next-word predictor (from scratch)."""

    def __init__(
        self,
        vocab_size: int,
        context_length: int = 3,
        embedding_dim: int = 32,
        hidden_dim: int = 96,
        seed: int = 42,
    ) -> None:
        for name, value in (
            ("vocab_size", vocab_size),
            ("context_length", context_length),
            ("embedding_dim", embedding_dim),
            ("hidden_dim", hidden_dim),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError("seed must be an integer")

        self.vocab_size = int(vocab_size)
        self.context_length = int(context_length)
        self.embedding_dim = int(embedding_dim)
        self.hidden_dim = int(hidden_dim)
        self.seed = int(seed)
        self.input_dim = self.context_length * self.embedding_dim

        rng = np.random.default_rng(self.seed)
        # Embedding matrix: small normal initialization (V, D).
        embedding = rng.normal(0.0, 0.1, size=(self.vocab_size, self.embedding_dim))
        # Hidden layer: He initialization suited to ReLU (C*D, H).
        w1 = rng.normal(0.0, np.sqrt(2.0 / self.input_dim), size=(self.input_dim, self.hidden_dim))
        b1 = np.zeros(self.hidden_dim, dtype=np.float64)
        # Output layer: Xavier-style initialization (H, V).
        w2 = rng.normal(
            0.0,
            np.sqrt(2.0 / (self.hidden_dim + self.vocab_size)),
            size=(self.hidden_dim, self.vocab_size),
        )
        b2 = np.zeros(self.vocab_size, dtype=np.float64)

        self.params: dict[str, np.ndarray] = {
            "E": embedding.astype(np.float64),
            "W1": w1.astype(np.float64),
            "b1": b1.astype(np.float64),
            "W2": w2.astype(np.float64),
            "b2": b2.astype(np.float64),
        }
        self._check_parameter_shapes(self.params)

    # ------------------------------------------------------------------ shapes
    def _expected_shapes(self) -> dict[str, tuple[int, ...]]:
        return {
            "E": (self.vocab_size, self.embedding_dim),
            "W1": (self.input_dim, self.hidden_dim),
            "b1": (self.hidden_dim,),
            "W2": (self.hidden_dim, self.vocab_size),
            "b2": (self.vocab_size,),
        }

    def _check_parameter_shapes(self, params: Mapping[str, np.ndarray]) -> None:
        expected = self._expected_shapes()
        missing = sorted(set(expected) - set(params))
        if missing:
            raise ValueError("missing model parameters: " + ", ".join(missing))
        for name, shape in expected.items():
            array = np.asarray(params[name], dtype=np.float64)
            if array.shape != shape:
                raise ValueError(
                    f"parameter {name!r} has shape {array.shape}; expected {shape}"
                )
            if not np.all(np.isfinite(array)):
                raise ValueError(f"parameter {name!r} contains NaN or infinite values")

    def _validate_contexts(self, contexts: Any) -> np.ndarray:
        array = np.asarray(contexts)
        if array.ndim != 2:
            raise ValueError(
                f"contexts must have shape (batch, {self.context_length}); got {array.shape}"
            )
        if array.shape[1] != self.context_length:
            raise ValueError(
                f"context length {array.shape[1]} does not match model context_length "
                f"{self.context_length}"
            )
        if not np.issubdtype(array.dtype, np.integer):
            raise TypeError(f"contexts must have an integer dtype; got {array.dtype}")
        if len(array) and (array.min() < 0 or array.max() >= self.vocab_size):
            raise ValueError(f"context token IDs must be in [0, {self.vocab_size - 1}]")
        return array.astype(np.int64, copy=False)

    @property
    def parameter_count(self) -> int:
        return int(sum(array.size for array in self.params.values()))

    def get_parameters(self) -> dict[str, np.ndarray]:
        """Return a copy of the current parameter dictionary."""
        return {name: array.copy() for name, array in self.params.items()}

    def set_parameters(self, params: Mapping[str, np.ndarray]) -> None:
        self._check_parameter_shapes(params)
        self.params = {
            name: np.asarray(params[name], dtype=np.float64).copy()
            for name in ("E", "W1", "b1", "W2", "b2")
        }

    # ----------------------------------------------------------------- forward
    def forward(
        self, contexts: Any, *, return_logits: bool = False
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """Forward pass returning next-token probabilities (optionally logits)."""
        ids = self._validate_contexts(contexts)
        batch_size = ids.shape[0]
        embedding = self.params["E"]
        w1, b1 = self.params["W1"], self.params["b1"]
        w2, b2 = self.params["W2"], self.params["b2"]

        if batch_size == 0:
            probs = np.zeros((0, self.vocab_size), dtype=np.float64)
            if return_logits:
                return probs, probs.copy()
            return probs

        looked_up = embedding[ids]  # (B, C, D)
        concatenated = looked_up.reshape(batch_size, self.input_dim)
        hidden_pre = concatenated @ w1 + b1  # (B, H)
        hidden = relu(hidden_pre)
        logits = hidden @ w2 + b2  # (B, V)
        probs = softmax(logits)
        if not (np.all(np.isfinite(probs)) and np.all(np.isfinite(logits))):
            raise FloatingPointError("non-finite value produced during forward pass")
        if return_logits:
            return probs, logits
        return probs

    predict_proba = forward

    def logits(self, contexts: Any) -> np.ndarray:
        _, logits = self.forward(contexts, return_logits=True)
        return logits

    # -------------------------------------------------------------------- loss
    def loss(self, contexts: Any, targets: Any) -> float:
        """Mean categorical cross-entropy loss for a batch."""
        ids = self._validate_contexts(contexts)
        target_array = _validate_targets(targets, self.vocab_size, len(ids))
        if len(ids) == 0:
            raise ValueError("cannot compute loss on an empty batch")
        logits = self.logits(ids)
        return cross_entropy_from_logits(logits, target_array)

    def loss_and_gradients(
        self, contexts: Any, targets: Any
    ) -> tuple[float, dict[str, np.ndarray]]:
        """Compute cross-entropy loss and analytic gradients via backpropagation.

        Gradients for every parameter are returned and verified to be finite.
        Embedding gradients are accumulated with ``np.add.at`` because the same
        token ID can occur multiple times in one batch/context.
        """
        ids = self._validate_contexts(contexts)
        target_array = _validate_targets(targets, self.vocab_size, len(ids))
        batch_size = len(ids)
        if batch_size == 0:
            raise ValueError("cannot compute gradients on an empty batch")

        embedding = self.params["E"]
        w1, b1 = self.params["W1"], self.params["b1"]
        w2, b2 = self.params["W2"], self.params["b2"]

        # ---- forward pass, keeping values needed for the chain rule ----
        looked_up = embedding[ids]  # (B, C, D)
        concatenated = looked_up.reshape(batch_size, self.input_dim)  # (B, C*D)
        hidden_pre = concatenated @ w1 + b1  # (B, H)
        hidden = relu(hidden_pre)  # (B, H)
        logits = hidden @ w2 + b2  # (B, V)
        probs = softmax(logits)  # (B, V)

        # ---- loss: mean categorical cross-entropy from logits ----
        log_probs = log_softmax(logits)
        loss = float(-np.mean(log_probs[np.arange(batch_size), target_array]))
        if not np.isfinite(loss):
            raise FloatingPointError("loss is not finite")

        # ---- dL/dlogits = (softmax - one_hot(target)) / B ----
        d_logits = probs.copy()
        d_logits[np.arange(batch_size), target_array] -= 1.0
        d_logits /= float(batch_size)

        # ---- output affine layer ----
        d_w2 = hidden.T @ d_logits  # (H, V)
        d_b2 = np.sum(d_logits, axis=0)  # (V,)
        d_hidden = d_logits @ w2.T  # (B, H)

        # ---- ReLU gradient: zero where pre-activation <= 0 ----
        d_hidden_pre = d_hidden * (hidden_pre > 0.0)  # (B, H)

        # ---- hidden affine layer ----
        d_w1 = concatenated.T @ d_hidden_pre  # (C*D, H)
        d_b1 = np.sum(d_hidden_pre, axis=0)  # (H,)
        d_concatenated = d_hidden_pre @ w1.T  # (B, C*D)

        # ---- embedding lookup: scatter-add into E, accumulating duplicates ----
        d_looked_up = d_concatenated.reshape(batch_size, self.context_length, self.embedding_dim)
        d_embedding = np.zeros_like(embedding)
        np.add.at(d_embedding, ids, d_looked_up)

        gradients: dict[str, np.ndarray] = {
            "E": d_embedding,
            "W1": d_w1,
            "b1": d_b1,
            "W2": d_w2,
            "b2": d_b2,
        }
        self._check_parameter_shapes(gradients)
        for name, grad in gradients.items():
            if not np.all(np.isfinite(grad)):
                raise FloatingPointError(f"gradient for {name!r} contains NaN or infinite values")
        return loss, gradients

    def backward(self, contexts: Any, targets: Any) -> dict[str, np.ndarray]:
        """Alias returning gradients from :meth:`loss_and_gradients`."""
        _, gradients = self.loss_and_gradients(contexts, targets)
        return gradients

    # -------------------------------------------------------------- prediction
    def predict_top_k(
        self,
        contexts: Any,
        k: int = 3,
        exclude_ids: Iterable[int] | None = None,
    ) -> list[list[tuple[int, float]]]:
        """Return per-example ``[(token_id, probability), ...]`` top-k rankings."""
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise ValueError("k must be a positive integer")
        probs = self.forward(contexts)
        if probs.shape[0] == 0:
            return []
        masked = probs.copy()
        excluded = sorted({int(i) for i in (exclude_ids or []) if 0 <= int(i) < self.vocab_size})
        if excluded:
            masked[:, excluded] = -np.inf
        order = np.argsort(-masked, axis=1, kind="stable")
        results: list[list[tuple[int, float]]] = []
        for row in range(masked.shape[0]):
            row_items: list[tuple[int, float]] = []
            for column in order[row, :k]:
                if not np.isfinite(masked[row, column]):
                    continue
                row_items.append((int(column), float(probs[row, column])))
            results.append(row_items)
        return results

    # --------------------------------------------------------------- save/load
    def write_text(self, handle: Any) -> None:
        """Write all parameter arrays as a plain-text, NumPy-readable stream.

        The file is UTF-8 text with one section per array.  Each section has a
        ``[name]`` marker, a ``shape ...`` line, and whitespace-separated
        floating-point values written with 17 significant digits so float64
        values round-trip accurately through :func:`numpy.loadtxt`.
        """
        handle.write("# TypeBoard ANN plain-text weights file\n")
        handle.write(f"# format_version: {WEIGHTS_TEXT_FORMAT_VERSION}\n")
        handle.write("# array_order: " + " ".join(PARAMETER_ORDER) + "\n")
        for name in PARAMETER_ORDER:
            array = self.params[name]
            handle.write(f"\n[{name}]\n")
            handle.write("shape " + " ".join(str(d) for d in array.shape) + "\n")
            np.savetxt(handle, array, fmt="%.17g", delimiter=" ")

    def save_text(self, path: str | Path) -> Path:
        """Atomically save parameters to a plain-text ``.txt`` weights file."""
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(destination.name + ".tmp")
        try:
            with open(temporary, "w", encoding="utf-8", newline="\n") as handle:
                self.write_text(handle)
            os.replace(temporary, destination)
        except Exception:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass
            raise
        return destination

    @classmethod
    def _parse_text_weights(cls, text: str) -> dict[str, np.ndarray]:
        """Parse our plain-text weights format into validated NumPy arrays."""
        parsed: dict[str, np.ndarray] = {}
        finished: set[str] = set()
        current: str | None = None
        shape: tuple[int, ...] | None = None
        body: list[str] = []
        seen_version: int | None = None

        def finish_section() -> None:
            nonlocal current, shape, body
            if current is None:
                return
            if shape is None:
                raise ValueError(f"weights section [{current}] is missing a 'shape ...' line")
            if not body:
                raise ValueError(f"weights section [{current}] contains no numeric rows")
            try:
                raw = np.loadtxt(io.StringIO("\n".join(body)), dtype=np.float64, ndmin=2)
            except ValueError as exc:
                raise ValueError(
                    f"weights section [{current}] contains invalid numeric data: {exc}"
                ) from exc
            raw = np.asarray(raw, dtype=np.float64)
            try:
                array = raw.reshape(shape)
            except ValueError as exc:
                raise ValueError(
                    f"weights section [{current}] has {raw.size} values, "
                    f"which does not match declared shape {shape}"
                ) from exc
            if not np.all(np.isfinite(array)):
                raise ValueError(f"weights section [{current}] contains NaN or infinite values")
            parsed[current] = array
            finished.add(current)
            current = None
            shape = None
            body = []

        for line_number, raw_line in enumerate(text.splitlines(), start=1):
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith("#"):
                if line.lower().startswith("# format_version:"):
                    try:
                        seen_version = int(line.split(":", 1)[1].strip())
                    except ValueError as exc:
                        raise ValueError(
                            f"line {line_number}: invalid weights format_version comment"
                        ) from exc
                continue
            if line.startswith("[") and line.endswith("]"):
                finish_section()
                section_name = line[1:-1].strip()
                if not section_name:
                    raise ValueError(f"line {line_number}: empty weights section marker")
                if section_name in finished or section_name in parsed:
                    raise ValueError(f"line {line_number}: duplicate weights section [{section_name}]")
                current = section_name
                shape = None
                body = []
                continue
            if current is None:
                raise ValueError(
                    f"line {line_number}: expected a [section] marker before weights data"
                )
            if shape is None:
                parts = line.split()
                if len(parts) < 2 or parts[0] != "shape":
                    raise ValueError(
                        f"line {line_number}: expected 'shape <dimensions>' for section [{current}]"
                    )
                try:
                    dimensions = tuple(int(part) for part in parts[1:])
                except ValueError as exc:
                    raise ValueError(
                        f"line {line_number}: weights shape entries must be integers"
                    ) from exc
                if any(dimension < 1 for dimension in dimensions):
                    raise ValueError(
                        f"line {line_number}: weights shape dimensions must be positive"
                    )
                shape = dimensions
                continue
            body.append(raw_line)
        finish_section()

        if seen_version is not None and seen_version != WEIGHTS_TEXT_FORMAT_VERSION:
            raise ValueError(
                f"unsupported weights text format_version {seen_version}; "
                f"expected {WEIGHTS_TEXT_FORMAT_VERSION}"
            )
        if not parsed:
            raise ValueError("weights text file contains no parameter sections")
        present = set(parsed.keys())
        expected = set(PARAMETER_ORDER)
        if present != expected:
            raise ValueError(
                f"weights sections {sorted(present)} do not match expected {sorted(expected)}"
            )
        return parsed

    @classmethod
    def from_text(
        cls,
        path: str | Path,
        *,
        vocab_size: int,
        context_length: int,
        embedding_dim: int,
        hidden_dim: int,
        seed: int = 42,
    ) -> "NeuralLanguageModel":
        """Load and validate parameters from a plain-text weights file."""
        source = Path(path)
        try:
            text = source.read_text(encoding="utf-8")
        except FileNotFoundError as exc:
            raise FileNotFoundError(f"Weights text file not found: {source}") from exc
        except UnicodeDecodeError as exc:
            raise ValueError(f"Weights text file is not valid UTF-8: {source}") from exc
        parsed = cls._parse_text_weights(text)
        model = cls(
            vocab_size=vocab_size,
            context_length=context_length,
            embedding_dim=embedding_dim,
            hidden_dim=hidden_dim,
            seed=seed,
        )
        expected_keys = set(model._expected_shapes().keys())
        if set(parsed.keys()) != expected_keys:
            raise ValueError(
                f"weights sections {sorted(parsed.keys())} do not match expected {sorted(expected_keys)}"
            )
        loaded = {name: np.asarray(parsed[name], dtype=np.float64).copy() for name in PARAMETER_ORDER}
        model._check_parameter_shapes(loaded)
        model.params = loaded
        return model

    def save_npz(self, path: str | Path) -> Path:
        """Save the five parameter arrays to a compressed NumPy ``.npz`` file."""
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(destination, **self.params)
        return destination

    @classmethod
    def from_npz(
        cls,
        path: str | Path,
        *,
        vocab_size: int,
        context_length: int,
        embedding_dim: int,
        hidden_dim: int,
        seed: int = 42,
    ) -> "NeuralLanguageModel":
        """Load weights from ``.npz`` and validate every key and shape."""
        source = Path(path)
        model = cls(
            vocab_size=vocab_size,
            context_length=context_length,
            embedding_dim=embedding_dim,
            hidden_dim=hidden_dim,
            seed=seed,
        )
        try:
            with np.load(source) as data:
                expected = set(model._expected_shapes().keys())
                present = set(data.files)
                if present != expected:
                    raise ValueError(
                        f"model file keys {sorted(present)} do not match expected {sorted(expected)}"
                    )
                loaded = {name: np.asarray(data[name], dtype=np.float64) for name in expected}
        except FileNotFoundError as exc:
            raise FileNotFoundError(f"Model weights file not found: {source}") from exc
        except (OSError, EOFError, ValueError, zipfile.BadZipFile) as exc:
            if isinstance(exc, ValueError) and "model file keys" in str(exc):
                raise
            raise ValueError(f"Could not read model weights from {source}: {exc}") from exc

        model._check_parameter_shapes(loaded)
        model.params = loaded
        return model

    def save_weights(self, path: str | Path) -> Path:
        """Save weights as plain text (default) or legacy NumPy ``.npz``.

        A ``.npz`` suffix writes compressed NumPy arrays for backward
        compatibility; every other suffix (including the canonical
        ``model_weights.txt``) writes the transportable UTF-8 text format.
        """
        destination = Path(path)
        if destination.suffix.lower() == ".npz":
            return self.save_npz(destination)
        return self.save_text(destination)

    @classmethod
    def from_weights(
        cls,
        path: str | Path,
        *,
        vocab_size: int,
        context_length: int,
        embedding_dim: int,
        hidden_dim: int,
        seed: int = 42,
    ) -> "NeuralLanguageModel":
        """Load weights from plain text (default) or a legacy ``.npz`` file."""
        source = Path(path)
        if source.suffix.lower() == ".npz":
            return cls.from_npz(
                source,
                vocab_size=vocab_size,
                context_length=context_length,
                embedding_dim=embedding_dim,
                hidden_dim=hidden_dim,
                seed=seed,
            )
        return cls.from_text(
            source,
            vocab_size=vocab_size,
            context_length=context_length,
            embedding_dim=embedding_dim,
            hidden_dim=hidden_dim,
            seed=seed,
        )

    # Friendly aliases for text weights.
    save_txt = save_text
    from_txt = from_text

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"NeuralLanguageModel(vocab_size={self.vocab_size}, "
            f"context_length={self.context_length}, embedding_dim={self.embedding_dim}, "
            f"hidden_dim={self.hidden_dim}, parameters={self.parameter_count})"
        )


# Friendly aliases for app/tools imports.
NeuralNetwork = NeuralLanguageModel
FeedForwardANN = NeuralLanguageModel
