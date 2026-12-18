"""Model persistence and next-word inference for the TypeBoard ANN.

Files
-----
``model_weights.txt``
    **Canonical weights file.**  A UTF-8, human-readable plain-text file
    containing parameter arrays ``E, W1, b1, W2, b2`` in sections written
    with NumPy-compatible numeric rows.  It can be copied/transported on its
    own (together with ``model_meta.json``) without any binary format.
``model_meta.json``
    Versioned JSON metadata containing vocabulary, hyperparameters, tokenizer
    description, training history, and evaluation metrics.

Legacy ``model.npz`` archives are still accepted by the loader for backward
compatibility, but new models are saved as ``model_weights.txt`` + JSON.

Inference never returns special tokens or punctuation tokens as word
suggestions; only vocabulary word tokens are ranked by softmax probability.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .neural_network import NeuralLanguageModel
from .tokenizer import Tokenizer
from .vocabulary import Vocabulary

__all__ = [
    "MODEL_SCHEMA_VERSION",
    "MODEL_VERSION",
    "ARCHITECTURE",
    "MODEL_WEIGHTS_NAME",
    "MODEL_LEGACY_NPZ_NAME",
    "MODEL_NPZ_NAME",
    "MODEL_META_NAME",
    "ModelLoadError",
    "Prediction",
    "NextWordPredictor",
    "save_model",
    "load_model",
    "load_model_from_dir",
]

MODEL_SCHEMA_VERSION = 1
MODEL_VERSION = "1.0.0"
ARCHITECTURE = "embedding-concat-relu-softmax"
MODEL_WEIGHTS_NAME = "model_weights.txt"
MODEL_LEGACY_NPZ_NAME = "model.npz"
# Backward-compatible constant name; points at the canonical plain-text file.
MODEL_NPZ_NAME = MODEL_WEIGHTS_NAME
MODEL_META_NAME = "model_meta.json"


class ModelLoadError(Exception):
    """Raised when model files are missing, corrupt, or incompatible."""


@dataclass(frozen=True)
class Prediction:
    """One ranked next-word suggestion."""

    word: str
    probability: float
    token_id: int

    def __iter__(self):
        # Allows ``word, prob = prediction`` style unpacking.
        yield self.word
        yield self.probability

    def to_dict(self) -> dict[str, Any]:
        return {
            "word": self.word,
            "probability": self.probability,
            "token_id": self.token_id,
        }


class NextWordPredictor:
    """Loads model parameters/vocabulary and produces filtered top-k suggestions."""

    def __init__(
        self,
        model: NeuralLanguageModel,
        vocabulary: Vocabulary,
        top_k: int = 3,
        tokenizer: Tokenizer | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        if not isinstance(model, NeuralLanguageModel):
            raise TypeError("model must be a NeuralLanguageModel")
        if not isinstance(vocabulary, Vocabulary):
            raise TypeError("vocabulary must be a Vocabulary")
        if model.vocab_size != len(vocabulary):
            raise ValueError(
                f"model vocab_size ({model.vocab_size}) does not match vocabulary size ({len(vocabulary)})"
            )
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
            raise ValueError("top_k must be a positive integer")
        self.model = model
        self.vocabulary = vocabulary
        self.top_k = int(top_k)
        self.tokenizer = tokenizer or Tokenizer()
        self.metadata: dict[str, Any] = dict(metadata or {})
        self._word_ids: tuple[int, ...] = tuple(vocabulary.word_ids)

    # ------------------------------------------------------------------ props
    @property
    def context_length(self) -> int:
        return self.model.context_length

    @property
    def vocab_size(self) -> int:
        return len(self.vocabulary)

    @property
    def word_suggestion_count(self) -> int:
        return len(self._word_ids)

    def _context_window(self, tokens: Sequence[str]) -> list[int]:
        ids = self.vocabulary.encode(tokens, add_bos=False)
        c = self.context_length
        if len(ids) < c:
            ids = [self.vocabulary.bos_id] + ids
            padding = c - len(ids)
            if padding > 0:
                ids = [self.vocabulary.pad_id] * padding + ids
        else:
            ids = ids[-c:]
        return list(ids)

    # -------------------------------------------------------------- prediction
    def predict(
        self,
        context: str | Sequence[str] | None,
        top_k: int | None = None,
    ) -> list[Prediction]:
        """Return word suggestions for the recent text, highest probability first."""
        k = self.top_k if top_k is None else top_k
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise ValueError("top_k must be a positive integer")

        if context is None:
            tokens: list[str] = []
        elif isinstance(context, str):
            # Align inference context with sentence-level training boundaries
            # so previous sentences do not pollute the <BOS> context window.
            sentences = self.tokenizer.tokenize_sentences(context)
            stripped = context.rstrip()
            if not sentences:
                tokens = []
            elif stripped.endswith((".", "!", "?")):
                tokens = []
            else:
                tokens = list(sentences[-1])
        else:
            tokens = [str(token) for token in context]

        window = self._context_window(tokens)
        probabilities = np.asarray(
            self.model.forward(np.asarray([window], dtype=np.int64))[0], dtype=np.float64
        )
        if probabilities.ndim != 1 or len(probabilities) != len(self.vocabulary):
            raise RuntimeError("model returned probabilities with an unexpected shape")

        candidates: list[tuple[int, float]] = [
            (token_id, float(probabilities[token_id])) for token_id in self._word_ids
        ]
        # Descending probability, ascending token ID for deterministic ties.
        candidates.sort(key=lambda item: (-item[1], item[0]))
        return [
            Prediction(
                word=self.vocabulary.token(token_id),
                probability=prob,
                token_id=token_id,
            )
            for token_id, prob in candidates[:k]
        ]

    suggest = predict

    def predict_words(
        self, context: str | Sequence[str] | None, top_k: int | None = None
    ) -> list[str]:
        return [prediction.word for prediction in self.predict(context, top_k=top_k)]

    def predict_dicts(
        self, context: str | Sequence[str] | None, top_k: int | None = None
    ) -> list[dict[str, Any]]:
        return [prediction.to_dict() for prediction in self.predict(context, top_k=top_k)]


# ---------------------------------------------------------------------------
# Persistence helpers
# ---------------------------------------------------------------------------
def _config_to_dict(config: Any) -> dict[str, Any]:
    if config is None:
        return {}
    if hasattr(config, "to_dict"):
        return dict(config.to_dict())
    if isinstance(config, Mapping):
        return dict(config)
    raise TypeError("config must be a mapping, an object with to_dict(), or None")


def _json_number(value: Any) -> Any:
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, dict):
        return {str(k): _json_number(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_number(v) for v in value]
    return value


def save_model(
    model: NeuralLanguageModel,
    vocabulary: Vocabulary,
    config: Any = None,
    *,
    meta_path: str | Path,
    weights_path: str | Path | None = None,
    npz_path: str | Path | None = None,
    history: Any = None,
    metrics: Mapping[str, Any] | None = None,
    tokenizer: Tokenizer | None = None,
    extra_metadata: Mapping[str, Any] | None = None,
) -> tuple[Path, Path]:
    """Save weights and versioned metadata atomically.

    ``model_weights.txt`` (plain UTF-8 text) is written unless the supplied
    weights path ends in ``.npz``, in which case legacy NumPy binary output is
    produced.  ``npz_path`` is accepted as a backward-compatible alias for
    ``weights_path``.  Returns ``(weights_path, meta_path)``.
    """
    if not isinstance(model, NeuralLanguageModel):
        raise TypeError("model must be a NeuralLanguageModel")
    if not isinstance(vocabulary, Vocabulary):
        raise TypeError("vocabulary must be a Vocabulary")
    if model.vocab_size != len(vocabulary):
        raise ValueError("model vocab_size does not match vocabulary size")
    if weights_path is None:
        weights_path = npz_path
    elif npz_path is not None and Path(npz_path) != Path(weights_path):
        raise ValueError("Specify either weights_path or npz_path, not two different paths")
    if weights_path is None:
        raise ValueError("weights_path is required")

    config_dict = _config_to_dict(config)
    if history is not None and hasattr(history, "to_dict"):
        history_dict = dict(history.to_dict())
    elif isinstance(history, Mapping):
        history_dict = dict(history)
    else:
        history_dict = {}

    for name, array in model.params.items():
        if not np.all(np.isfinite(array)):
            raise ValueError(f"refusing to save non-finite parameter {name!r}")

    weights_destination = Path(weights_path)
    weights_format = (
        "numpy_npz" if weights_destination.suffix.lower() == ".npz" else "text"
    )
    metadata: dict[str, Any] = {
        "schema_version": MODEL_SCHEMA_VERSION,
        "model_version": MODEL_VERSION,
        "architecture": ARCHITECTURE,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "context_length": model.context_length,
        "embedding_dim": model.embedding_dim,
        "hidden_dim": model.hidden_dim,
        "vocab_size": model.vocab_size,
        "parameter_count": model.parameter_count,
        "weights_file": weights_destination.name,
        "weights_format": weights_format,
        "special_tokens": list(vocabulary.special_tokens),
        "tokenizer": {
            "name": "TypeBoardTokenizer",
            "version": 1,
            "normalization": "NFKC + casefold + whitespace collapse",
            "type": type(tokenizer or Tokenizer()).__name__,
        },
        "config": _json_number(config_dict),
        "training": _json_number(config_dict),
        "metrics": _json_number(dict(metrics or {})),
        "history": _json_number(history_dict),
        "vocabulary": vocabulary.to_list(),
        "token_counts": {str(k): int(v) for k, v in vocabulary.counts.items()},
    }
    if extra_metadata:
        for key, value in extra_metadata.items():
            metadata[str(key)] = _json_number(value)

    meta_destination = Path(meta_path)
    weights_destination.parent.mkdir(parents=True, exist_ok=True)
    meta_destination.parent.mkdir(parents=True, exist_ok=True)

    tmp_weights = weights_destination.with_name(weights_destination.name + ".tmp")
    tmp_meta = meta_destination.with_name(meta_destination.name + ".tmp")
    try:
        if weights_format == "numpy_npz":
            with open(tmp_weights, "wb") as handle:
                np.savez_compressed(handle, **model.params)
        else:
            with open(tmp_weights, "w", encoding="utf-8", newline="\n") as handle:
                model.write_text(handle)
        with open(tmp_meta, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(metadata, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
        os.replace(tmp_weights, weights_destination)
        os.replace(tmp_meta, meta_destination)
    except Exception:
        for temporary in (tmp_weights, tmp_meta):
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass
        raise

    return weights_destination, meta_destination


def _resolve_meta_path(weights_path: Path, meta_path: str | Path | None) -> Path:
    if meta_path is not None:
        return Path(meta_path)
    in_directory = weights_path.parent / MODEL_META_NAME
    if in_directory.exists():
        return in_directory
    return weights_path.with_suffix(".json")


def load_model(
    weights_path: str | Path | None = None,
    meta_path: str | Path | None = None,
    top_k: int = 3,
    *,
    npz_path: str | Path | None = None,
) -> NextWordPredictor:
    """Load and validate a trained model from weights + JSON metadata.

    Plain-text ``model_weights.txt`` is the canonical format; a legacy
    ``.npz`` weights file is also accepted.  ``npz_path`` is an alias for
    ``weights_path`` kept for backwards compatibility.
    """
    if weights_path is None:
        weights_path = npz_path
    elif npz_path is not None and Path(npz_path) != Path(weights_path):
        raise ModelLoadError("Specify either weights_path or npz_path, not two different paths")
    if weights_path is None:
        raise ModelLoadError("No model weights path was provided.")
    weights_file = Path(weights_path)
    meta_file = _resolve_meta_path(weights_file, meta_path)

    if not weights_file.exists():
        raise ModelLoadError(
            f"No trained model weights were found at '{weights_file}'. "
            "Train the model from the ANN Training tab or run the training tool."
        )
    if not meta_file.exists():
        raise ModelLoadError(
            f"Model metadata file '{meta_file}' is missing. "
            "Retrain the model to regenerate matching weights and metadata."
        )

    try:
        metadata = json.loads(meta_file.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ModelLoadError(
            f"Model metadata '{meta_file}' is not valid JSON "
            f"(line {exc.lineno}, column {exc.colno}: {exc.msg}). Retrain the model."
        ) from exc
    except (OSError, UnicodeDecodeError) as exc:
        raise ModelLoadError(f"Could not read model metadata '{meta_file}': {exc}") from exc

    if not isinstance(metadata, dict):
        raise ModelLoadError("Model metadata root must be a JSON object.")

    schema_version = metadata.get("schema_version")
    if isinstance(schema_version, bool) or schema_version != MODEL_SCHEMA_VERSION:
        raise ModelLoadError(
            f"Unsupported model metadata schema_version {schema_version!r}; "
            f"expected {MODEL_SCHEMA_VERSION}. Retrain the model."
        )
    architecture = metadata.get("architecture")
    if architecture != ARCHITECTURE:
        raise ModelLoadError(
            f"Unsupported model architecture {architecture!r}; expected '{ARCHITECTURE}'."
        )

    dimensions: dict[str, int] = {}
    for field in ("context_length", "embedding_dim", "hidden_dim", "vocab_size"):
        value = metadata.get(field)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ModelLoadError(
                f"Model metadata field '{field}' must be a positive integer (got {value!r})."
            )
        dimensions[field] = value

    raw_vocabulary = metadata.get("vocabulary")
    if not isinstance(raw_vocabulary, list) or not all(isinstance(t, str) for t in raw_vocabulary):
        raise ModelLoadError("Model metadata 'vocabulary' must be a list of strings.")
    if len(raw_vocabulary) != dimensions["vocab_size"]:
        raise ModelLoadError(
            f"Model vocabulary length ({len(raw_vocabulary)}) does not match "
            f"metadata vocab_size ({dimensions['vocab_size']})."
        )
    if len(set(raw_vocabulary)) != len(raw_vocabulary):
        raise ModelLoadError("Model vocabulary contains duplicate tokens.")

    if "special_tokens" in metadata:
        raw_specials = metadata.get("special_tokens")
        if not isinstance(raw_specials, list) or not raw_specials:
            raise ModelLoadError(
                "Model metadata 'special_tokens' must be a non-empty list "
                "matching ['<PAD>', '<UNK>', '<BOS>']."
            )
        special_tokens = tuple(raw_specials)
    else:
        special_tokens = vocabulary_default_specials()
    from .tokenizer import SPECIAL_TOKENS

    if special_tokens != SPECIAL_TOKENS:
        raise ModelLoadError(
            "Model metadata special_tokens must be exactly "
            "['<PAD>', '<UNK>', '<BOS>'] in that fixed ID order."
        )
    if tuple(raw_vocabulary[: len(special_tokens)]) != special_tokens:
        raise ModelLoadError(
            "Model vocabulary must begin with the reserved special tokens "
            "['<PAD>', '<UNK>', '<BOS>'] in fixed ID order."
        )
    raw_counts = metadata.get("token_counts")
    counts = raw_counts if isinstance(raw_counts, dict) else None
    try:
        vocabulary = Vocabulary.from_list(
            raw_vocabulary, counts=counts, special_tokens=special_tokens
        )
    except (ValueError, TypeError) as exc:
        raise ModelLoadError(f"Model vocabulary is invalid: {exc}") from exc

    seed = 42
    config_meta = metadata.get("config", {})
    if isinstance(config_meta, dict):
        raw_seed = config_meta.get("seed")
        if isinstance(raw_seed, int) and not isinstance(raw_seed, bool):
            seed = int(raw_seed)

    try:
        model = NeuralLanguageModel.from_weights(
            weights_file,
            vocab_size=dimensions["vocab_size"],
            context_length=dimensions["context_length"],
            embedding_dim=dimensions["embedding_dim"],
            hidden_dim=dimensions["hidden_dim"],
            seed=seed,
        )
    except (ValueError, FileNotFoundError, OSError) as exc:
        raise ModelLoadError(
            f"Could not load model weights from '{weights_file}': {exc}. Retrain the model."
        ) from exc

    return NextWordPredictor(
        model=model,
        vocabulary=vocabulary,
        top_k=top_k,
        metadata=metadata,
    )


def vocabulary_default_specials() -> tuple[str, ...]:
    from .tokenizer import SPECIAL_TOKENS

    return SPECIAL_TOKENS


def load_model_from_dir(models_dir: str | Path, top_k: int = 3) -> NextWordPredictor:
    """Load canonical weights + metadata from a directory.

    Prefers plain-text ``model_weights.txt`` and falls back to a legacy
    ``model.npz`` if no text weights exist.  Metadata is ``model_meta.json``.
    """
    directory = Path(models_dir)
    weights_file = directory / MODEL_WEIGHTS_NAME
    if not weights_file.is_file():
        legacy = directory / MODEL_LEGACY_NPZ_NAME
        if legacy.is_file():
            weights_file = legacy
    return load_model(weights_file, directory / MODEL_META_NAME, top_k=top_k)


# Alias used by some callers.
load_predictor = load_model
