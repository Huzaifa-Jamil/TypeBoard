"""Training loop, configuration, and model artifact saving for the ANN.

Training is CPU-only, deterministic given the configured seed, and designed
for a modest laptop.  The loop implements mini-batch gradient descent using
our manual :class:`~ai.optimizer.Adam` optimizer and
:meth:`~ai.neural_network.NeuralLanguageModel.loss_and_gradients` backprop.

Vocabulary is built only from the training sentence split, and validation
sentences are disjoint from training sentences whenever the corpus contains
at least two sentences, reducing leakage from overlapping context windows.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np

from .dataset import (
    Dataset,
    build_examples,
    read_corpus_text,
    split_dataset,
)
from .metrics import evaluate_model, perplexity_from_loss
from .neural_network import NeuralLanguageModel
from .optimizer import Adam
from .predictor import MODEL_META_NAME, MODEL_WEIGHTS_NAME, save_model
from .tokenizer import Tokenizer
from .vocabulary import Vocabulary

__all__ = [
    "TrainingConfig",
    "TrainingHistory",
    "TrainingResult",
    "Trainer",
    "default_corpus_path",
    "default_models_dir",
    "load_default_training_config",
]

ProgressCallback = Callable[[dict[str, Any]], None]
StopCheck = Callable[[], bool]


def default_corpus_path() -> Path:
    return Path(__file__).resolve().parent.parent / "data" / "corpus.txt"


def default_models_dir() -> Path:
    return Path(__file__).resolve().parent.parent / "models"


def load_default_training_config(config_path: str | Path | None = None) -> "TrainingConfig":
    """Load model hyperparameters from ``config.json`` with safe fallbacks."""
    path = Path(config_path) if config_path is not None else (
        Path(__file__).resolve().parent.parent / "config.json"
    )
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        model_section = data.get("model", data) if isinstance(data, dict) else {}
        if not isinstance(model_section, dict):
            model_section = {}
        return TrainingConfig.from_mapping(model_section)
    except (OSError, ValueError, json.JSONDecodeError):
        return TrainingConfig()


def _require_int(name: str, value: Any, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum} (got {value!r})")
    return int(value)


def _require_float(name: str, value: Any, *, minimum: float = 0.0, strict: bool = True) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number (got {value!r})")
    number = float(value)
    if not np.isfinite(number) or (number <= minimum if strict else number < minimum):
        comparator = ">" if strict else ">="
        raise ValueError(f"{name} must be {comparator} {minimum} (got {value!r})")
    return number


@dataclass
class TrainingConfig:
    """Hyperparameters for ANN architecture, data preparation, and training."""

    context_length: int = 3
    embedding_dim: int = 32
    hidden_dim: int = 96
    batch_size: int = 64
    learning_rate: float = 0.001
    epochs: int = 20
    min_frequency: int = 2
    validation_fraction: float = 0.1
    seed: int = 42
    weight_decay: float = 0.0
    clip_norm: float | None = None

    def __post_init__(self) -> None:
        self.context_length = _require_int("context_length", self.context_length, 1)
        self.embedding_dim = _require_int("embedding_dim", self.embedding_dim, 1)
        self.hidden_dim = _require_int("hidden_dim", self.hidden_dim, 1)
        self.batch_size = _require_int("batch_size", self.batch_size, 1)
        self.learning_rate = _require_float("learning_rate", self.learning_rate, minimum=0.0)
        self.epochs = _require_int("epochs", self.epochs, 1)
        self.min_frequency = _require_int("min_frequency", self.min_frequency, 1)
        if isinstance(self.validation_fraction, bool) or not isinstance(
            self.validation_fraction, (int, float)
        ):
            raise ValueError("validation_fraction must be a number between 0 and 1")
        fraction = float(self.validation_fraction)
        if not (0.0 <= fraction <= 1.0) or not np.isfinite(fraction):
            raise ValueError("validation_fraction must be between 0 and 1")
        self.validation_fraction = fraction
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise ValueError("seed must be an integer")
        self.seed = int(self.seed)
        self.weight_decay = _require_float(
            "weight_decay", self.weight_decay, minimum=0.0, strict=False
        )
        if self.clip_norm is not None:
            self.clip_norm = _require_float("clip_norm", self.clip_norm, minimum=0.0)

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any] | None) -> "TrainingConfig":
        if data is None:
            return cls()
        if not isinstance(data, Mapping):
            raise TypeError("training configuration must be a mapping")
        allowed = {
            "context_length",
            "embedding_dim",
            "hidden_dim",
            "batch_size",
            "learning_rate",
            "epochs",
            "min_frequency",
            "validation_fraction",
            "seed",
            "weight_decay",
            "clip_norm",
        }
        return cls(**{key: data[key] for key in allowed if key in data})

    def to_dict(self) -> dict[str, Any]:
        return {
            "context_length": self.context_length,
            "embedding_dim": self.embedding_dim,
            "hidden_dim": self.hidden_dim,
            "batch_size": self.batch_size,
            "learning_rate": self.learning_rate,
            "epochs": self.epochs,
            "min_frequency": self.min_frequency,
            "validation_fraction": self.validation_fraction,
            "seed": self.seed,
            "weight_decay": self.weight_decay,
            "clip_norm": self.clip_norm,
        }


@dataclass
class TrainingHistory:
    """Per-epoch metrics recorded during training."""

    epochs: list[int] = field(default_factory=list)
    train_loss: list[float] = field(default_factory=list)
    val_loss: list[float] = field(default_factory=list)
    train_top1: list[float] = field(default_factory=list)
    train_top3: list[float] = field(default_factory=list)
    val_top1: list[float] = field(default_factory=list)
    val_top3: list[float] = field(default_factory=list)
    duration_seconds: float = 0.0

    def add(
        self,
        epoch: int,
        *,
        train_loss: float,
        val_loss: float,
        train_top1: float,
        train_top3: float,
        val_top1: float,
        val_top3: float,
    ) -> None:
        self.epochs.append(int(epoch))
        self.train_loss.append(float(train_loss))
        self.val_loss.append(float(val_loss))
        self.train_top1.append(float(train_top1))
        self.train_top3.append(float(train_top3))
        self.val_top1.append(float(val_top1))
        self.val_top3.append(float(val_top3))

    def to_dict(self) -> dict[str, Any]:
        return {
            "epochs": list(self.epochs),
            "train_loss": list(self.train_loss),
            "val_loss": list(self.val_loss),
            "train_top1_accuracy": list(self.train_top1),
            "train_top3_accuracy": list(self.train_top3),
            "val_top1_accuracy": list(self.val_top1),
            "val_top3_accuracy": list(self.val_top3),
            "duration_seconds": float(self.duration_seconds),
        }


@dataclass
class TrainingResult:
    """Everything produced by one training run."""

    config: TrainingConfig
    model: NeuralLanguageModel
    vocabulary: Vocabulary
    history: TrainingHistory
    metrics: dict[str, Any]
    train_dataset: Dataset
    validation_dataset: Dataset
    model_paths: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "config": self.config.to_dict(),
            "vocabulary_size": len(self.vocabulary),
            "metrics": dict(self.metrics),
            "history": self.history.to_dict(),
            "model_paths": list(self.model_paths),
        }


class Trainer:
    """Prepares datasets and trains the feed-forward next-word ANN."""

    def __init__(
        self,
        config: TrainingConfig | Mapping[str, Any] | None = None,
        tokenizer: Tokenizer | None = None,
    ) -> None:
        if config is None:
            self.config = load_default_training_config()
        elif isinstance(config, TrainingConfig):
            self.config = config
        elif isinstance(config, Mapping):
            self.config = TrainingConfig.from_mapping(config)
        else:
            raise TypeError("config must be a TrainingConfig, mapping, or None")
        self.tokenizer = tokenizer or Tokenizer()

        self.vocabulary: Vocabulary | None = None
        self.train_dataset: Dataset | None = None
        self.validation_dataset: Dataset | None = None
        self.sentences: list[list[str]] = []
        self.corpus_source: str = ""
        self.last_result: TrainingResult | None = None

    # ------------------------------------------------------------------ data
    def _split_tokenized_sentences(
        self, sentences: list[list[str]]
    ) -> tuple[list[list[str]], list[list[str]]]:
        cfg = self.config
        if len(sentences) >= 2 and cfg.validation_fraction > 0.0:
            order = list(range(len(sentences)))
            random.Random(cfg.seed).shuffle(order)
            val_count = int(round(len(sentences) * cfg.validation_fraction))
            val_count = max(1, min(val_count, len(sentences) - 1))
            val_set = set(order[:val_count])
            train = [sentence for index, sentence in enumerate(sentences) if index not in val_set]
            validation = [sentence for index, sentence in enumerate(sentences) if index in val_set]

            # Avoid validation leakage from exact duplicate sentences (for
            # example, a practice sentence intentionally repeated many times in
            # the corpus).  If validation still has unique unseen sentences,
            # keep only those for validation and move duplicate copies into
            # training so the repeated practice helps learning.  When every
            # validation sentence is a duplicate (a tiny duplicate-only
            # corpus), fall back to the original split so validation is not
            # empty.
            train_keys = {tuple(sentence) for sentence in train}
            duplicates = [s for s in validation if tuple(s) in train_keys]
            unique_validation = [s for s in validation if tuple(s) not in train_keys]
            if unique_validation:
                train.extend(duplicates)
                validation = unique_validation
            return train, validation
        return list(sentences), []

    def prepare_corpus(
        self,
        corpus_text: str | None = None,
        corpus_path: str | Path | None = None,
    ) -> tuple[Vocabulary, Dataset, Dataset]:
        """Tokenize corpus, split sentences, build vocab on train, build examples."""
        if corpus_text is None:
            if corpus_path is None:
                source = default_corpus_path()
                source_label = "data/corpus.txt"
            else:
                source = Path(corpus_path)
                source_label = str(source)
            if not source.is_file():
                raise FileNotFoundError(
                    f"Corpus file not found: {source}. Import a corpus or restore the bundled data/corpus.txt."
                )
            corpus_text = read_corpus_text(source)
            self.corpus_source = source_label
        elif corpus_path is not None:
            self.corpus_source = str(corpus_path)
        else:
            self.corpus_source = "<in-memory text>"

        sentences = [s for s in self.tokenizer.tokenize_sentences(corpus_text) if s]
        if not sentences:
            raise ValueError("Corpus contains no usable sentences after tokenization.")

        cfg = self.config
        train_sentences, validation_sentences = self._split_tokenized_sentences(sentences)

        # Build the vocabulary only from training sentences to avoid leakage.
        counts: Counter[str] = Counter()
        for sentence in train_sentences:
            counts.update(sentence)
        vocabulary = Vocabulary.from_counts(counts, min_frequency=cfg.min_frequency)
        if len(vocabulary) <= len(vocabulary.special_tokens):
            raise ValueError(
                "Vocabulary is empty after the minimum frequency filter. "
                "Add more training text or lower min_frequency."
            )

        train_dataset = build_examples(
            train_sentences, vocabulary, cfg.context_length
        )
        validation_dataset = build_examples(
            validation_sentences, vocabulary, cfg.context_length
        )
        if len(train_dataset) == 0:
            raise ValueError(
                "No training examples could be built. Add more sentences to the corpus "
                "or lower min_frequency."
            )
        if validation_sentences and len(validation_dataset) == 0:
            # Fallback only when all validation targets are unknown to the training
            # vocabulary: split examples instead of training without validation.
            all_dataset = build_examples(sentences, vocabulary, cfg.context_length)
            split = split_dataset(all_dataset, cfg.validation_fraction, cfg.seed)
            train_dataset, validation_dataset = split.train, split.validation

        self.sentences = sentences
        self.vocabulary = vocabulary
        self.train_dataset = train_dataset
        self.validation_dataset = validation_dataset
        return vocabulary, train_dataset, validation_dataset

    # ----------------------------------------------------------------- train
    def train(
        self,
        corpus_text: str | None = None,
        corpus_path: str | Path | None = None,
        *,
        progress_callback: ProgressCallback | None = None,
        should_stop: StopCheck | None = None,
        save: bool = False,
        models_dir: str | Path | None = None,
        weights_path: str | Path | None = None,
        meta_path: str | Path | None = None,
        npz_path: str | Path | None = None,
    ) -> TrainingResult:
        """Train the ANN and optionally save model artifacts.

        ``progress_callback`` receives a dictionary after each epoch; it is
        called from the training thread, so GUI callers must marshal UI updates
        through their thread-safe queue/``after`` mechanism.  Saving writes the
        transportable plain-text ``model_weights.txt`` plus ``model_meta.json``
        unless an explicit ``.npz`` weights path is supplied.
        """
        cfg = self.config
        if corpus_text is not None or corpus_path is not None or self.vocabulary is None:
            self.prepare_corpus(corpus_text=corpus_text, corpus_path=corpus_path)

        assert self.vocabulary is not None
        assert self.train_dataset is not None
        assert self.validation_dataset is not None
        vocabulary = self.vocabulary
        train_dataset = self.train_dataset
        validation_dataset = self.validation_dataset

        model = NeuralLanguageModel(
            vocab_size=len(vocabulary),
            context_length=cfg.context_length,
            embedding_dim=cfg.embedding_dim,
            hidden_dim=cfg.hidden_dim,
            seed=cfg.seed,
        )
        optimizer = Adam(
            model.params,
            learning_rate=cfg.learning_rate,
            weight_decay=cfg.weight_decay,
            clip_norm=cfg.clip_norm,
        )
        rng = np.random.default_rng(cfg.seed)
        special_ids = sorted(vocabulary.special_ids)
        has_validation = len(validation_dataset) > 0

        history = TrainingHistory()
        started = time.perf_counter()
        epochs_completed = 0

        for epoch in range(1, cfg.epochs + 1):
            if should_stop is not None and should_stop():
                break

            running_loss = 0.0
            seen = 0
            for batch_contexts, batch_targets in train_dataset.batches(
                cfg.batch_size, shuffle=True, rng=rng
            ):
                batch_loss, gradients = model.loss_and_gradients(batch_contexts, batch_targets)
                if not np.isfinite(batch_loss):
                    raise FloatingPointError(
                        f"Training loss became non-finite at epoch {epoch}; stopping."
                    )
                optimizer.step(gradients)
                batch_count = len(batch_contexts)
                running_loss += batch_loss * batch_count
                seen += batch_count
            train_loss = running_loss / max(1, seen)

            train_eval = evaluate_model(
                model, train_dataset, batch_size=256, exclude_ids=special_ids
            )
            if has_validation:
                val_eval = evaluate_model(
                    model, validation_dataset, batch_size=256, exclude_ids=special_ids
                )
            else:
                val_eval = dict(train_eval)

            history.add(
                epoch,
                train_loss=train_loss,
                val_loss=float(val_eval["loss"]),
                train_top1=float(train_eval["top1_accuracy"]),
                train_top3=float(train_eval["top3_accuracy"]),
                val_top1=float(val_eval["top1_accuracy"]),
                val_top3=float(val_eval["top3_accuracy"]),
            )
            epochs_completed = epoch
            payload = {
                "event": "epoch",
                "epoch": epoch,
                "epochs": cfg.epochs,
                "progress": epoch / cfg.epochs,
                "train_loss": float(train_loss),
                "val_loss": float(val_eval["loss"]),
                "train_top1_accuracy": float(train_eval["top1_accuracy"]),
                "train_top3_accuracy": float(train_eval["top3_accuracy"]),
                "val_top1_accuracy": float(val_eval["top1_accuracy"]),
                "val_top3_accuracy": float(val_eval["top3_accuracy"]),
                "duration_seconds": time.perf_counter() - started,
            }
            if progress_callback is not None:
                progress_callback(payload)

        history.duration_seconds = time.perf_counter() - started
        if not history.epochs:
            # Stopped before completing an epoch: still report initial metrics.
            initial = evaluate_model(model, train_dataset, exclude_ids=special_ids)
            history.add(
                0,
                train_loss=float(initial["loss"]),
                val_loss=float(initial["loss"]),
                train_top1=float(initial["top1_accuracy"]),
                train_top3=float(initial["top3_accuracy"]),
                val_top1=float(initial["top1_accuracy"]),
                val_top3=float(initial["top3_accuracy"]),
            )

        final_val_loss = history.val_loss[-1]
        final_train_loss = history.train_loss[-1]
        best_index = int(np.argmin(history.val_loss))
        metrics: dict[str, Any] = {
            "final_train_loss": float(final_train_loss),
            "final_validation_loss": float(final_val_loss),
            "validation_loss": float(final_val_loss),
            "training_loss": float(final_train_loss),
            "top1_accuracy": float(history.val_top1[-1]),
            "top3_accuracy": float(history.val_top3[-1]),
            "train_top1_accuracy": float(history.train_top1[-1]),
            "train_top3_accuracy": float(history.train_top3[-1]),
            "perplexity": perplexity_from_loss(final_val_loss),
            "best_validation_loss": float(history.val_loss[best_index]),
            "best_epoch": int(history.epochs[best_index]),
            "epochs_completed": int(epochs_completed),
            "configured_epochs": int(cfg.epochs),
            "vocab_size": len(vocabulary),
            "num_train_examples": len(train_dataset),
            "num_validation_examples": len(validation_dataset),
            "validation_used_train_fallback": not has_validation,
            "duration_seconds": float(history.duration_seconds),
        }

        result = TrainingResult(
            config=cfg,
            model=model,
            vocabulary=vocabulary,
            history=history,
            metrics=metrics,
            train_dataset=train_dataset,
            validation_dataset=validation_dataset,
        )
        self.last_result = result

        if save:
            if epochs_completed > 0:
                self.save_result(
                    result,
                    models_dir=models_dir,
                    weights_path=weights_path,
                    meta_path=meta_path,
                    npz_path=npz_path,
                )
            else:
                result.model_paths = ()

        if progress_callback is not None:
            progress_callback(
                {
                    "event": "done",
                    "epoch": epochs_completed,
                    "epochs": cfg.epochs,
                    "progress": 1.0,
                    "metrics": dict(metrics),
                    "duration_seconds": float(history.duration_seconds),
                }
            )
        return result

    def train_from_file(
        self,
        corpus_path: str | Path,
        **kwargs: Any,
    ) -> TrainingResult:
        return self.train(corpus_path=corpus_path, **kwargs)

    # ------------------------------------------------------------------ save
    def save_result(
        self,
        result: TrainingResult | None = None,
        *,
        models_dir: str | Path | None = None,
        weights_path: str | Path | None = None,
        meta_path: str | Path | None = None,
        npz_path: str | Path | None = None,
    ) -> tuple[Path, Path]:
        result = result or self.last_result
        if result is None:
            raise ValueError("No training result is available to save")
        if weights_path is None:
            weights_path = npz_path
        elif npz_path is not None and Path(npz_path) != Path(weights_path):
            raise ValueError("Specify either weights_path or npz_path, not two different paths")

        if weights_path is None and meta_path is None:
            base = Path(models_dir) if models_dir is not None else default_models_dir()
            weights = base / MODEL_WEIGHTS_NAME
            meta = base / MODEL_META_NAME
        elif weights_path is not None and meta_path is None:
            weights = Path(weights_path)
            meta = weights.parent / MODEL_META_NAME
        elif weights_path is None and meta_path is not None:
            meta = Path(meta_path)
            weights = meta.parent / MODEL_WEIGHTS_NAME
        else:
            weights = Path(weights_path)  # type: ignore[arg-type]
            meta = Path(meta_path)  # type: ignore[arg-type]

        paths = save_model(
            result.model,
            result.vocabulary,
            config=result.config,
            weights_path=weights,
            meta_path=meta,
            history=result.history,
            metrics=result.metrics,
            tokenizer=self.tokenizer,
            extra_metadata={
                "corpus_source": self.corpus_source or "bundled data/corpus.txt",
                "dataset": {
                    "num_train_examples": len(result.train_dataset),
                    "num_validation_examples": len(result.validation_dataset),
                    "num_sentences": len(self.sentences),
                },
            },
        )
        result.model_paths = [str(paths[0]), str(paths[1])]
        return paths

    save = save_result


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train the TypeBoard next-word ANN")
    parser.add_argument("--corpus", default=None, help="Path to a UTF-8 corpus file")
    parser.add_argument("--config", default=None, help="Path to config.json")
    parser.add_argument(
        "--models-dir",
        default=None,
        help="Directory for model_weights.txt and model_meta.json",
    )
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    if args.config is not None and not Path(args.config).is_file():
        print(f"Error: config file not found: {args.config}", file=sys.stderr)
        return 1
    config = load_default_training_config(args.config)
    if args.epochs is not None:
        if args.epochs < 1:
            print(f"Error: --epochs must be a positive integer (got {args.epochs})", file=sys.stderr)
            return 1
        config = TrainingConfig.from_mapping({**config.to_dict(), "epochs": args.epochs})
    trainer = Trainer(config)

    def report(payload: dict[str, Any]) -> None:
        if args.quiet or payload.get("event") != "epoch":
            return
        print(
            f"epoch {payload['epoch']:>3}/{payload['epochs']} | "
            f"train_loss={payload['train_loss']:.4f} | "
            f"val_loss={payload['val_loss']:.4f} | "
            f"val_top1={payload['val_top1_accuracy']:.3f} | "
            f"val_top3={payload['val_top3_accuracy']:.3f}",
            flush=True,
        )

    result = trainer.train(
        corpus_path=args.corpus,
        progress_callback=report,
        save=True,
        models_dir=args.models_dir,
    )
    m = result.metrics
    print(
        f"Saved model to {result.model_paths[0]} and {result.model_paths[1]}\n"
        f"vocab={m['vocab_size']} train_examples={m['num_train_examples']} "
        f"val_examples={m['num_validation_examples']}\n"
        f"final_train_loss={m['final_train_loss']:.4f} "
        f"final_validation_loss={m['final_validation_loss']:.4f}\n"
        f"top1_accuracy={m['top1_accuracy']:.4f} top3_accuracy={m['top3_accuracy']:.4f} "
        f"perplexity={m['perplexity']:.2f}"
    )
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    raise SystemExit(_main())
