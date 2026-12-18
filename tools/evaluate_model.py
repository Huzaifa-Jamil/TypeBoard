#!/usr/bin/env python3
"""Evaluate a saved TypeBoard ANN on the deterministic validation split.

Usage::

    python tools/evaluate_model.py [--models-dir PATH] [--corpus PATH]
                                   [--config PATH]

The saved model is loaded from ``model_weights.txt`` (or legacy ``model.npz``)
plus ``model_meta.json``.  The validation split is rebuilt from the corpus
with the same deterministic rules used by ``ai.trainer.Trainer`` and ranked
with the saved vocabulary, excluding the reserved special-token IDs from
top-k accuracy exactly as the trainer does.  Computed metrics are printed
alongside the metrics recorded in ``model_meta.json``; nothing is fabricated.
"""

from __future__ import annotations

import argparse
import math
import random
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai import (  # noqa: E402
    ModelLoadError,
    TrainingConfig,
    build_examples,
    evaluate_model,
    load_default_training_config,
    load_model_from_dir,
    read_corpus_text,
    split_dataset,
)
from ai.predictor import MODEL_LEGACY_NPZ_NAME, MODEL_META_NAME, MODEL_WEIGHTS_NAME  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate a saved TypeBoard ANN on a held-out validation split."
    )
    parser.add_argument(
        "--models-dir",
        default=str(ROOT / "models"),
        help="Directory containing the saved model files (default: project models/)",
    )
    parser.add_argument(
        "--corpus",
        default=None,
        help="Path to the UTF-8 corpus used for validation (default: project data/corpus.txt)",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Path to a config.json file whose split settings should be used",
    )
    return parser


def _split_tokenized_sentences(
    sentences: list[list[str]], config: TrainingConfig
) -> tuple[list[list[str]], list[list[str]]]:
    """Mirror ``ai.trainer.Trainer._split_tokenized_sentences`` exactly."""
    if len(sentences) >= 2 and config.validation_fraction > 0.0:
        order = list(range(len(sentences)))
        random.Random(config.seed).shuffle(order)
        val_count = int(round(len(sentences) * config.validation_fraction))
        val_count = max(1, min(val_count, len(sentences) - 1))
        val_set = set(order[:val_count])
        train = [sentence for index, sentence in enumerate(sentences) if index not in val_set]
        validation = [
            sentence for index, sentence in enumerate(sentences) if index in val_set
        ]

        train_keys = {tuple(sentence) for sentence in train}
        duplicates = [s for s in validation if tuple(s) in train_keys]
        unique_validation = [s for s in validation if tuple(s) not in train_keys]
        if unique_validation:
            train.extend(duplicates)
            validation = unique_validation
        return train, validation
    return list(sentences), []


def _prepare_validation_dataset(
    corpus_path: Path,
    predictor: Any,
    config: TrainingConfig,
) -> tuple[Any, int, int]:
    """Build the validation examples with the saved model's vocabulary."""
    text = read_corpus_text(corpus_path)
    sentences = [s for s in predictor.tokenizer.tokenize_sentences(text) if s]
    if not sentences:
        raise ValueError("Corpus contains no usable sentences after tokenization.")

    _train_sentences, validation_sentences = _split_tokenized_sentences(sentences, config)
    vocabulary = predictor.vocabulary
    validation_dataset = build_examples(
        validation_sentences, vocabulary, config.context_length
    )
    if validation_sentences and len(validation_dataset) == 0:
        # Same fallback as Trainer.prepare_corpus when all validation targets
        # are unknown to the training vocabulary.
        all_examples = build_examples(sentences, vocabulary, config.context_length)
        split = split_dataset(all_examples, config.validation_fraction, config.seed)
        validation_dataset = split.validation
    return validation_dataset, len(sentences), len(validation_sentences)


def _format_value(value: Any, digits: int = 4) -> str:
    if value is None:
        return "not recorded"
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, (int, float)):
        number = float(value)
        if math.isnan(number):
            return "nan"
        if math.isinf(number):
            return "inf" if number > 0 else "-inf"
        return f"{number:.{digits}f}"
    return str(value)


def _metadata_metric(metrics: Mapping[str, Any], *names: str) -> Any:
    for name in names:
        if name in metrics and metrics[name] is not None:
            return metrics[name]
    return None


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    models_dir = Path(args.models_dir)
    corpus_path = (
        Path(args.corpus)
        if args.corpus is not None
        else ROOT / "data" / "corpus.txt"
    )
    try:
        # Load the saved model first; ModelLoadError messages are already
        # friendly and explain missing/corrupt/incompatible artifacts.
        predictor = load_model_from_dir(models_dir)
        metadata = predictor.metadata if isinstance(predictor.metadata, Mapping) else {}

        # Choose split settings: explicit config file wins; otherwise use the
        # config recorded in the model metadata so the split matches training.
        config: TrainingConfig | None = None
        if args.config is not None:
            config_path = Path(args.config)
            if not config_path.is_file():
                raise FileNotFoundError(f"Config file not found: {config_path}")
            config = load_default_training_config(config_path)
        else:
            raw_meta_config = metadata.get("config")
            if isinstance(raw_meta_config, Mapping):
                try:
                    config = TrainingConfig.from_mapping(raw_meta_config)
                except (TypeError, ValueError):
                    config = None
            if config is None:
                config = load_default_training_config()
        if config.context_length != predictor.context_length:
            # Context windows must match the saved model's input dimension.
            config = TrainingConfig.from_mapping(
                {**config.to_dict(), "context_length": predictor.context_length}
            )

        if not corpus_path.is_file():
            raise FileNotFoundError(f"Corpus file not found: {corpus_path}")

        validation_dataset, num_sentences, num_val_sentences = _prepare_validation_dataset(
            corpus_path, predictor, config
        )
        if len(validation_dataset) == 0:
            raise ValueError(
                "The validation split produced no examples. Use a larger corpus "
                "or a validation_fraction greater than 0."
            )

        special_ids = sorted(predictor.vocabulary.special_ids)
        computed = evaluate_model(
            predictor.model,
            validation_dataset,
            batch_size=256,
            exclude_ids=special_ids,
        )
    except ModelLoadError as exc:
        print(f"Evaluation failed: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"Evaluation failed: {exc}", file=sys.stderr)
        return 1

    raw_metrics = metadata.get("metrics")
    meta_metrics: Mapping[str, Any] = raw_metrics if isinstance(raw_metrics, Mapping) else {}
    meta_validation_loss = _metadata_metric(
        meta_metrics, "final_validation_loss", "validation_loss"
    )
    meta_top1 = _metadata_metric(meta_metrics, "top1_accuracy")
    meta_top3 = _metadata_metric(meta_metrics, "top3_accuracy")
    meta_perplexity = _metadata_metric(meta_metrics, "perplexity")
    meta_val_examples = _metadata_metric(meta_metrics, "num_validation_examples")

    weights_display = models_dir / MODEL_WEIGHTS_NAME
    if not weights_display.is_file() and (models_dir / MODEL_LEGACY_NPZ_NAME).is_file():
        weights_display = models_dir / MODEL_LEGACY_NPZ_NAME

    print(f"Model weights:  {weights_display}")
    print(f"Model metadata: {models_dir / MODEL_META_NAME}")
    print(f"Corpus:         {corpus_path}")
    print(
        "Split config:   "
        f"context_length={config.context_length} seed={config.seed} "
        f"validation_fraction={config.validation_fraction} "
        f"min_frequency={config.min_frequency}"
    )
    print(
        f"Sentences:      total={num_sentences} validation={num_val_sentences}"
    )
    print(
        f"Validation examples: computed={computed['num_examples']} "
        f"metadata={_format_value(meta_val_examples, 0) if meta_val_examples is not None else 'not recorded'}"
    )
    print(
        "Top-k ranking excludes reserved special tokens (<PAD>, <UNK>, <BOS>), "
        "matching ai.trainer evaluation."
    )
    print()
    print(f"{'Metric':<24} {'Computed':>14} {'Metadata':>14}")
    print("-" * 54)
    rows = [
        ("validation loss", computed["loss"], meta_validation_loss, 4),
        ("top-1 accuracy", computed["top1_accuracy"], meta_top1, 4),
        ("top-3 accuracy", computed["top3_accuracy"], meta_top3, 4),
        ("perplexity", computed["perplexity"], meta_perplexity, 4),
    ]
    for label, computed_value, metadata_value, digits in rows:
        print(
            f"{label:<24} {_format_value(computed_value, digits):>14} "
            f"{_format_value(metadata_value, digits):>14}"
        )
    return 0


if __name__ == "__main__":  # pragma: no cover - script entry point
    raise SystemExit(main())
