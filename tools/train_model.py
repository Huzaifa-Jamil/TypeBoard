#!/usr/bin/env python3
"""Train the TypeBoard next-word ANN and save canonical plain-text artifacts.

Usage::

    python tools/train_model.py [--corpus PATH] [--models-dir PATH]
                                [--config PATH] [--epochs N] [--quiet]

Writes ``model_weights.txt`` (UTF-8 plain text) and ``model_meta.json`` into
the models directory (default: the project's ``models/`` folder).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai import Trainer, TrainingConfig, load_default_training_config  # noqa: E402
from ai.predictor import MODEL_META_NAME, MODEL_WEIGHTS_NAME  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train the TypeBoard next-word prediction ANN on CPU."
    )
    parser.add_argument(
        "--corpus",
        default=None,
        help="Path to a UTF-8 corpus file (default: project data/corpus.txt)",
    )
    parser.add_argument(
        "--models-dir",
        default=str(ROOT / "models"),
        help="Directory for model_weights.txt and model_meta.json (default: project models/)",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Path to a config.json file containing model hyperparameters",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Override the number of training epochs (positive integer)",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress per-epoch progress output (the final summary is still printed)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.config is not None:
            config_path = Path(args.config)
            if not config_path.is_file():
                raise FileNotFoundError(f"Config file not found: {config_path}")
        config = load_default_training_config(args.config)
        if args.epochs is not None:
            if args.epochs < 1:
                raise ValueError(f"--epochs must be a positive integer (got {args.epochs})")
            config = TrainingConfig.from_mapping(
                {**config.to_dict(), "epochs": int(args.epochs)}
            )
        if args.corpus is not None and not Path(args.corpus).is_file():
            raise FileNotFoundError(f"Corpus file not found: {args.corpus}")

        def report(payload: dict[str, Any]) -> None:
            if args.quiet or payload.get("event") != "epoch":
                return
            print(
                f"epoch {payload['epoch']:>3}/{payload['epochs']} | "
                f"train_loss={payload['train_loss']:.4f} | "
                f"val_loss={payload['val_loss']:.4f} | "
                f"train_top1={payload['train_top1_accuracy']:.3f} | "
                f"val_top1={payload['val_top1_accuracy']:.3f} | "
                f"val_top3={payload['val_top3_accuracy']:.3f}",
                flush=True,
            )

        trainer = Trainer(config)
        result = trainer.train(
            corpus_path=args.corpus,
            progress_callback=report,
            save=True,
            models_dir=args.models_dir,
        )
    except Exception as exc:
        print(f"Training failed: {exc}", file=sys.stderr)
        return 1

    metrics = result.metrics
    models_dir = Path(args.models_dir)
    weights_path = (
        Path(result.model_paths[0])
        if result.model_paths
        else models_dir / MODEL_WEIGHTS_NAME
    )
    meta_path = (
        Path(result.model_paths[1])
        if len(result.model_paths) > 1
        else models_dir / MODEL_META_NAME
    )
    print(f"Saved weights:  {weights_path} (plain-text UTF-8)")
    print(f"Saved metadata: {meta_path}")
    print(f"Vocabulary size:     {metrics['vocab_size']}")
    print(f"Train examples:      {metrics['num_train_examples']}")
    print(f"Validation examples: {metrics['num_validation_examples']}")
    print(
        f"Epochs completed:    {metrics['epochs_completed']}/{metrics['configured_epochs']}"
    )
    print(f"Final train loss:    {metrics['final_train_loss']:.4f}")
    print(f"Final val loss:      {metrics['final_validation_loss']:.4f}")
    print(f"Best val loss:       {metrics['best_validation_loss']:.4f} (epoch {metrics['best_epoch']})")
    print(f"Top-1 accuracy:      {metrics['top1_accuracy']:.4f}")
    print(f"Top-3 accuracy:      {metrics['top3_accuracy']:.4f}")
    print(f"Perplexity:          {metrics['perplexity']:.2f}")
    return 0


if __name__ == "__main__":  # pragma: no cover - script entry point
    raise SystemExit(main())
