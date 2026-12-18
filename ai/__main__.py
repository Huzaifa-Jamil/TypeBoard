"""Command-line entry point for training the TypeBoard ANN (``python -m ai``)."""

from __future__ import annotations

from .trainer import _main

if __name__ == "__main__":  # pragma: no cover - CLI entry point
    raise SystemExit(_main())
