"""Application service bridging TypeBoard settings/paths with the ANN package.

The GUI talks to the trained model through :class:`ModelService`.  Loading and
prediction are deliberately defensive: a missing, corrupt, or incompatible
model never raises into Tkinter event handlers.  Instead, technical details
are logged to the ``typeboard.model`` logger and user-friendly ``error`` /
``warning`` strings are exposed for display.  Training is synchronous and
blocking (intended to be invoked from a GUI worker thread), and errors from
training are logged and then re-raised for the caller to handle.
"""

from __future__ import annotations

import logging
import re
import shutil
import sys
import threading
import unicodedata
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

import ai
from ai import (
    ARCHITECTURE,
    MODEL_LEGACY_NPZ_NAME,
    MODEL_META_NAME,
    MODEL_WEIGHTS_NAME,
    ModelLoadError,
    NeuralLanguageModel,
    NextWordPredictor,
    Prediction,
    Trainer,
    TrainingConfig,
    TrainingResult,
    Vocabulary,
)
from app.paths import AppPaths
from app.settings import Settings

__all__ = ["LOGGER_NAME", "ModelService"]

LOGGER_NAME = "typeboard.model"
_logger = logging.getLogger(LOGGER_NAME)
# Library-style NullHandler: the application's "typeboard" logger attaches the
# real file handler, while tests and tools do not get noisy stderr fallbacks.
_logger.addHandler(logging.NullHandler())

# Characters allowed in an imported corpus filename.  Everything else is
# replaced with an underscore so a user-supplied name can never escape the
# destination directory or contain a Windows-reserved character.
_SAFE_FILENAME_CHARS_RE = re.compile(r"[^A-Za-z0-9._-]+")
_UNDERSCORE_RUN_RE = re.compile(r"_+")
_WINDOWS_RESERVED_NAMES = {
    "CON",
    "PRN",
    "AUX",
    "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}
_MAX_FILENAME_LENGTH = 120


def _positive_int(value: Any) -> int | None:
    """Return ``value`` as a positive int if it is genuinely one, else None."""
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if value >= 1 else None


class ModelService:
    """Owns loading, inference, training, and corpus import for the ANN."""

    def __init__(self, paths: AppPaths, settings: Settings) -> None:
        self.paths = paths
        self.settings = settings

        self.predictor: NextWordPredictor | None = None
        self.error: str | None = None
        self.warning: str | None = None
        self.metadata: dict[str, Any] = {}
        self.weights_path: Path | None = None
        self.meta_path: Path | None = None
        self._context_length: int | None = None
        self._online_updates: int = 0
        self._lock = threading.RLock()

    # ------------------------------------------------------------------ status
    @property
    def is_loaded(self) -> bool:
        """True when a validated predictor is currently available."""
        return self.predictor is not None

    @property
    def model_context_length(self) -> int | None:
        """Context window length of the loaded model, or None when unloaded."""
        return self._context_length

    @property
    def online_updates(self) -> int:
        """Number of online SGD steps applied during typing in this session."""
        return self._online_updates

    def describe_status(self) -> dict[str, Any]:
        """Return a small JSON-friendly summary of the current model state."""
        metrics = self.metadata.get("metrics")
        return {
            "loaded": self.is_loaded,
            "error": self.error,
            "warning": self.warning,
            "context_length": self.model_context_length,
            "weights_path": str(self.weights_path) if self.weights_path else None,
            "meta_path": str(self.meta_path) if self.meta_path else None,
            "metrics": dict(metrics) if isinstance(metrics, Mapping) else {},
        }

    # -------------------------------------------------------------- top_k help
    def _configured_top_k(self) -> int:
        value = _positive_int(getattr(self.settings, "top_k", 3))
        return value if value is not None else 3

    def _top_k_limit(self) -> int:
        limit = 10
        try:
            defaults = self.settings.defaults
            prediction = defaults.get("prediction", {}) if isinstance(defaults, Mapping) else {}
            raw_max = prediction.get("top_k_max", 10) if isinstance(prediction, Mapping) else 10
            value = _positive_int(raw_max)
            if value is not None:
                limit = value
        except Exception:  # defensive: settings should always be well-formed
            limit = 10
        return limit

    def _safe_top_k(self, top_k: int | None, *, default: int | None = None) -> int:
        """Resolve a caller-supplied top_k to a safe positive integer.

        Invalid values fall back to ``default`` (typically the loaded
        predictor's own top_k) or ``settings.top_k``, and large values are
        clamped to the configured ``top_k_max`` so neither GUI input nor
        prediction can raise from an out-of-range rank count.
        """
        base = self._configured_top_k()
        if default is not None:
            default_value = _positive_int(default)
            if default_value is not None:
                base = default_value
        resolved = base if top_k is None else (_positive_int(top_k) or base)
        return max(1, min(resolved, self._top_k_limit()))

    # ----------------------------------------------------------- load / reload
    def _clear_model_state(self) -> None:
        self.predictor = None
        self.metadata = {}
        self.weights_path = None
        self.meta_path = None
        self._context_length = None

    @staticmethod
    def _locate_model_files(directory: Path) -> tuple[Path, Path]:
        """Find the weights (text or legacy npz) and metadata paths in a dir."""
        canonical = directory / MODEL_WEIGHTS_NAME
        legacy = directory / MODEL_LEGACY_NPZ_NAME
        if canonical.is_file():
            weights = canonical
        elif legacy.is_file():
            weights = legacy
        else:
            weights = canonical
        return weights, directory / MODEL_META_NAME

    @staticmethod
    def _short_reason(exc: BaseException, limit: int = 300) -> str:
        text = " ".join(str(exc).split())
        if not text:
            text = type(exc).__name__
        if len(text) > limit:
            text = text[: limit - 1].rstrip() + "..."
        return text

    def _build_load_error(
        self,
        failures: list[tuple[Path, BaseException, bool, bool]],
    ) -> str:
        complete = [item for item in failures if item[2] and item[3]]
        partial = [item for item in failures if item[2] or item[3]]
        if complete:
            reason = self._short_reason(complete[-1][1], limit=350)
            return (
                "The trained model files are corrupt or incompatible and could not be "
                f"loaded ({reason}). Retrain the model from the ANN Training panel or "
                "run tools/train_model.py."
            )
        if partial:
            reason = self._short_reason(partial[-1][1], limit=350)
            return (
                "The trained model is incomplete and could not be loaded "
                f"({reason}). Train the model from the ANN Training panel or run "
                "tools/train_model.py."
            )
        return (
            "No trained model was found. Train the model from the ANN Training panel "
            "or run tools/train_model.py to create model_weights.txt and "
            "model_meta.json."
        )

    def _load_from_directories(self, directories: list[Path], top_k: int) -> bool:
        failures: list[tuple[Path, BaseException, bool, bool]] = []

        for directory in directories:
            try:
                weights_file, meta_file = self._locate_model_files(directory)
                has_weights = weights_file.is_file()
                has_meta = meta_file.is_file()
            except Exception as exc:
                _logger.exception(
                    "Could not inspect model folder '%s': %s", directory, exc
                )
                failures.append((directory, exc, False, False))
                continue
            try:
                predictor = ai.load_model_from_dir(directory, top_k=top_k)
            except Exception as exc:
                failure = exc
                if isinstance(exc, ModelLoadError):
                    _logger.warning(
                        "Could not load model from '%s': %s", directory, exc
                    )
                else:
                    _logger.exception(
                        "Unexpected error while loading model from '%s': %s",
                        directory,
                        exc,
                    )
                failures.append((directory, failure, has_weights, has_meta))
                continue

            # Success: publish the validated predictor and artifact paths.
            with self._lock:
                self.predictor = predictor
                metadata = getattr(predictor, "metadata", None)
                self.metadata = dict(metadata) if isinstance(metadata, Mapping) else {}
                self.weights_path = weights_file
                self.meta_path = meta_file
                try:
                    self._context_length = int(predictor.context_length)
                except Exception:
                    self._context_length = None
                self.error = None

                if failures:
                    preferred_dir = failures[0][0]
                    reason = self._short_reason(failures[0][1], limit=100)
                    self.warning = (
                        f"The preferred model from '{preferred_dir}' could not be loaded "
                        f"({reason}). Using the fallback model from '{directory}' instead."
                    )
                    _logger.warning(self.warning)
                else:
                    self.warning = None

            _logger.info(
                "Loaded next-word model from '%s' (context_length=%s, vocab_size=%s)",
                directory,
                self._context_length,
                getattr(predictor, "vocab_size", "unknown"),
            )
            return True

        # No candidate could be loaded: clear any stale model state.
        self._clear_model_state()
        self.warning = None
        self.error = self._build_load_error(failures)
        _logger.error("Model could not be loaded: %s", self.error)
        return False

    def load(self, top_k: int | None = None) -> bool:
        """Load the highest-priority valid model, never raising.

        Candidates from :meth:`AppPaths.model_candidates` are tried in order
        (user models, then bundled models).  A failure in a higher-priority
        directory is recorded in ``warning`` when a later fallback loads.
        """
        try:
            k = self._safe_top_k(top_k)
            try:
                directories = [Path(item) for item in self.paths.model_candidates()]
            except Exception as exc:
                _logger.exception("Could not determine model candidate folders: %s", exc)
                self._clear_model_state()
                self.warning = None
                self.error = (
                    "The trained model could not be loaded because the model folders "
                    "could not be determined. Try retraining the model."
                )
                return False
            return self._load_from_directories(directories, top_k=k)
        except Exception as exc:  # final safety net for the GUI
            _logger.exception("Unexpected failure while loading the model: %s", exc)
            self._clear_model_state()
            self.warning = None
            self.error = (
                "The trained model could not be loaded because of an unexpected error. "
                "Try retraining the model from the ANN Training panel."
            )
            return False

    def reload(self, top_k: int | None = None) -> bool:
        """Alias for :meth:`load`, re-reading model files from disk."""
        return self.load(top_k=top_k)

    # -------------------------------------------------------------- prediction
    @staticmethod
    def _last_word_token(
        predictor: NextWordPredictor, text: str | Sequence[str] | None
    ) -> str | None:
        """Return the word token currently being typed (last token), if any."""
        try:
            if text is None:
                tokens: list[str] = []
            elif isinstance(text, str):
                tokens = predictor.tokenizer.tokenize(text)
            else:
                tokens = [str(token) for token in text]
        except Exception:  # noqa: BLE001 - never break prediction
            return None
        if not tokens:
            return None
        last = tokens[-1]
        return last if ai.is_word_token(last) else None

    def predict(
        self,
        text: str | Sequence[str] | None,
        top_k: int | None = None,
    ) -> list[Prediction]:
        """Return word-only next-word suggestions, or ``[]`` on any failure.

        The word currently being typed is never suggested back, so typing
        ``huzaifa`` cannot propose ``huzaifa`` as the next word.
        """
        with self._lock:
            predictor = self.predictor
        if predictor is None:
            return []
        k = self._safe_top_k(top_k, default=getattr(predictor, "top_k", None))
        try:
            excluded_word = self._last_word_token(predictor, text)
            # Request one extra candidate so the exclusion still leaves k
            # suggestions whenever the model has enough words.
            request_k = k + 1 if excluded_word is not None else k
            raw_predictions = predictor.predict(text, top_k=request_k)
            suggestions: list[Prediction] = []
            for item in raw_predictions:
                word = getattr(item, "word", None)
                # Defensive filter: suppression of special/punctuation tokens
                # is already guaranteed by the predictor's word-token ranking.
                if not isinstance(word, str) or not ai.is_word_token(word):
                    continue
                if excluded_word is not None and word.casefold() == excluded_word.casefold():
                    continue
                suggestions.append(item)
                if len(suggestions) >= k:
                    break
            return suggestions
        except Exception as exc:
            _logger.exception(
                "Next-word prediction failed; returning no suggestions: %s", exc
            )
            return []

    # ----------------------------------------------------------------- training
    def train(
        self,
        corpus_path: str | Path | None = None,
        *,
        epochs: int | None = None,
        progress_callback: Callable[[dict[str, Any]], None] | None = None,
        should_stop: Callable[[], bool] | None = None,
        models_dir: str | Path | None = None,
        reload_on_finish: bool = True,
    ) -> TrainingResult:
        """Train synchronously and save canonical text weights + JSON metadata.

        Intended for a GUI worker thread.  Any training error is logged with a
        traceback and re-raised so the caller can report failure accurately.
        """
        try:
            config = TrainingConfig.from_mapping(self.settings.model_config)
            if epochs is not None:
                if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 1:
                    raise ValueError(
                        f"epochs must be a positive integer (got {epochs!r})"
                    )
                config = TrainingConfig.from_mapping(
                    {**config.to_dict(), "epochs": int(epochs)}
                )

            corpus = (
                Path(corpus_path)
                if corpus_path is not None
                else self.default_corpus_path()
            )
            target_dir = (
                Path(models_dir) if models_dir is not None else self.paths.user_models_dir
            )
            target_dir.mkdir(parents=True, exist_ok=True)

            trainer = Trainer(config)
            result = trainer.train(
                corpus_path=corpus,
                progress_callback=progress_callback,
                should_stop=should_stop,
                save=True,
                models_dir=target_dir,
            )
        except Exception:
            _logger.exception(
                "ANN training failed (corpus=%r, models_dir=%r, epochs=%r)",
                corpus_path,
                models_dir,
                epochs,
            )
            raise

        if not reload_on_finish:
            return result

        # Reload the freshly saved model so predictions immediately use it.
        reload_ok = self.load(top_k=self.settings.top_k)
        try:
            candidate_dirs = {Path(item).resolve() for item in self.paths.model_candidates()}
            target_resolved = target_dir.resolve()
        except Exception:
            candidate_dirs = set()
            target_resolved = target_dir
        if target_resolved not in candidate_dirs:
            # An explicit models_dir outside the normal search path was used;
            # load that directory directly so the new model is the active one.
            reload_ok = self._load_from_directories(
                [target_dir], self._safe_top_k(self.settings.top_k)
            )
        if reload_ok:
            self.error = None
        else:
            _logger.warning(
                "Training finished but the new model could not be reloaded: %s",
                self.error,
            )
        return result

    def default_corpus_path(self) -> Path:
        """Return an existing default corpus when possible."""
        primary = self.paths.bundled_data_dir / "corpus.txt"
        candidates: list[Path] = [primary, self.paths.user_corpus_file]
        try:
            candidates.append(Path(ai.default_corpus_path()))
        except Exception:
            pass

        seen: set[str] = set()
        for candidate in candidates:
            try:
                key = str(candidate.resolve())
            except OSError:
                key = str(candidate)
            if key in seen:
                continue
            seen.add(key)
            try:
                if candidate.is_file():
                    return candidate
            except OSError:
                continue
        return primary

    # ------------------------------------------------------------- corpus import
    @staticmethod
    def _sanitize_corpus_filename(name: str) -> str:
        """Return a safe basename suitable for any destination directory."""
        # Use both separators explicitly so Windows-style names are made safe
        # even when this code runs on another platform.
        raw = str(name).replace("\\", "/").split("/")[-1]
        raw = unicodedata.normalize("NFKC", raw).strip()
        cleaned = _SAFE_FILENAME_CHARS_RE.sub("_", raw)
        cleaned = _UNDERSCORE_RUN_RE.sub("_", cleaned)
        cleaned = cleaned.strip("._-")
        if not cleaned:
            return "corpus.txt"

        if "." in cleaned:
            stem, suffix = cleaned.rsplit(".", 1)
            stem = stem.rstrip("._-") or "corpus"
            suffix = suffix.lstrip("._-") or "txt"
            cleaned = f"{stem}.{suffix}"
        stem = Path(cleaned).stem or "corpus"
        if stem.upper() in _WINDOWS_RESERVED_NAMES:
            cleaned = f"_{cleaned}"

        if len(cleaned) > _MAX_FILENAME_LENGTH:
            path = Path(cleaned)
            suffix = path.suffix if len(path.suffix) <= 16 else ""
            stem_budget = max(1, _MAX_FILENAME_LENGTH - len(suffix))
            cleaned = (path.stem[:stem_budget] or "corpus") + suffix
        return cleaned

    def import_corpus(self, source_path: str | Path) -> Path:
        """Validate and copy a user corpus into the writable user directory.

        Raises ``FileNotFoundError`` when the source does not exist and
        ``ValueError`` when it is not a UTF-8 text file with usable content.
        """
        if source_path is None:
            raise ValueError("A corpus file path is required.")
        try:
            source = Path(source_path)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid corpus file path: {source_path!r}") from exc

        if not source.exists():
            raise FileNotFoundError(f"Corpus file not found: {source}")
        if not source.is_file():
            raise ValueError(f"Corpus path is not a file: {source}")

        try:
            raw = source.read_bytes()
        except FileNotFoundError:
            raise
        except OSError as exc:
            raise ValueError(f"Could not read corpus file '{source}': {exc}") from exc

        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(
                f"Corpus file '{source.name}' is not valid UTF-8 text: {exc}"
            ) from exc

        # Ignore a leading UTF-8 BOM if the file has one.
        if text.startswith("\ufeff"):
            text = text[1:]
        stored_bytes = text.encode("utf-8")

        try:
            sentences = ai.tokenize_sentences(text)
        except Exception as exc:
            raise ValueError(f"Corpus file '{source.name}' could not be tokenized: {exc}") from exc
        has_word = any(
            ai.is_word_token(token) for sentence in sentences for token in sentence
        )
        if not sentences or not has_word:
            raise ValueError(
                f"Corpus file '{source.name}' contains no usable non-comment text. "
                "Add at least one sentence containing words (lines starting with # are comments)."
            )

        destination_dir = self.paths.user_corpus_dir
        destination_dir.mkdir(parents=True, exist_ok=True)
        filename = self._sanitize_corpus_filename(source.name)
        base = Path(filename)
        stem = base.stem or "corpus"
        suffix = base.suffix
        destination = destination_dir / filename

        counter = 1
        while True:
            try:
                with destination.open("xb") as handle:
                    handle.write(stored_bytes)
                return destination
            except FileExistsError:
                destination = destination_dir / f"{stem}_{counter}{suffix}"
                counter += 1
                if counter > 10_000:  # pragma: no cover - defensive guard
                    raise ValueError(
                        "Could not find an available filename for the imported corpus."
                    )

    # -------------------------------------------------------- runtime learning
    def start_fresh_personal_model(self) -> NextWordPredictor:
        """Replace the active model with an empty one that learns from typing.

        The vocabulary starts with only the reserved special tokens.  Every
        word typed afterwards is added by :meth:`online_train_on_tokens`, so
        the network gradually adapts to one individual's vocabulary and typing
        patterns.  The fresh artifacts are saved to the user models directory.
        """
        config = TrainingConfig.from_mapping(self.settings.model_config)
        vocabulary = Vocabulary([])
        model = NeuralLanguageModel(
            vocab_size=len(vocabulary),
            context_length=config.context_length,
            embedding_dim=config.embedding_dim,
            hidden_dim=config.hidden_dim,
            seed=config.seed,
        )
        metadata: dict[str, Any] = {
            "architecture": ARCHITECTURE,
            "context_length": config.context_length,
            "embedding_dim": config.embedding_dim,
            "hidden_dim": config.hidden_dim,
            "vocab_size": len(vocabulary),
            "parameter_count": model.parameter_count,
            "weights_format": "text",
            "config": config.to_dict(),
            "metrics": {},
            "history": {},
            "fresh_personal_model": True,
        }
        with self._lock:
            self.predictor = NextWordPredictor(
                model,
                vocabulary,
                top_k=self._configured_top_k(),
                metadata=metadata,
            )
            self.metadata = dict(metadata)
            self._context_length = config.context_length
            self._online_updates = 0
            self.error = None
            self.warning = None
        self.save_active_weights(include_bundled_models=False)
        _logger.info(
            "Started a fresh personal model with an empty vocabulary "
            "(context_length=%d).",
            config.context_length,
        )
        return self.predictor

    def _ensure_online_token(self, predictor: NextWordPredictor, token: str) -> int:
        """Return ``token``'s id, growing the vocabulary/model when it is new.

        Online learning must be able to learn words the trained model has never
        seen.  Previously unknown words were skipped, so typing them produced
        no gradient update at all.  Growing keeps every parameter shape valid:
        a zero embedding row is appended to ``E`` and a zero column/entry to
        ``W2``/``b2``; the next gradient step fills them in.
        """
        vocabulary = predictor.vocabulary
        token_id = vocabulary.stoi.get(token)
        if token_id is not None:
            return token_id

        model = predictor.model
        new_id = len(vocabulary.itos)
        vocabulary.itos.append(token)
        vocabulary.stoi[token] = new_id
        vocabulary.counts.setdefault(token, 1)

        embedding = model.params["E"]
        model.params["E"] = np.vstack(
            [embedding, np.zeros((1, embedding.shape[1]), dtype=embedding.dtype)]
        )
        weights = model.params["W2"]
        model.params["W2"] = np.hstack(
            [weights, np.zeros((weights.shape[0], 1), dtype=weights.dtype)]
        )
        bias = model.params["b2"]
        model.params["b2"] = np.concatenate(
            [bias, np.zeros(1, dtype=bias.dtype)]
        )
        model.vocab_size = new_id + 1
        # The predictor caches word ids for suggestion filtering.
        predictor._word_ids = tuple(vocabulary.word_ids)
        _logger.info("Extended online vocabulary with new word %r (id=%d)", token, new_id)
        return new_id

    def online_train_on_tokens(
        self,
        tokens: Sequence[str],
        *,
        start_index: int = 0,
        learning_rate: float | None = None,
    ) -> int:
        """Apply single-step SGD updates for newly completed word tokens.

        Words outside the current vocabulary are added to it (and to the
        model's embedding/output layers) before their update, so typing new
        words really does change the weights.  Returns the number of gradient
        updates applied.  Never raises into GUI handlers; invalid or
        non-finite steps are skipped and logged.
        """
        with self._lock:
            predictor = self.predictor
            if predictor is None or not tokens:
                return 0

            model = predictor.model
            vocab = predictor.vocabulary
            if learning_rate is None:
                raw_lr = self.settings.model_config.get("learning_rate", 0.05)
                try:
                    lr = float(raw_lr)
                except (TypeError, ValueError):
                    lr = 0.02
                lr = max(0.001, min(lr, 0.05))
            else:
                lr = max(1e-5, min(float(learning_rate), 0.2))

            steps = 0
            start = max(0, int(start_index))
            ctx_len = model.context_length
            for idx in range(start, len(tokens)):
                token = tokens[idx]
                if not isinstance(token, str) or not ai.is_word_token(token):
                    continue
                try:
                    target_id = self._ensure_online_token(predictor, token)
                    ctx_tokens = tokens[max(0, idx - ctx_len) : idx]
                    ctx_ids = predictor._context_window(ctx_tokens)
                    x = np.asarray([ctx_ids], dtype=np.int64)
                    y = np.asarray([target_id], dtype=np.int64)
                    _loss, grads = model.loss_and_gradients(x, y)
                    for name, array in model.params.items():
                        grad = np.clip(grads[name], -5.0, 5.0)
                        updated = array - lr * grad
                        if not np.all(np.isfinite(updated)):
                            raise FloatingPointError(f"non-finite update for {name!r}")
                        model.params[name] = updated
                    steps += 1
                    self._online_updates += 1
                except Exception as exc:  # noqa: BLE001
                    _logger.warning("Skipped online training step for token %r: %s", token, exc)
            return steps

    def save_active_weights(self, *, include_bundled_models: bool = True) -> list[Path]:
        """Export and store the currently loaded model weights as ``model_weights.txt``.

        Always writes to ``paths.user_models_dir``. When running from source
        (not frozen) and ``include_bundled_models`` is True, also updates
        ``paths.bundled_models_dir`` (``models/model_weights.txt``).
        """
        with self._lock:
            predictor = self.predictor
            if predictor is None:
                raise FileNotFoundError(
                    "No loaded model is available to save. Train or load a model first."
                )

            target_dirs: list[Path] = [self.paths.user_models_dir]
            if include_bundled_models and not getattr(sys, "frozen", False):
                try:
                    user_resolved = self.paths.user_models_dir.resolve()
                    bundled_resolved = self.paths.bundled_models_dir.resolve()
                    if bundled_resolved != user_resolved:
                        target_dirs.append(self.paths.bundled_models_dir)
                except OSError:
                    target_dirs.append(self.paths.bundled_models_dir)

            config = self.metadata.get("config")
            if not isinstance(config, Mapping):
                config = self.settings.model_config
            metrics = dict(self.metadata.get("metrics") or {})
            history = self.metadata.get("history")
            if not isinstance(history, Mapping):
                history = {}

            saved_weights: list[Path] = []
            for directory in target_dirs:
                directory.mkdir(parents=True, exist_ok=True)
                w_path = directory / MODEL_WEIGHTS_NAME
                m_path = directory / MODEL_META_NAME
                ai.save_model(
                    predictor.model,
                    predictor.vocabulary,
                    weights_path=w_path,
                    meta_path=m_path,
                    config=config,
                    metrics=metrics,
                    history=history,
                    tokenizer=predictor.tokenizer,
                    extra_metadata={"online_updates": self._online_updates},
                )
                saved_weights.append(w_path)

            if saved_weights:
                self.weights_path = saved_weights[0]
                self.meta_path = saved_weights[0].with_name(MODEL_META_NAME)
                self.metadata["online_updates"] = self._online_updates
            _logger.info(
                "Saved active model weights (%d online updates) to %s",
                self._online_updates,
                ", ".join(str(p) for p in saved_weights),
            )
            return saved_weights

    def save_weights_to_user_dir(self) -> list[Path]:
        """Convenience: save the active model weights to the user's models directory.

        This is the file that the portable .txt weights UI deals with:
        ``%LOCALAPPDATA%\TypeBoard\models\weights.txt`` (along with its
        companion ``model_meta.json``).
        """
        return self.save_active_weights(include_bundled_models=False)

    def export_weights_to_path(self, destination: str | Path) -> Path:
        """Copy the active model weights file to ``destination`` (e.g. a .txt file
        the user chooses via file dialog).  Returns the destination path on success."""
        with self._lock:
            source = self.weights_path
        if source is None or not Path(source).is_file():
            raise FileNotFoundError(
                "No loaded model weights file is available to export. Train or load a model first."
            )
        dest = Path(destination)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, dest)
        _logger.info("Exported model weights from '%s' to '%s'", source, dest)
        return dest

    def import_weights_from_path(
        self, weights_path: str | Path, meta_path: str | Path | None = None
    ) -> tuple[bool, str]:
        """Validate and import a plain-text weights file (plus metadata) from a user-chosen path.

        Performs full shape/value validation and returns friendly error messages
        instead of crashing.  On success the weights+metadata are placed in the
        user's models directory and the predictor is re‑loaded.
        """
        try:
            weights_src = Path(weights_path)
            if not weights_src.is_file():
                return False, f"Weights file not found: {weights_src}"

            meta_src = (
                Path(meta_path)
                if meta_path is not None
                else weights_src.with_name(MODEL_META_NAME)
            )
            if not meta_src.is_file():
                return (
                    False,
                    f"Companion metadata file '{meta_src.name}' was not found next to '{weights_src.name}'. "
                    "Select the matching model_meta.json file as well.",
                )

            # Validate by loading into a temporary predictor before touching user_models_dir.
            ai.load_model(weights_src, meta_src, top_k=self._safe_top_k(self.settings.top_k))

            dest_dir = self.paths.user_models_dir
            dest_dir.mkdir(parents=True, exist_ok=True)
            dest_weights = dest_dir / MODEL_WEIGHTS_NAME
            dest_meta = dest_dir / MODEL_META_NAME

            # Atomic replace so a partial write never leaves stale files.
            tmp_weights = dest_weights.with_suffix(dest_weights.suffix + ".tmp")
            tmp_meta = dest_meta.with_suffix(dest_meta.suffix + ".tmp")
            shutil.copy2(weights_src, tmp_weights)
            shutil.copy2(meta_src, tmp_meta)
            tmp_weights.replace(dest_weights)
            tmp_meta.replace(dest_meta)

            ok = self.load(top_k=self.settings.top_k)
            if not ok:
                return False, self.error or "Imported model could not be loaded."
            _logger.info("Imported model weights from '%s' into '%s'", weights_src, dest_dir)
            return True, f"Imported model weights from '{weights_src.name}'."
        except ModelLoadError as exc:
            return False, str(exc)
        except Exception as exc:
            _logger.exception("Failed to import model weights: %s", exc)
            return False, f"Could not import weights: {type(exc).__name__}: {exc}"

    # ------------------------------------------------------- weights export/import
    def export_weights(self, destination: str | Path) -> Path:
        """Copy the active model weights file to ``destination``."""
        with self._lock:
            source = self.weights_path
        if source is None or not Path(source).is_file():
            raise FileNotFoundError(
                "No loaded model weights file is available to export. Train or load a model first."
            )
        dest = Path(destination)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, dest)
        _logger.info("Exported model weights from '%s' to '%s'", source, dest)
        return dest

    def import_weights(
        self,
        weights_path: str | Path,
        meta_path: str | Path | None = None,
    ) -> tuple[bool, str]:
        """Validate and import a plain-text weights file (plus metadata) into user models."""
        try:
            weights_src = Path(weights_path)
            if not weights_src.is_file():
                return False, f"Weights file not found: {weights_src}"

            meta_src = (
                Path(meta_path)
                if meta_path is not None
                else weights_src.with_name(MODEL_META_NAME)
            )
            if not meta_src.is_file():
                return (
                    False,
                    f"Companion metadata file '{meta_src.name}' was not found next to '{weights_src.name}'. "
                    "Select the matching model_meta.json file as well.",
                )

            # Validate by loading into a temporary predictor before touching user_models_dir.
            ai.load_model(weights_src, meta_src, top_k=self._safe_top_k(self.settings.top_k))

            dest_dir = self.paths.user_models_dir
            dest_dir.mkdir(parents=True, exist_ok=True)
            dest_weights = (
                dest_dir / MODEL_LEGACY_NPZ_NAME
                if weights_src.suffix.lower() == ".npz"
                else dest_dir / MODEL_WEIGHTS_NAME
            )
            dest_meta = dest_dir / MODEL_META_NAME

            tmp_weights = dest_weights.with_suffix(dest_weights.suffix + ".tmp")
            tmp_meta = dest_meta.with_suffix(dest_meta.suffix + ".tmp")
            shutil.copy2(weights_src, tmp_weights)
            shutil.copy2(meta_src, tmp_meta)
            tmp_weights.replace(dest_weights)
            tmp_meta.replace(dest_meta)

            ok = self.load(top_k=self.settings.top_k)
            if not ok:
                return False, self.error or "Imported model could not be loaded."
            _logger.info("Imported model weights from '%s' into '%s'", weights_src, dest_dir)
            return True, f"Imported model weights from '{weights_src.name}'."
        except ModelLoadError as exc:
            return False, str(exc)
        except Exception as exc:
            _logger.exception("Failed to import model weights: %s", exc)
            return False, f"Could not import weights: {type(exc).__name__}: {exc}"
