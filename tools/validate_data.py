#!/usr/bin/env python3
"""Validate bundled TypeBoard configuration, data, knowledge base, and model.

This command is offline and read-only.  It checks that:

* ``config.json`` is valid JSON with the required sections, sane ranges, and
  configured bundled file paths that exist.
* ``data/corpus.txt`` is valid UTF-8, tokenizes into sentences, and contains
  the documented practice sentence.
* ``data/dictionary.txt`` is non-empty, made of single words, and has no
  duplicate entries after case-folding.
* ``data/knowledge_base.json`` loads through
  :class:`expert_system.KnowledgeBase`, has categories and rules, builds a
  valid knowledge graph, and the inference engine can analyze a sample message.
* ``models/model_meta.json`` + ``models/model_weights.txt`` load through
  :func:`ai.load_model_from_dir`, match the metadata dimensions, vocabulary,
  parameter count, and have finite, plausible evaluation metrics.

Usage (from the project root)::

    python tools/validate_data.py
    python tools/validate_data.py --root path/to/TypeBoard

Exit status is ``0`` when every check passes and ``1`` when any check fails.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PRACTICE_SENTENCE = (
    "Sir rasool baksh viva la raha han maghanim gr sa contact kr ka repor "
    "submit krwa dan allahafiz."
)

REQUIRED_CONFIG_SECTIONS = ("app_name", "version", "model", "prediction", "moderation", "paths")
REQUIRED_MODEL_KEYS = (
    "context_length",
    "embedding_dim",
    "hidden_dim",
    "batch_size",
    "learning_rate",
    "epochs",
    "min_frequency",
    "validation_fraction",
    "seed",
)
REQUIRED_PREDICTION_KEYS = (
    "top_k",
    "context_length_min",
    "context_length_max",
    "top_k_min",
    "top_k_max",
)
REQUIRED_MODERATION_KEYS = ("warn_min_severity", "block_min_severity")
REQUIRED_PATH_KEYS = (
    "bundled_corpus",
    "bundled_dictionary",
    "bundled_knowledge_base",
    "model_weights",
    "model_meta",
)
REQUIRED_METRIC_KEYS = (
    "final_train_loss",
    "final_validation_loss",
    "top1_accuracy",
    "top3_accuracy",
    "perplexity",
    "best_validation_loss",
    "best_epoch",
    "epochs_completed",
    "configured_epochs",
    "vocab_size",
    "num_train_examples",
    "num_validation_examples",
)
REQUIRED_CATEGORIES = ("profanity", "insult", "harassment", "threat", "unsafe_phrase")

_WORD_RE = re.compile(r"^[a-z]+(?:'[a-z]+)*$")


def is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def is_finite_number(value: Any) -> bool:
    return is_number(value) and math.isfinite(float(value))


class CheckList:
    """Collects pass/fail checks and prints each one as it is recorded."""

    def __init__(self) -> None:
        self.passed = 0
        self.failed = 0
        self._section_started = False

    def section(self, title: str) -> None:
        if self._section_started:
            print()
        self._section_started = True
        print(f"== {title} ==")

    def ok(self, message: str, detail: str = "") -> bool:
        self.passed += 1
        suffix = f"  [{detail}]" if detail else ""
        print(f"  [OK]   {message}{suffix}")
        return True

    def fail(self, message: str, detail: str = "") -> bool:
        self.failed += 1
        suffix = f"  [{detail}]" if detail else ""
        print(f"  [FAIL] {message}{suffix}")
        return False

    def check(self, condition: Any, message: str, detail: str = "") -> bool:
        if condition:
            return self.ok(message, detail)
        return self.fail(message, detail)


# ---------------------------------------------------------------------------
# Section validators
# ---------------------------------------------------------------------------
def validate_config(root: Path, checks: CheckList) -> dict[str, Any] | None:
    checks.section("Configuration (config.json)")
    config_path = root / "config.json"
    if not checks.check(config_path.is_file(), "config.json exists", str(config_path)):
        return None
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        checks.fail("config.json is valid UTF-8 JSON", str(exc))
        return None
    if not checks.check(isinstance(config, dict), "config.json root is a JSON object"):
        return None
    checks.ok("config.json is valid UTF-8 JSON")

    missing = [key for key in REQUIRED_CONFIG_SECTIONS if key not in config]
    checks.check(not missing, "required top-level sections present", ", ".join(REQUIRED_CONFIG_SECTIONS) if not missing else "missing: " + ", ".join(missing))
    if missing:
        return config

    checks.check(
        isinstance(config["app_name"], str) and bool(config["app_name"].strip()),
        "app_name is a non-empty string",
        str(config.get("app_name")),
    )
    checks.check(
        isinstance(config["version"], str) and bool(config["version"].strip()),
        "version is a non-empty string",
        str(config.get("version")),
    )

    model = config["model"] if isinstance(config["model"], dict) else {}
    missing_model = [key for key in REQUIRED_MODEL_KEYS if key not in model]
    if checks.check(
        isinstance(config["model"], dict) and not missing_model,
        "model section has all required keys",
        "missing: " + ", ".join(missing_model) if missing_model else "",
    ):
        problems: list[str] = []
        if not (is_int(model["context_length"]) and 1 <= model["context_length"] <= 8):
            problems.append("context_length must be an integer in 1..8")
        for key in ("embedding_dim", "hidden_dim", "batch_size", "epochs", "min_frequency"):
            if not (is_int(model[key]) and model[key] >= 1):
                problems.append(f"{key} must be a positive integer")
        if not (is_number(model["learning_rate"]) and 0 < float(model["learning_rate"]) <= 1):
            problems.append("learning_rate must be a number in (0, 1]")
        if not (is_number(model["validation_fraction"]) and 0 <= float(model["validation_fraction"]) < 1):
            problems.append("validation_fraction must be a number in [0, 1)")
        if not is_int(model["seed"]):
            problems.append("seed must be an integer")
        checks.check(
            not problems,
            "model hyperparameters are within safe ranges",
            "; ".join(problems) if problems else
            f"context={model['context_length']} emb={model['embedding_dim']} hidden={model['hidden_dim']} "
            f"batch={model['batch_size']} lr={model['learning_rate']} epochs={model['epochs']}",
        )

    prediction = config["prediction"] if isinstance(config["prediction"], dict) else {}
    missing_pred = [key for key in REQUIRED_PREDICTION_KEYS if key not in prediction]
    if checks.check(
        isinstance(config["prediction"], dict) and not missing_pred,
        "prediction section has all required keys",
        "missing: " + ", ".join(missing_pred) if missing_pred else "",
    ):
        pred_problems: list[str] = []
        for key in REQUIRED_PREDICTION_KEYS:
            if not is_int(prediction[key]):
                pred_problems.append(f"{key} must be an integer")
        if not pred_problems:
            if not (1 <= prediction["top_k_min"] <= prediction["top_k"] <= prediction["top_k_max"] <= 10):
                pred_problems.append("top_k must satisfy 1 <= top_k_min <= top_k <= top_k_max <= 10")
            if not (1 <= prediction["context_length_min"] <= prediction["context_length_max"] <= 8):
                pred_problems.append("context length bounds must satisfy 1 <= min <= max <= 8")
            if isinstance(config["model"], dict) and is_int(model.get("context_length")):
                if not (prediction["context_length_min"] <= model["context_length"] <= prediction["context_length_max"]):
                    pred_problems.append("model.context_length must be inside prediction context bounds")
        checks.check(
            not pred_problems,
            "prediction settings are valid",
            "; ".join(pred_problems) if pred_problems else
            f"top_k={prediction['top_k']} context range={prediction['context_length_min']}..{prediction['context_length_max']}",
        )

    moderation = config["moderation"] if isinstance(config["moderation"], dict) else {}
    missing_mod = [key for key in REQUIRED_MODERATION_KEYS if key not in moderation]
    if checks.check(
        isinstance(config["moderation"], dict) and not missing_mod,
        "moderation section has all required keys",
        "missing: " + ", ".join(missing_mod) if missing_mod else "",
    ):
        mod_problems: list[str] = []
        for key in REQUIRED_MODERATION_KEYS:
            if not (is_int(moderation[key]) and 1 <= moderation[key] <= 5):
                mod_problems.append(f"{key} must be an integer in 1..5")
        if not mod_problems and moderation["warn_min_severity"] > moderation["block_min_severity"]:
            mod_problems.append("warn_min_severity cannot exceed block_min_severity")
        checks.check(
            not mod_problems,
            "moderation thresholds are valid",
            "; ".join(mod_problems) if mod_problems else
            f"warn>={moderation['warn_min_severity']} block>={moderation['block_min_severity']}",
        )

    configured_paths = config["paths"] if isinstance(config["paths"], dict) else {}
    missing_paths = [key for key in REQUIRED_PATH_KEYS if key not in configured_paths]
    if checks.check(
        isinstance(config["paths"], dict) and not missing_paths,
        "paths section has all required keys",
        "missing: " + ", ".join(missing_paths) if missing_paths else "",
    ):
        for key in REQUIRED_PATH_KEYS:
            value = configured_paths.get(key)
            if not isinstance(value, str) or not value.strip():
                checks.fail(f"paths.{key} is a non-empty string")
                continue
            base = root / ("models" if key.startswith("model_") else "data")
            target = base / value
            checks.check(target.is_file(), f"paths.{key} resolves to an existing file", f"{key}={value}")

    return config


def validate_corpus(root: Path, config: dict[str, Any] | None, checks: CheckList) -> None:
    checks.section("Corpus (data/corpus.txt)")
    try:
        from ai import tokenize, tokenize_sentences
    except Exception as exc:  # pragma: no cover - import failure path
        checks.fail("import ai tokenizer", f"{type(exc).__name__}: {exc}")
        return

    configured = ((config or {}).get("paths") or {}).get("bundled_corpus") or "corpus.txt"
    corpus_path = root / "data" / str(configured)
    if not checks.check(corpus_path.is_file(), "corpus file exists", str(corpus_path)):
        return
    try:
        text = corpus_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        checks.fail("corpus is valid UTF-8", str(exc))
        return
    checks.ok("corpus is valid UTF-8", f"{len(text)} characters")

    sentences = tokenize_sentences(text)
    checks.check(len(sentences) > 0, "corpus tokenizes into sentences", f"{len(sentences)} sentences")
    total_tokens = sum(len(sentence) for sentence in sentences)
    checks.check(total_tokens > 0, "corpus contains tokens", f"{total_tokens} tokens")

    practice_tokens = tuple(tokenize(PRACTICE_SENTENCE))
    raw_lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    practice_count = sum(1 for line in raw_lines if tuple(tokenize(line)) == practice_tokens)
    checks.check(
        practice_count >= 1,
        "corpus contains the documented practice sentence",
        f"{practice_count} occurrence(s)",
    )


def validate_dictionary(root: Path, config: dict[str, Any] | None, checks: CheckList) -> None:
    checks.section("Dictionary (data/dictionary.txt)")
    configured = ((config or {}).get("paths") or {}).get("bundled_dictionary") or "dictionary.txt"
    dictionary_path = root / "data" / str(configured)
    if not checks.check(dictionary_path.is_file(), "dictionary file exists", str(dictionary_path)):
        return
    try:
        raw_lines = dictionary_path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as exc:
        checks.fail("dictionary is valid UTF-8", str(exc))
        return
    checks.ok("dictionary is valid UTF-8")
    words = [
        line.strip()
        for line in raw_lines
        if line.strip() and not line.lstrip().startswith("#")
    ]
    checks.check(len(words) > 0, "dictionary is non-empty", f"{len(words)} entries")

    normalized = [word.casefold() for word in words]
    duplicates = sorted({word for word in normalized if normalized.count(word) > 1})
    checks.check(not duplicates, "dictionary has no duplicate entries after normalization", ", ".join(duplicates[:10]))
    invalid = [
        word for word in words
        if any(ch.isspace() for ch in word) or not _WORD_RE.match(word.casefold())
    ]
    checks.check(
        not invalid,
        "dictionary entries are single normalized words",
        "invalid: " + ", ".join(repr(word) for word in invalid[:10]) if invalid else f"{len(words)} unique words",
    )


def validate_knowledge_base(root: Path, config: dict[str, Any] | None, checks: CheckList) -> None:
    checks.section("Knowledge base (data/knowledge_base.json)")
    try:
        from expert_system import (
            ACTIONS,
            InferenceEngine,
            KnowledgeBase,
            build_knowledge_graph,
        )
    except Exception as exc:  # pragma: no cover - import failure path
        checks.fail("import expert_system", f"{type(exc).__name__}: {exc}")
        return

    configured = ((config or {}).get("paths") or {}).get("bundled_knowledge_base") or "knowledge_base.json"
    kb_path = root / "data" / str(configured)
    if not checks.check(kb_path.is_file(), "knowledge base file exists", str(kb_path)):
        return
    try:
        kb = KnowledgeBase.load(kb_path)
    except Exception as exc:
        checks.fail("knowledge base loads and validates", f"{type(exc).__name__}: {exc}")
        return
    checks.ok("knowledge base loads and validates", repr(kb))

    checks.check(kb.schema_version == 1, "schema_version is 1", str(kb.schema_version))
    checks.check(len(kb.categories) > 0, "knowledge base defines categories", f"{len(kb.categories)} categories")
    checks.check(len(kb.rules) > 0, "knowledge base defines rules", f"{len(kb.rules)} rules")
    checks.check(kb.term_count > 0, "knowledge base defines lexicon terms", f"{kb.term_count} terms")

    category_ids = [category.id for category in kb.categories]
    missing_categories = [cid for cid in REQUIRED_CATEGORIES if cid not in category_ids]
    checks.check(
        not missing_categories,
        "seed categories are present",
        "missing: " + ", ".join(missing_categories) if missing_categories else ", ".join(category_ids),
    )
    checks.check(len(category_ids) == len(set(category_ids)), "category IDs are unique")
    rule_ids = [rule.id for rule in kb.rules]
    checks.check(len(rule_ids) == len(set(rule_ids)), "rule IDs are unique", f"{len(rule_ids)} rules")
    actions = {rule.action for rule in kb.rules}
    missing_actions = [action for action in ACTIONS if action not in actions]
    checks.check(
        not missing_actions,
        "rules cover ALLOW, WARN, and BLOCK actions",
        "missing actions: " + ", ".join(missing_actions) if missing_actions else ", ".join(sorted(actions)),
    )

    try:
        graph = build_knowledge_graph(kb)
    except Exception as exc:
        checks.fail("knowledge graph builds from JSON", f"{type(exc).__name__}: {exc}")
    else:
        stats = graph.stats()
        checks.check(
            graph.is_valid and not graph.validate(),
            "knowledge graph is structurally valid",
            f"{stats['node_count']} nodes, {stats['edge_count']} edges, types={stats['node_types']}",
        )

    try:
        mod = config.get("moderation", {}) if isinstance(config, dict) else {}
        warn_sev = int(mod.get("warn_min_severity", 1))
        block_sev = int(mod.get("block_min_severity", 4))
        engine = InferenceEngine(kb, warn_min_severity=warn_sev, block_min_severity=block_sev)
        result = engine.analyze_message("Hello, how are you today?")
    except Exception as exc:
        checks.fail("inference engine analyzes a sample message", f"{type(exc).__name__}: {exc}")
    else:
        checks.check(
            result.decision in ACTIONS and isinstance(result.reasoning_path, list) and bool(result.reasoning_path),
            "inference engine analyzes a sample message",
            f"sample='Hello, how are you today?' -> {result.decision} (rule {result.rule_id or 'none'})",
        )


def validate_model(root: Path, config: dict[str, Any] | None, checks: CheckList) -> None:
    checks.section("Model (models/model_meta.json + models/model_weights.txt)")
    try:
        from ai import (
            ARCHITECTURE,
            MODEL_META_NAME,
            MODEL_SCHEMA_VERSION,
            MODEL_WEIGHTS_NAME,
            SPECIAL_TOKENS,
            is_word_token,
            load_model_from_dir,
        )
    except Exception as exc:  # pragma: no cover - import failure path
        checks.fail("import ai", f"{type(exc).__name__}: {exc}")
        return

    models_dir = root / "models"
    meta_path = models_dir / MODEL_META_NAME
    weights_path = models_dir / MODEL_WEIGHTS_NAME

    meta_exists = checks.check(meta_path.is_file(), "model metadata exists", str(meta_path))
    weights_exist = checks.check(weights_path.is_file(), "plain-text weights file exists", str(weights_path))
    if not (meta_exists and weights_exist):
        return

    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        checks.fail("model metadata is valid UTF-8 JSON", str(exc))
        return
    if not checks.check(isinstance(meta, dict), "model metadata root is a JSON object"):
        return
    checks.ok("model metadata is valid UTF-8 JSON")

    checks.check(meta.get("schema_version") == MODEL_SCHEMA_VERSION, "schema_version matches loader", repr(meta.get("schema_version")))
    checks.check(meta.get("architecture") == ARCHITECTURE, "architecture matches loader", str(meta.get("architecture")))
    checks.check(isinstance(meta.get("model_version"), str) and bool(meta.get("model_version")), "model_version is set", str(meta.get("model_version")))

    dims_ok = True
    for field in ("context_length", "embedding_dim", "hidden_dim", "vocab_size", "parameter_count"):
        value = meta.get(field)
        if not (is_int(value) and value > 0):
            checks.fail(f"metadata {field} is a positive integer", repr(value))
            dims_ok = False
    checks.check(
        dims_ok,
        "metadata dimensions are positive integers",
        f"context={meta.get('context_length')} embedding={meta.get('embedding_dim')} "
        f"hidden={meta.get('hidden_dim')} vocab={meta.get('vocab_size')} params={meta.get('parameter_count')}"
        if dims_ok else "",
    )
    if not dims_ok:
        return

    model_cfg = (config or {}).get("model") if isinstance((config or {}).get("model"), dict) else None
    if model_cfg:
        checks.check(
            meta["context_length"] == model_cfg.get("context_length")
            and meta["embedding_dim"] == model_cfg.get("embedding_dim")
            and meta["hidden_dim"] == model_cfg.get("hidden_dim"),
            "model dimensions match config.json",
            f"meta: context={meta['context_length']} embedding={meta['embedding_dim']} hidden={meta['hidden_dim']}",
        )

    checks.check(meta.get("weights_file") == MODEL_WEIGHTS_NAME, "metadata weights_file points at model_weights.txt", str(meta.get("weights_file")))
    checks.check(meta.get("weights_format") == "text", "weights_format is 'text'", str(meta.get("weights_format")))
    checks.check(
        meta.get("special_tokens") == list(SPECIAL_TOKENS),
        "special_tokens order matches tokenizer",
        str(meta.get("special_tokens")),
    )

    try:
        predictor = load_model_from_dir(str(models_dir))
    except Exception as exc:
        checks.fail("model loads via ai.load_model_from_dir", f"{type(exc).__name__}: {exc}")
        return
    checks.ok("model loads via ai.load_model_from_dir")

    model = predictor.model
    dims_match = (
        model.context_length == meta["context_length"]
        and model.embedding_dim == meta["embedding_dim"]
        and model.hidden_dim == meta["hidden_dim"]
        and model.vocab_size == meta["vocab_size"]
    )
    checks.check(dims_match, "loaded model dimensions match metadata")

    expected_params = (
        meta["vocab_size"] * meta["embedding_dim"]
        + (meta["context_length"] * meta["embedding_dim"]) * meta["hidden_dim"]
        + meta["hidden_dim"]
        + meta["hidden_dim"] * meta["vocab_size"]
        + meta["vocab_size"]
    )
    actual_params = model.parameter_count
    checks.check(
        meta["parameter_count"] == expected_params == actual_params,
        "parameter_count matches actual parameters",
        f"metadata={meta['parameter_count']} expected={expected_params} actual={actual_params}",
    )

    raw_vocab = meta.get("vocabulary")
    vocab_ok = (
        isinstance(raw_vocab, list)
        and all(isinstance(token, str) and token for token in raw_vocab)
        and len(raw_vocab) == meta["vocab_size"]
        and len(set(raw_vocab)) == len(raw_vocab)
        and raw_vocab[: len(SPECIAL_TOKENS)] == list(SPECIAL_TOKENS)
    )
    checks.check(vocab_ok, "metadata vocabulary is unique and matches vocab_size", f"{len(raw_vocab) if isinstance(raw_vocab, list) else '?'} tokens")
    if vocab_ok:
        checks.check(
            len(predictor.vocabulary) == meta["vocab_size"] and predictor.vocabulary.to_list() == raw_vocab,
            "loaded vocabulary matches metadata vocabulary",
        )

    metrics = meta.get("metrics") if isinstance(meta.get("metrics"), dict) else {}
    missing_metrics = [key for key in REQUIRED_METRIC_KEYS if key not in metrics]
    if checks.check(not missing_metrics, "evaluation metrics are present", "missing: " + ", ".join(missing_metrics) if missing_metrics else f"{len(metrics)} recorded metrics"):
        finite_keys = (
            "final_train_loss",
            "final_validation_loss",
            "top1_accuracy",
            "top3_accuracy",
            "perplexity",
            "best_validation_loss",
        )
        non_finite = [key for key in finite_keys if not is_finite_number(metrics[key])]
        checks.check(not non_finite, "losses, accuracies, and perplexity are finite", ", ".join(non_finite))
        if not non_finite:
            plausible: list[str] = []
            if not (metrics["final_train_loss"] >= 0 and metrics["final_validation_loss"] >= 0 and metrics["best_validation_loss"] >= 0):
                plausible.append("losses must be non-negative")
            if not (0.0 <= metrics["top1_accuracy"] <= metrics["top3_accuracy"] <= 1.0):
                plausible.append("accuracies must satisfy 0 <= top1 <= top3 <= 1")
            if not (metrics["perplexity"] > 0 and math.isclose(metrics["perplexity"], math.exp(float(metrics["final_validation_loss"])), rel_tol=1e-6)):
                plausible.append("perplexity must equal exp(final_validation_loss)")
            if not (metrics["best_validation_loss"] <= metrics["final_validation_loss"] + 1e-9):
                plausible.append("best_validation_loss cannot exceed final_validation_loss")
            for key in ("epochs_completed", "configured_epochs", "vocab_size", "num_train_examples", "num_validation_examples"):
                if not (is_int(metrics[key]) and metrics[key] > 0):
                    plausible.append(f"{key} must be a positive integer")
            if is_int(metrics["epochs_completed"]) and is_int(metrics["configured_epochs"]):
                if metrics["epochs_completed"] > metrics["configured_epochs"]:
                    plausible.append("epochs_completed cannot exceed configured_epochs")
            if metrics["vocab_size"] != meta["vocab_size"]:
                plausible.append("metrics.vocab_size must match metadata vocab_size")
            checks.check(
                not plausible,
                "metrics are plausible",
                "; ".join(plausible) if plausible else
                f"train_loss={metrics['final_train_loss']:.4f} val_loss={metrics['final_validation_loss']:.4f} "
                f"top1={metrics['top1_accuracy']:.4f} top3={metrics['top3_accuracy']:.4f} ppl={metrics['perplexity']:.2f}",
            )

    history = meta.get("history") if isinstance(meta.get("history"), dict) else {}
    epochs_completed = metrics.get("epochs_completed") if is_int(metrics.get("epochs_completed")) else None
    history_ok = (
        isinstance(history.get("epochs"), list)
        and isinstance(history.get("train_loss"), list)
        and isinstance(history.get("val_loss"), list)
        and epochs_completed is not None
        and len(history["epochs"]) == len(history["train_loss"]) == len(history["val_loss"]) == epochs_completed
        and all(is_finite_number(value) for value in history["train_loss"] + history["val_loss"])
    )
    checks.check(
        history_ok,
        "training history is consistent with epochs_completed",
        f"{len(history.get('epochs', []))} recorded epochs" if isinstance(history, dict) else "",
    )

    try:
        predictions = predictor.predict("I will")
    except Exception as exc:
        checks.fail("prediction smoke test succeeds", f"{type(exc).__name__}: {exc}")
    else:
        probs = [item.probability for item in predictions]
        pred_ok = (
            len(predictions) == predictor.top_k
            and all(
                not token_is_special(item.word, SPECIAL_TOKENS) and is_word_token(item.word)
                for item in predictions
            )
            and all(is_finite_number(p) and 0.0 <= p <= 1.0 for p in probs)
            and probs == sorted(probs, reverse=True)
        )
        checks.check(
            pred_ok,
            "prediction smoke test returns filtered top-k word suggestions",
            ", ".join(f"{item.word}={item.probability:.4f}" for item in predictions),
        )


def token_is_special(token: str, specials: tuple[str, ...] | list[str]) -> bool:
    return token in specials


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def run_section(checks: CheckList, title: str, func: Callable[[], Any]) -> Any:
    """Run one validation group, converting unexpected exceptions to failures."""
    try:
        return func()
    except Exception as exc:  # pragma: no cover - defensive path
        checks.section(title)
        checks.fail(f"{title} validation raised an unexpected error", f"{type(exc).__name__}: {exc}")
        return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate TypeBoard configuration, data, knowledge base, and model files."
    )
    parser.add_argument(
        "--root",
        default=str(ROOT),
        help="Project root directory (default: the repository containing this script).",
    )
    args = parser.parse_args(argv)
    root = Path(args.root).expanduser().resolve()

    print("TypeBoard data validation")
    print(f"Project root: {root}")
    if not root.is_dir():
        print(f"[FAIL] Project root does not exist: {root}")
        print("\nValidation FAILED: 1 failed check, 0 passed")
        return 1

    checks = CheckList()
    holder: dict[str, Any] = {}

    def _config_section() -> None:
        holder["config"] = validate_config(root, checks)

    run_section(checks, "Configuration (config.json)", _config_section)
    config = holder.get("config")
    run_section(checks, "Corpus (data/corpus.txt)", lambda: validate_corpus(root, config, checks))
    run_section(checks, "Dictionary (data/dictionary.txt)", lambda: validate_dictionary(root, config, checks))
    run_section(
        checks,
        "Knowledge base (data/knowledge_base.json)",
        lambda: validate_knowledge_base(root, config, checks),
    )
    run_section(
        checks,
        "Model (models/model_meta.json + models/model_weights.txt)",
        lambda: validate_model(root, config, checks),
    )

    print()
    print("=" * 62)
    if checks.failed == 0:
        print(f"Validation PASSED: {checks.passed} checks passed, 0 failed")
        return 0
    print(f"Validation FAILED: {checks.passed} passed, {checks.failed} failed")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
