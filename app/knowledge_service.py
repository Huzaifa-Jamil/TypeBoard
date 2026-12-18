"""Knowledge-base/expert-system service used by the GUI.

This module glues the validated JSON knowledge base, the inference engine, and
the knowledge graph/layout together behind a small, GUI-friendly service:

* :meth:`KnowledgeService.load` loads the user-editable copy of the knowledge
  base (creating it from the read-only bundled default on first launch).  If
  the user copy is invalid, a read-only bundled fallback is loaded so the rest
  of the application remains usable and a helpful error message is exposed.
* :meth:`KnowledgeService.reload` reloads the file after a local edit.  An
  invalid edit never discards the previously working state.
* :meth:`KnowledgeService.restore_defaults` replaces the user copy with the
  bundled default and reloads it.
* :meth:`KnowledgeService.analyze` runs the inference engine with the current
  moderation thresholds and returns a :class:`ModerationResult`.
* :meth:`KnowledgeService.reasoning_path_labels` maps reasoning-path node IDs
  to human-readable labels using the live graph.

No network access or file writes outside the user data directory are
performed, and load/reload failures are reported through the return value and
``error`` attribute instead of raising into the GUI.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from app.paths import AppPaths, ensure_user_directories, restore_bundled_file
from app.settings import Settings
from expert_system import (
    Category,
    GraphLayout,
    InferenceEngine,
    KnowledgeBase,
    KnowledgeBaseError,
    KnowledgeGraph,
    ModerationResult,
    Node,
    Rule,
    build_knowledge_graph,
    compute_layout,
)

logger = logging.getLogger("typeboard.kb")

__all__ = ["KnowledgeService"]

_KNOWLEDGE_BASE_FILENAME = "knowledge_base.json"
_DEFAULT_WARN_MIN_SEVERITY = 1
_DEFAULT_BLOCK_MIN_SEVERITY = 4


def _coerce_thresholds(warn_min_severity: Any, block_min_severity: Any) -> tuple[int, int]:
    """Validate and normalize threshold values like :class:`InferenceEngine`.

    Raises :class:`ValueError` with a user-readable message when either value
    is not an integer between 1 and 5 or when ``warn > block``.
    """

    def as_severity(name: str, value: Any) -> int:
        if isinstance(value, bool):
            raise ValueError(f"{name} must be an integer between 1 and 5")
        try:
            number = int(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be an integer between 1 and 5") from exc
        if isinstance(value, float) and not value.is_integer():
            raise ValueError(f"{name} must be an integer between 1 and 5")
        if not (1 <= number <= 5):
            raise ValueError(f"{name} must be between 1 and 5 (got {value!r})")
        return number

    warn = as_severity("warn_min_severity", warn_min_severity)
    block = as_severity("block_min_severity", block_min_severity)
    if warn > block:
        raise ValueError("warn_min_severity cannot be greater than block_min_severity")
    return warn, block


class KnowledgeService:
    """Load, validate, reload, and query the TypeBoard expert system."""

    def __init__(self, paths: AppPaths, settings: Settings) -> None:
        self.paths = paths
        self.settings = settings

        self.knowledge_base: KnowledgeBase | None = None
        self.engine: InferenceEngine | None = None
        self.graph: KnowledgeGraph | None = None
        self.layout: GraphLayout | None = None
        self.source_path: Path = paths.user_knowledge_base
        self.error: str | None = None
        self.is_fallback: bool = False
        self.last_result: ModerationResult | None = None

        try:
            self.warn_min_severity, self.block_min_severity = _coerce_thresholds(
                settings.warn_min_severity, settings.block_min_severity
            )
        except (AttributeError, TypeError, ValueError):
            self.warn_min_severity = _DEFAULT_WARN_MIN_SEVERITY
            self.block_min_severity = _DEFAULT_BLOCK_MIN_SEVERITY

        # Snapshot of the settings thresholds last observed by this service.
        # It lets ``set_thresholds`` take effect without mutating settings,
        # while still honouring explicit later edits to the Settings object.
        self._settings_snapshot: tuple[Any, Any] = (
            getattr(settings, "warn_min_severity", self.warn_min_severity),
            getattr(settings, "block_min_severity", self.block_min_severity),
        )

    # ------------------------------------------------------------------ props
    @property
    def kb(self) -> KnowledgeBase | None:
        """Alias for :attr:`knowledge_base`."""
        return self.knowledge_base

    @property
    def categories(self) -> list[Category]:
        """Categories from the loaded knowledge base (empty when unavailable)."""
        kb = self.knowledge_base
        return list(kb.categories) if kb is not None else []

    @property
    def rules(self) -> list[Rule]:
        """Rules from the loaded knowledge base (empty when unavailable)."""
        kb = self.knowledge_base
        return list(kb.rules) if kb is not None else []

    # ---------------------------------------------------------------- helpers
    @property
    def _has_working_state(self) -> bool:
        return (
            self.knowledge_base is not None
            and self.engine is not None
            and self.graph is not None
            and self.layout is not None
        )

    @staticmethod
    def _format_reason(exc: BaseException) -> str:
        detail = str(exc).strip()
        if isinstance(exc, KnowledgeBaseError):
            return detail or "knowledge base validation failed"
        if detail:
            return f"{type(exc).__name__}: {detail}"
        return type(exc).__name__

    def _clear_state(self) -> None:
        self.knowledge_base = None
        self.engine = None
        self.graph = None
        self.layout = None

    def _read_settings_thresholds(self) -> tuple[int, int]:
        try:
            return _coerce_thresholds(
                self.settings.warn_min_severity, self.settings.block_min_severity
            )
        except (AttributeError, TypeError, ValueError) as exc:
            logger.warning(
                "Invalid moderation thresholds in settings (%s); using %s/%s.",
                exc,
                self.warn_min_severity,
                self.block_min_severity,
            )
            return self.warn_min_severity, self.block_min_severity

    def _build_components(
        self, kb: KnowledgeBase, warn: int, block: int
    ) -> tuple[InferenceEngine, KnowledgeGraph, GraphLayout]:
        """Build engine, graph, and layout for ``kb`` before touching live state."""
        engine = InferenceEngine(kb, warn_min_severity=warn, block_min_severity=block)
        graph = build_knowledge_graph(kb)
        layout = compute_layout(graph)
        return engine, graph, layout

    def _install(
        self,
        kb: KnowledgeBase,
        engine: InferenceEngine,
        graph: KnowledgeGraph,
        layout: GraphLayout,
        source_path: Path,
        *,
        is_fallback: bool,
    ) -> None:
        self.knowledge_base = kb
        self.engine = engine
        self.graph = graph
        self.layout = layout
        self.source_path = Path(source_path)
        self.is_fallback = bool(is_fallback)
        self.warn_min_severity = int(engine.warn_min_severity)
        self.block_min_severity = int(engine.block_min_severity)

    # ------------------------------------------------------------------- load
    def load(self) -> bool:
        """Load the user knowledge base, falling back to the bundled default.

        Returns ``True`` when the user copy loaded cleanly.  If the user copy
        is invalid/missing but the bundled default loads, the working fallback
        state is installed, ``is_fallback`` is set, ``error`` explains what
        was wrong with the user file, and ``False`` is returned.  If neither
        can be loaded, all expert-system state is cleared, ``error`` is set,
        and ``False`` is returned.  This method never raises for load errors.
        """
        user_path = self.paths.user_knowledge_base
        try:
            if not user_path.exists() or not self.paths.user_data_dir.exists():
                ensure_user_directories(self.paths)
            kb = KnowledgeBase.load(user_path)
            warn, block = self._read_settings_thresholds()
            engine, graph, layout = self._build_components(kb, warn, block)
        except Exception as exc:  # noqa: BLE001 - GUI must never crash on load
            detail = self._format_reason(exc)
            logger.warning(
                "Knowledge base load failed for user file '%s': %s",
                user_path,
                detail,
                exc_info=not isinstance(exc, KnowledgeBaseError),
            )
            return self._fallback_load(detail)

        self._install(
            kb, engine, graph, layout, user_path, is_fallback=False
        )
        self._settings_snapshot = (
            getattr(self.settings, "warn_min_severity", self.warn_min_severity),
            getattr(self.settings, "block_min_severity", self.block_min_severity),
        )
        self.error = None
        return True

    def _fallback_load(self, user_detail: str) -> bool:
        """Attempt to load the read-only bundled knowledge base."""
        user_path = self.paths.user_knowledge_base
        bundled_path = self.paths.bundled_data_dir / _KNOWLEDGE_BASE_FILENAME
        try:
            kb = KnowledgeBase.load(bundled_path)
            warn, block = self._read_settings_thresholds()
            engine, graph, layout = self._build_components(kb, warn, block)
        except Exception as exc:  # noqa: BLE001 - fallback failure must be safe
            bundled_detail = self._format_reason(exc)
            logger.warning(
                "Bundled fallback knowledge base '%s' could not be loaded: %s",
                bundled_path,
                bundled_detail,
                exc_info=not isinstance(exc, KnowledgeBaseError),
            )
            self._clear_state()
            self.source_path = user_path
            self.is_fallback = False
            self.error = (
                f"Could not load your knowledge base file '{user_path}': {user_detail} "
                f"The bundled default knowledge base '{bundled_path}' could not be "
                f"loaded either: {bundled_detail}"
            )
            return False

        self._install(
            kb, engine, graph, layout, bundled_path, is_fallback=True
        )
        self._settings_snapshot = (
            getattr(self.settings, "warn_min_severity", self.warn_min_severity),
            getattr(self.settings, "block_min_severity", self.block_min_severity),
        )
        self.error = (
            f"Could not load your knowledge base file '{user_path}': {user_detail} "
            "The bundled read-only default knowledge base is being used instead. "
            "Fix the JSON file and click Reload, or use Restore Defaults."
        )
        return False

    # ----------------------------------------------------------------- reload
    def reload(self) -> bool:
        """Reload the user knowledge base from disk, preserving state on error.

        A valid file replaces the knowledge base, engine, graph, and layout and
        returns ``True``.  An invalid file leaves the previously working state
        untouched and returns ``False`` with a helpful ``error`` message.  If
        no working state exists yet, this behaves like :meth:`load` (including
        bundled fallback handling).
        """
        if not self._has_working_state:
            return self.load()

        user_path = self.paths.user_knowledge_base
        try:
            kb = KnowledgeBase.load(user_path)
            raw_settings = (
                getattr(self.settings, "warn_min_severity", self.warn_min_severity),
                getattr(self.settings, "block_min_severity", self.block_min_severity),
            )
            if raw_settings != self._settings_snapshot:
                warn, block = self._read_settings_thresholds()
                snapshot_after = raw_settings
            else:
                warn, block = self.warn_min_severity, self.block_min_severity
                snapshot_after = self._settings_snapshot
            engine, graph, layout = self._build_components(kb, warn, block)
        except Exception as exc:  # noqa: BLE001 - GUI must never crash on reload
            detail = self._format_reason(exc)
            logger.warning(
                "Knowledge base reload failed for '%s': %s",
                user_path,
                detail,
                exc_info=not isinstance(exc, KnowledgeBaseError),
            )
            self.error = (
                f"Could not reload your knowledge base file '{user_path}': {detail} "
                "The previously loaded knowledge base is still active. "
                "Fix the JSON file and click Reload, or use Restore Defaults."
            )
            return False

        self._install(kb, engine, graph, layout, user_path, is_fallback=False)
        self._settings_snapshot = snapshot_after
        self.error = None
        return True

    # -------------------------------------------------------- restore defaults
    def restore_defaults(self) -> bool:
        """Restore the bundled knowledge base into the user file and reload."""
        try:
            copied = restore_bundled_file(self.paths, _KNOWLEDGE_BASE_FILENAME)
        except Exception as exc:  # noqa: BLE001 - report instead of crashing GUI
            detail = self._format_reason(exc)
            logger.warning("Failed to restore default knowledge base: %s", detail)
            self.error = f"Could not restore the default knowledge base: {detail}"
            return False

        if not copied:
            bundled_path = self.paths.bundled_data_dir / _KNOWLEDGE_BASE_FILENAME
            logger.warning(
                "Bundled default knowledge base '%s' is missing or could not be restored.",
                bundled_path,
            )
            self.error = (
                "Could not restore the default knowledge base: the bundled file "
                f"'{bundled_path}' is missing or unreadable."
            )
            return False

        return self.reload()

    # ------------------------------------------------------------- thresholds
    def set_thresholds(self, warn_min_severity: int, block_min_severity: int) -> None:
        """Validate and apply moderation thresholds to the active engine.

        Raises :class:`ValueError` for invalid thresholds (via the engine's
        ``set_policy`` when an engine is loaded).  The stored thresholds are
        updated, but the :class:`Settings` object is not modified or saved.
        """
        if self.engine is not None:
            # Authoritative validation and update via the engine itself.
            self.engine.set_policy(warn_min_severity, block_min_severity)
            warn = int(self.engine.warn_min_severity)
            block = int(self.engine.block_min_severity)
        else:
            warn, block = _coerce_thresholds(warn_min_severity, block_min_severity)

        self.warn_min_severity = warn
        self.block_min_severity = block
        # Mark the current settings values as observed, so a stale settings
        # object does not immediately override this explicit policy choice.
        self._settings_snapshot = (
            getattr(self.settings, "warn_min_severity", warn),
            getattr(self.settings, "block_min_severity", block),
        )

    def _sync_thresholds_from_settings(self) -> tuple[int, int]:
        raw = (
            getattr(self.settings, "warn_min_severity", self.warn_min_severity),
            getattr(self.settings, "block_min_severity", self.block_min_severity),
        )
        if raw != self._settings_snapshot:
            try:
                warn, block = _coerce_thresholds(*raw)
            except ValueError as exc:
                logger.warning(
                    "Ignoring invalid moderation thresholds in settings (%s); "
                    "keeping warn=%s block=%s.",
                    exc,
                    self.warn_min_severity,
                    self.block_min_severity,
                )
                self._settings_snapshot = raw
            else:
                self.warn_min_severity = warn
                self.block_min_severity = block
                self._settings_snapshot = raw
                if self.engine is not None:
                    self.engine.set_policy(warn, block)
        return self.warn_min_severity, self.block_min_severity

    # ---------------------------------------------------------------- analyze
    def analyze(self, message: str) -> ModerationResult:
        """Analyze ``message`` with the loaded expert system.

        Applies the effective moderation thresholds before calling the engine
        and stores the result in :attr:`last_result`.  Raises
        :class:`RuntimeError` only when no knowledge base/engine is available
        (for example if both the user file and bundled fallback were invalid).
        """
        if self.engine is None or self.knowledge_base is None:
            raise RuntimeError(
                "The knowledge base is not loaded, so message analysis is unavailable. "
                "Load a valid knowledge base or restore the default and try again."
            )

        warn, block = self._sync_thresholds_from_settings()
        self.engine.set_policy(warn, block)
        result = self.engine.analyze_message(message)
        self.last_result = result
        return result

    # ---------------------------------------------------------------- graph
    def get_node(self, node_id: str) -> Node | None:
        """Return the graph node for ``node_id``, or ``None`` if unavailable."""
        graph = self.graph
        if graph is None:
            return None
        try:
            return graph.get_node(node_id)
        except (TypeError, KeyError):
            return None

    def reasoning_path_labels(self, result: ModerationResult) -> list[str]:
        """Map ``result.reasoning_path`` node IDs to readable labels.

        Labels come from the live graph's node labels (falling back to the
        raw node ID when the graph is missing, a node is unknown, or a label
        is empty).  Node ordering matches ``result.reasoning_path``.
        """
        path = getattr(result, "reasoning_path", None) or []
        graph = self.graph
        labels: list[str] = []
        for node_id in path:
            node: Node | None = None
            if graph is not None and isinstance(node_id, str):
                try:
                    node = graph.get_node(node_id)
                except (TypeError, KeyError):
                    node = None
            label = getattr(node, "label", "") if node is not None else ""
            labels.append(str(label) if label else str(node_id))
        return labels
