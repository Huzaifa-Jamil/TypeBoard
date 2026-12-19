"""Main Tkinter application for TypeBoard.

The GUI is deliberately thin: all prediction, training, moderation, graph, and
persistence logic lives in the service and core modules.  Tk calls are made
only from the main thread; ANN training runs in a background worker thread and
reports progress through a ``queue.Queue`` polled with ``after``.
"""

from __future__ import annotations

import json
import logging
import os
import queue
import re
import subprocess
import sys
import threading
import time
import tkinter as tk
from collections.abc import Mapping
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Any, Callable

# ttf alias for ttk to reduce verbosity in GUI code
ttf = ttk

from app.knowledge_service import KnowledgeService
from app.model_service import ModelService
from app.paths import APP_NAME, DEFAULT_VERSION, AppPaths, ensure_user_directories, resolve_paths
from app.settings import Settings, load_settings
from app.theme import COLORS, configure_theme, mono_font, style_text_widget, ui_font
from app.widgets.keyboard import KeyboardWidget
from app.widgets.prediction_panel import PredictionPanel
from app.widgets.status_panel import StatusPanel, redacted_terms_text, sanitize_result_text
from expert_system import KnowledgeBase, ModerationResult, redact_term

__all__ = ["TypeBoardApp"]

_logger = logging.getLogger("typeboard.app")


def _mapping_get(data: Any, *keys: str, default: Any = None) -> Any:
    """Safely walk nested mappings (used for optional metadata fields)."""
    current = data
    for key in keys:
        if isinstance(current, Mapping) and key in current:
            current = current[key]
        else:
            return default
    return current


def _as_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number or number in (float("inf"), float("-inf")):
        return None
    return number


def _as_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = int(value)
    except (TypeError, ValueError):
        return None
    return number


class TypeBoardApp(tk.Tk):
    """TypeBoard desktop application main window."""

    PREDICTION_DEBOUNCE_MS = 160
    TRAIN_POLL_MS = 80

    def __init__(
        self,
        paths: AppPaths | None = None,
        settings: Settings | None = None,
        auto_load: bool = True,
    ) -> None:
        super().__init__()
        self.log = _logger
        self._closing = False
        self.paths: AppPaths = paths or resolve_paths()
        try:
            ensure_user_directories(self.paths)
        except Exception:  # noqa: BLE001 - directory issues are reported in UI
            self.log.exception("Could not prepare user data directories")
        self.settings: Settings = settings or load_settings(self.paths)
        self.build_bundle_dir = self.paths.bundle
        self.version = str(self.settings.defaults.get("version") or DEFAULT_VERSION)

        # ---- shared runtime state -----------------------------------------
        self.last_result: ModerationResult | None = None
        self.last_result_action: str | None = None
        self.last_sent: str | None = None
        self.sent_messages: list[str] = []
        self.last_predictions: list[Any] = []
        self._analysis_stale = False
        self._last_rule_analysis: dict[str, Any] | None = None
        self._prediction_after_id: str | None = None
        self.online_training_enabled: bool = True
        self._online_trained_token_count: int = 0

        # ---- training worker state ----------------------------------------
        self.training_active = False
        self._train_thread: threading.Thread | None = None
        self._train_queue: queue.Queue = queue.Queue()
        self._stop_event = threading.Event()
        self._train_poll_id: str | None = None
        self.last_training_result: Any = None
        self.last_training_error: str | None = None
        self.selected_corpus_path: Path | None = None
        self._log_seeded = False

        # ---- services ------------------------------------------------------
        self.model_service = ModelService(self.paths, self.settings)
        self.knowledge_service = KnowledgeService(self.paths, self.settings)
        self.model_load_ok = False
        self.kb_load_ok = False
        if auto_load:
            self._initial_service_load()

        # ---- window & theme -----------------------------------------------
        self.title("TypeBoard")
        self.minsize(1040, 700)
        self._apply_geometry()
        configure_theme(self)
        self.protocol("WM_DELETE_WINDOW", self.on_close)

        # ---- widgets / state holders (populated while building tabs) -------
        self.status_var = tk.StringVar(value="Ready. All processing is local.")
        self.last_status: tuple[str, str] = ("Ready. All processing is local.", "info")

        self._build_shell()
        self._build_keyboard_tab()
        self._build_rules_tab()
        self._build_ann_tab()
        self._build_about_tab()

        self.notebook.bind("<<NotebookTabChanged>>", self._on_tab_changed)

        # ---- initial refresh (each step guarded) ---------------------------
        for name, func in (
            ("knowledge base view", self.refresh_kb_view),
            ("model view", self.refresh_model_view),
            ("about view", self.refresh_about_view),
            ("predictions", self.refresh_predictions),
        ):
            try:
                func()
            except Exception:  # noqa: BLE001
                self.log.exception("Initial %s failed", name)
        if self.last_result is None:
            self.status_panel.clear()
        self.set_status("Ready. All text processing happens locally on this computer.", "info")

    # ------------------------------------------------------------------ setup
    def _apply_geometry(self) -> None:
        width, height = 1180, 800
        try:
            screen_w = self.winfo_screenwidth()
            screen_h = self.winfo_screenheight()
            x = max(0, (screen_w - width) // 2)
            y = max(0, (screen_h - height) // 2 - 20)
            self.geometry(f"{width}x{height}+{x}+{y}")
        except tk.TclError:
            self.geometry(f"{width}x{height}")

    def _initial_service_load(self) -> None:
        try:
            self.model_load_ok = bool(self.model_service.load(top_k=self.settings.top_k))
        except Exception:  # noqa: BLE001 - missing/corrupt model must not crash
            self.log.exception("Initial model load failed")
            self.model_load_ok = False
        try:
            self.kb_load_ok = bool(self.knowledge_service.load())
        except Exception:  # noqa: BLE001
            self.log.exception("Initial knowledge base load failed")
            self.kb_load_ok = False

    def report_callback_exception(self, exc: type[BaseException], val: BaseException, tb: Any) -> None:
        """Log unexpected Tk callback exceptions and show a friendly status."""
        self.log.error("Unhandled GUI callback error", exc_info=(exc, val, tb))
        try:
            self.set_status("Something went wrong in the interface. Details were written to the local log file.", "error")
        except Exception:  # pragma: no cover
            pass

    # ------------------------------------------------------------------ shell
    def _build_shell(self) -> None:
        header = ttk.Frame(self, padding=(18, 12, 18, 8))
        header.pack(fill="x")
        header.columnconfigure(0, weight=1)

        left = ttk.Frame(header)
        left.grid(row=0, column=0, sticky="w")
        self.title_label = ttk.Label(left, text="TypeBoard", style="Header.TLabel")
        self.title_label.pack(anchor="w")

        self.notebook = ttk.Notebook(self)
        self.notebook.pack(fill="both", expand=True, padx=16, pady=(0, 8))

        self.tab_keyboard = ttk.Frame(self.notebook, padding=10)
        self.tab_rules = ttk.Frame(self.notebook, padding=10)
        self.tab_ann = ttk.Frame(self.notebook, padding=10)
        self.tab_about = ttk.Frame(self.notebook, padding=10)

        self.notebook.add(self.tab_keyboard, text="  Smart Keyboard  ")
        self.notebook.add(self.tab_rules, text="  Expert System / Rules  ")
        self.notebook.add(self.tab_ann, text="  ANN Training  ")
        self.notebook.add(self.tab_about, text="  About  ")

    def _on_tab_changed(self, _event: tk.Event | None = None) -> None:
        try:
            current = self.notebook.select()
            self.after_idle(self._refresh_model_banner_wrap)
        except Exception:  # noqa: BLE001
            self.log.exception("Tab change handling failed")

    def _refresh_model_banner_wrap(self) -> None:
        try:
            if hasattr(self, "model_banner_label") and self.model_banner_label.winfo_exists():
                width = max(self.model_banner_label.winfo_width(), 400)
                self.model_banner_label.configure(wraplength=max(300, width - 28))
        except tk.TclError:
            pass

    # ------------------------------------------------------------- status bar
    LEVEL_COLORS: dict[str, str] = {
        "info": COLORS["info"],
        "success": COLORS["success"],
        "warning": COLORS["warning"],
        "error": COLORS["danger"],
        "danger": COLORS["danger"],
    }

    def set_status(self, message: str, level: str = "info") -> None:
        """Record the latest status message with a restrained colour cue."""
        level = level if level in self.LEVEL_COLORS else "info"
        self.status_var.set(str(message))
        self.last_status = (str(message), level)
        color = self.LEVEL_COLORS[level]
        if hasattr(self, "status_dot"):
            try:
                self.status_dot.configure(fg=color)
            except tk.TclError:
                pass

    # -------------------------------------------------------- message helpers
    def get_message(self) -> str:
        """Return the current composition text (without Tk's trailing newline)."""
        try:
            return self.composition.get("1.0", "end-1c")
        except tk.TclError:
            return ""

    def set_message(self, text: str) -> None:
        """Replace the composition text (useful for tests and accessibility)."""
        self.composition.delete("1.0", "end")
        self.composition.insert("1.0", str(text))
        self.composition.mark_set("insert", "end-1c")
        self.composition.see("insert")
        self._analysis_stale = bool(self.last_result is not None)
        self.refresh_predictions()

    # ----------------------------------------------------------- keyboard tab
    def _build_keyboard_tab(self) -> None:
        tab = self.tab_keyboard
        tab.columnconfigure(0, weight=3, minsize=520)
        tab.columnconfigure(1, weight=2, minsize=360)
        tab.rowconfigure(0, weight=1)

        # ---- left column: composition + on-screen keyboard -----------------
        left = ttk.Frame(tab)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        left.columnconfigure(0, weight=1)
        left.rowconfigure(0, weight=1)

        compose_card = ttk.Frame(left, style="Card.TFrame", padding=12)
        compose_card.grid(row=0, column=0, sticky="nsew")
        compose_card.columnconfigure(0, weight=1)
        compose_card.rowconfigure(1, weight=1)

        compose_header = ttk.Frame(compose_card, style="Surface.TFrame")
        compose_header.grid(row=0, column=0, sticky="ew", pady=(0, 6))
        compose_header.columnconfigure(0, weight=1)
        ttk.Label(compose_header, text="Message", style="CardTitle.TLabel").grid(row=0, column=0, sticky="w")

        text_frame = ttk.Frame(compose_card, style="Surface.TFrame")
        text_frame.grid(row=1, column=0, sticky="nsew")
        text_frame.columnconfigure(0, weight=1)
        text_frame.rowconfigure(0, weight=1)
        self.composition = tk.Text(
            text_frame,
            height=6,
            wrap="word",
            undo=True,
            maxundo=-1,
            autoseparators=True,
            font=ui_font(12),
            takefocus=True,
        )
        style_text_widget(self.composition, size=12)
        self.composition.grid(row=0, column=0, sticky="nsew")
        compose_vsb = ttk.Scrollbar(text_frame, orient="vertical", command=self.composition.yview)
        compose_vsb.grid(row=0, column=1, sticky="ns")
        self.composition.configure(yscrollcommand=compose_vsb.set)
        self.composition.bind("<KeyRelease>", self._on_composition_key_release)
        self.composition.bind("<Control-a>", self._select_all_composition)
        self.composition.bind("<Control-A>", self._select_all_composition)
        self.composition.bind("<<Paste>>", lambda _e: self.after_idle(self._schedule_prediction))
        self.composition.bind("<<Cut>>", lambda _e: self.after_idle(self._schedule_prediction))

        actions = ttk.Frame(compose_card, style="Surface.TFrame")
        actions.grid(row=2, column=0, sticky="ew", pady=(8, 0))
        for col in range(4):
            actions.columnconfigure(col, weight=0)
        self.check_button = ttk.Button(
            actions, text="Check Message", style="Accent.TButton", command=self._on_check_clicked
        )
        self.check_button.grid(row=0, column=0, padx=(0, 6))
        self.send_button = ttk.Button(
            actions, text="Send / Accept Message", style="Send.TButton", command=self._on_send_clicked
        )
        self.send_button.grid(row=0, column=1, padx=(0, 6))
        self.clear_button = ttk.Button(actions, text="Clear", command=self._on_clear_clicked)
        self.clear_button.grid(row=0, column=2, padx=(0, 6))
        self.undo_button = ttk.Button(actions, text="Undo", command=self._on_undo_clicked)
        self.undo_button.grid(row=0, column=3)

        keyboard_card = ttk.Frame(left, style="Card.TFrame", padding=12)
        keyboard_card.grid(row=1, column=0, sticky="ew", pady=(10, 0))
        keyboard_card.columnconfigure(0, weight=1)
        ttk.Label(keyboard_card, text="On-screen QWERTY keyboard", style="CardTitle.TLabel").grid(
            row=0, column=0, sticky="w", pady=(0, 6)
        )
        self.keyboard = KeyboardWidget(keyboard_card, on_key=self._on_keyboard_key, show_hint=False)
        self.keyboard.grid(row=1, column=0, sticky="ew")

        # ---- right column: predictions + moderation feedback ----------------
        right = ttk.Frame(tab)
        right.grid(row=0, column=1, sticky="nsew")
        right.columnconfigure(0, weight=1)
        right.rowconfigure(1, weight=1)
        max_slots = _as_int(_mapping_get(self.settings.defaults, "prediction", "top_k_max")) or 10
        self.prediction_panel = PredictionPanel(right, max_slots=max_slots, on_select=self.insert_suggestion)
        self.prediction_panel.grid(row=0, column=0, sticky="ew")
        self.status_panel = StatusPanel(right)
        self.status_panel.grid(row=1, column=0, sticky="nsew", pady=(10, 0))

    def _select_all_composition(self, _event: tk.Event | None = None) -> str:
        self.composition.tag_add("sel", "1.0", "end-1c")
        self.composition.mark_set("insert", "end-1c")
        self.composition.see("insert")
        return "break"

    def _on_composition_key_release(self, event: tk.Event | None = None) -> None:
        keysym = getattr(event, "keysym", "") or ""
        if keysym in {"Shift_L", "Shift_R", "Control_L", "Control_R", "Alt_L", "Alt_R", "Caps_Lock", "Escape", "Tab"}:
            return
        self._schedule_prediction()

    def _on_keyboard_key(self, key: str) -> None:
        """Handle logical keys emitted by the reusable KeyboardWidget."""
        try:
            text = self.composition
            text.focus_set()
            if key == "BACKSPACE":
                if text.tag_ranges("sel"):
                    text.delete("sel.first", "sel.last")
                else:
                    idx = text.index("insert")
                    if text.compare(idx, ">", "1.0"):
                        text.delete("insert-1c")
            elif key == "SPACE":
                self._insert_at_cursor(" ")
                # Word completed – trigger online learning + save weights
                self._train_online_from_composition()
                self._save_weights_after_typing_cycle()
            elif key == "ENTER":
                self._insert_at_cursor("\n")
            elif key == "SHIFT":
                return
            elif isinstance(key, str) and key:
                self._insert_at_cursor(key)
            text.see("insert")
            if self.last_result is not None:
                self._analysis_stale = True
                self.status_panel.set_stale(True)
            self._train_online_from_composition()
            self.refresh_predictions()
        except Exception:  # noqa: BLE001
            self.log.exception("On-screen key handling failed")
            self.set_status("Could not apply that key. See the local log for details.", "error")

    def _save_weights_after_typing_cycle(self) -> None:
        """Save model weights after each typing cycle so the .txt weights file is
        kept up to date without blocking the UI."""
        try:
            self.model_service.save_weights_to_user_dir()
        except Exception as exc:  # noqa: BLE001 - never crash the UI
            _logger.warning("Failed to save weights after typing cycle: %s", exc)

    def _insert_at_cursor(self, value: str) -> None:
        """Insert ``value`` replacing an active selection, as normal typing does."""
        text = self.composition
        if text.tag_ranges("sel"):
            text.delete("sel.first", "sel.last")
        text.insert("insert", value)

    def _schedule_prediction(self, delay_ms: int | None = None) -> None:
        if self._closing:
            return
        if self._analysis_stale is False and self.last_result is not None:
            self._analysis_stale = True
            self.status_panel.set_stale(True)
        if self._prediction_after_id is not None:
            try:
                self.after_cancel(self._prediction_after_id)
            except tk.TclError:
                pass
        delay = self.PREDICTION_DEBOUNCE_MS if delay_ms is None else max(0, int(delay_ms))
        self._prediction_after_id = self.after(delay, self._run_scheduled_prediction)

    def _run_scheduled_prediction(self) -> None:
        self._prediction_after_id = None
        if self._closing:
            return
        try:
            self._train_online_from_composition()
            self.refresh_predictions()
        except Exception:  # noqa: BLE001
            self.log.exception("Scheduled prediction refresh failed")

    def _train_online_from_composition(self, *, force_all: bool = False) -> int:
        """Train the loaded ANN incrementally on newly completed typed words."""
        if not self.online_training_enabled or self.training_active:
            return 0
        service = self.model_service
        if service is None or not getattr(service, "is_loaded", False):
            return 0
        predictor = getattr(service, "predictor", None)
        if predictor is None:
            return 0
        try:
            text = self.composition.get("1.0", "insert")
        except tk.TclError:
            return 0
        if not text:
            self._online_trained_token_count = 0
            return 0
        tokens = predictor.tokenizer.tokenize(text)
        if force_all or text[-1].isspace() or not text[-1].isalnum():
            completed = tokens
        else:
            completed = tokens[:-1]
        if len(completed) < self._online_trained_token_count:
            self._online_trained_token_count = len(completed)
            return 0
        if len(completed) == self._online_trained_token_count:
            return 0
        steps = service.online_train_on_tokens(
            completed,
            start_index=self._online_trained_token_count,
        )
        self._online_trained_token_count = len(completed)
        if steps > 0 and hasattr(self, "training_status_var") and not self.training_active:
            self._set_training_status(
                f"Runtime learning active – {service.online_updates} word update(s) applied while typing.",
                "info",
            )
        return steps

    def refresh_predictions(self) -> list[Any]:
        """Recompute next-word suggestions for the current composition text."""
        if self._prediction_after_id is not None:
            try:
                self.after_cancel(self._prediction_after_id)
            except tk.TclError:
                pass
            self._prediction_after_id = None
        service = self.model_service
        if service is None:
            self.last_predictions = []
            self.prediction_panel.set_message("Prediction service is unavailable. The rest of the app is still usable.")
            return []
        if not getattr(service, "is_loaded", False) or getattr(service, "predictor", None) is None:
            self.last_predictions = []
            detail = getattr(service, "error", None) or "No trained model is loaded."
            self.prediction_panel.clear(
                "Next-word suggestions are unavailable. Open the ANN Training tab to train a model. "
                f"({detail})"
            )
            return []
        try:
            context = self.composition.get("1.0", "insert")
            predictions = list(service.predict(context, top_k=self.settings.top_k) or [])
        except Exception:  # noqa: BLE001
            self.log.exception("Prediction failed")
            self.last_predictions = []
            self.prediction_panel.clear("Prediction is unavailable right now. The error was written to the local log.")
            self.set_status("Next-word prediction failed; the rest of the app is still usable.", "warning")
            return []
        self.last_predictions = predictions
        if not predictions:
            self.prediction_panel.set_predictions([], context=context)
        else:
            self.prediction_panel.set_predictions(predictions, context=context)
        return predictions

    def insert_suggestion(self, suggestion: Any) -> str:
        """Insert a predicted word at the cursor with clean spacing/punctuation."""
        if isinstance(suggestion, str):
            word = suggestion
        elif isinstance(suggestion, Mapping):
            word = str(suggestion.get("word") or suggestion.get("token") or "")
        else:
            word = str(getattr(suggestion, "word", suggestion) or "")
        word = word.strip()
        if not word:
            return ""
        text = self.composition
        try:
            text.focus_set()
            # Replace a selection first, matching normal typing behaviour.
            if text.tag_ranges("sel"):
                sel_start = text.index("sel.first")
                text.delete(sel_start, "sel.last")
                text.mark_set("insert", sel_start)
            prefix = text.get("1.0", "insert")
            suffix = text.get("insert", "end-1c")
            leading = ""
            if prefix:
                last = prefix[-1]
                if last not in (" ", "\t", "\n", "(", "[", "{", "\"", "'", "â€œ", "â€˜", "/", "-"):
                    leading = " "
            trailing = ""
            if suffix:
                first = suffix[0]
                if first in " \t\n":
                    trailing = ""
                elif first in ".,!?;:%)]}â€¦":
                    trailing = ""
                else:
                    trailing = " "
            else:
                trailing = " "
            insertion = leading + word + trailing
            text.edit_separator()
            text.insert("insert", insertion)
            if not trailing and suffix and suffix[0] in " \t\n":
                # Move the cursor past whitespace that was already present.
                whitespace_len = len(suffix) - len(suffix.lstrip(" \t\n"))
                if whitespace_len > 0:
                    text.mark_set("insert", f"insert + {whitespace_len}c")
            text.edit_separator()
            text.see("insert")
            if self.last_result is not None:
                self._analysis_stale = True
                self.status_panel.set_stale(True)
            self._train_online_from_composition(force_all=True)
            self.refresh_predictions()
        except Exception:  # noqa: BLE001
            self.log.exception("Suggestion insertion failed")
            self.set_status("Could not insert that suggestion. See the local log for details.", "error")
            return ""
        return word

    def clear_message(self) -> None:
        """Clear the composition area and reset keyboard feedback."""
        try:
            self.composition.delete("1.0", "end")
            self.composition.focus_set()
            self.last_result = None
            self.last_result_action = "cleared"
            self._analysis_stale = False
            self._online_trained_token_count = 0
            self.refresh_predictions()
            self.status_panel.clear("Message cleared. Type a new message, then choose Check Message.")
            self._clear_rule_analysis("No message analyzed yet.")
            self.set_status("Message cleared.", "info")
        except Exception:  # noqa: BLE001
            self.log.exception("Clear message failed")

    def undo_message(self) -> None:
        """Undo the last edit in the composition area if possible."""
        try:
            self.composition.focus_set()
            self.composition.edit_undo()
            self._schedule_prediction(delay_ms=0)
        except tk.TclError:
            self.set_status("Nothing to undo.", "info")

    def _on_check_clicked(self) -> None:
        self.check_message()

    def _on_send_clicked(self) -> None:
        self.send_message()
        # Save weights after the typing cycle so the .txt weights file is current.
        try:
            self._save_weights_after_typing_cycle()
        except Exception as exc:  # noqa: BLE001 - never crash the UI
            _logger.warning("Failed to save weights after send cycle: %s", exc)

    def _on_clear_clicked(self) -> None:
        self.clear_message()

    def _on_undo_clicked(self) -> None:
        self.undo_message()

    # ----------------------------------------------------- moderation methods
    def _reasoning_labels(self, result: Any) -> list[str]:
        """Human-readable, redacted labels for a result's reasoning path."""
        labels: list[str] = []
        service = self.knowledge_service
        if service is not None:
            try:
                labels = [str(item) for item in (service.reasoning_path_labels(result) or [])]
            except Exception:  # noqa: BLE001
                labels = []
        if not labels:
            raw = getattr(result, "reasoning_trace", None) or getattr(result, "reasoning_path", None) or []
            labels = [str(item) for item in raw]
        return [sanitize_result_text(label, result) for label in labels]

    def _update_rule_analysis(
        self, result: Any, action: str, reasoning: list[str] | None = None
    ) -> None:
        """Remember the latest rule analysis (the status panel renders it)."""
        self._last_rule_analysis = {
            "result": result,
            "action": str(action),
            "reasoning": list(reasoning or []),
        }

    def _clear_rule_analysis(self, message: str = "") -> None:
        """Reset the remembered rule analysis after a clear or KB reload."""
        self._last_rule_analysis = None
        if message:
            self.log.debug("Rule analysis cleared: %s", message)

    def check_message(self) -> ModerationResult | None:
        """Analyze the composition text with the expert system (no messageboxes)."""
        self._train_online_from_composition(force_all=True)
        text = self.get_message()
        if not text.strip():
            self.set_status("Type a message before checking.", "warning")
            self.status_panel.clear("Type a message first, then choose Check Message.")
            return None
        service = self.knowledge_service
        if service is None:
            self.status_panel.clear("The expert system is unavailable.")
            self.set_status("Expert system unavailable.", "error")
            return None
        try:
            result = service.analyze(text)
        except Exception as exc:  # noqa: BLE001 - show friendly message, never a traceback
            self.log.exception("Message analysis failed")
            self.last_result = None
            detail = getattr(service, "error", None) or str(exc).strip() or "The expert system could not analyze this message."
            if len(detail) > 400:
                detail = detail[:397] + "â€¦"
            self.status_panel.clear(f"Analysis unavailable: {detail}")
            self.status_panel.set_feedback(f"Analysis unavailable: {detail}", "danger")
            self._clear_rule_analysis("Analysis unavailable. Fix the knowledge base on the Expert System tab and try again.")
            self.set_status("Analysis unavailable – check the knowledge base on the Expert System tab.", "error")
            return None

        self.last_result = result
        self.last_result_action = "checked"
        self._analysis_stale = False
        reasoning = self._reasoning_labels(result)
        self.status_panel.show_result(result, action="checked", reasoning_labels=reasoning)
        self._update_rule_analysis(result, "checked", reasoning)

        # Word-by-word moderation analysis
        analysis = self._word_by_word_analysis(result)
        feedback_parts = []
        for word, status, decision in analysis:
            status_label = {"ALLOW": "Permitted", "WARN": "Warning", "BLOCK": "Not Permitted"}.get(status, status)
            feedback_parts.append(f"{word}: {status_label}")
        feedback_text = " | ".join(feedback_parts) if feedback_parts else ""
        if feedback_text:
            self.status_panel.set_feedback(f"Word-by-word: {feedback_text}", "info")

        decision = str(getattr(result, "decision", "ALLOW"))
        level = {"ALLOW": "success", "WARN": "warning", "BLOCK": "error"}.get(decision, "info")
        self.set_status(f"Checked – decision: {decision}.", level)
        return result

    def send_message(self) -> bool:
        """Run a fresh analysis then accept ALLOW/WARN or reject BLOCK."""
        text = self.get_message()
        if not text.strip():
            self.set_status("Type a message before sending.", "warning")
            self.status_panel.clear("Type a message first, then choose Send / Accept Message.")
            return False
        result = self.check_message()
        if result is None:
            return False
        decision = str(getattr(result, "decision", "ALLOW")).upper()
        reasoning = self._reasoning_labels(result)
        if decision not in ("ALLOW", "WARN"):
            # BLOCK (or anything unexpected) is never accepted as safe.
            self.last_result_action = "blocked_send_attempt"
            self.status_panel.show_result(
                result,
                action="sent",
                reasoning_labels=reasoning,
                feedback="Blocked messages are never accepted or sent. Edit the text to remove the abusive content and check again.",
                feedback_level="danger",
            )
            self._update_rule_analysis(result, "blocked_send_attempt", reasoning)
            self.set_status("Blocked: the message was not accepted or sent. Edit the text and try again.", "error")
            return False
        self.sent_messages.append(text)
        self.last_sent = text
        self.last_result_action = "sent"
        if decision == "WARN":
            self.status_panel.show_result(
                result,
                action="sent",
                reasoning_labels=reasoning,
                feedback="Sent with a warning – this message was not classified as benign.",
                feedback_level="warning",
            )
            self._update_rule_analysis(result, "sent", reasoning)
            self.set_status("Sent with a warning – lower-severity abuse was detected.", "warning")
        else:
            self.status_panel.show_result(
                result,
                action="sent",
                reasoning_labels=reasoning,
                feedback="Accepted and sent as benign – no configured abusive term was detected.",
                feedback_level="success",
            )
            self._update_rule_analysis(result, "sent", reasoning)
            self.set_status("Message accepted and sent (local simulation).", "success")
        return True

    # ----------------------------------------------------- moderation analysis per word
    def _word_by_word_analysis(self, result: Any) -> list[tuple[str, str, str]]:
        """Return word-by-word moderation analysis from a moderation result.

        Returns list of (word, status, decision) tuples.
        """
        analysis = []
        matched_terms = getattr(result, "matched_terms", []) or []
        matched_phrases = getattr(result, "matched_phrases", []) or []
        decision = str(getattr(result, "decision", "ALLOW"))

        kb = getattr(self.knowledge_service, "knowledge_base", None)
        categories = list(getattr(kb, "categories", None) or [])

        # Build a lookup from category id to severity.
        cat_severity = {cat.id: cat.severity for cat in categories}

        def category_for(term: str) -> str | None:
            for cat in categories:
                if term in cat.terms:
                    return cat.id
            return None

        # Add matched terms with their category status.
        for term in matched_terms:
            cat_id = category_for(term)
            status = cat_severity.get(cat_id, 0) if cat_id else "ALLOW"
            analysis.append((term, status, decision))

        for term in matched_phrases:
            cat_id = category_for(term)
            status = cat_severity.get(cat_id, 0) if cat_id else "ALLOW"
            analysis.append((term, status, decision))

        # Add any categories that weren't from matched terms.
        detected_categories = list(getattr(result, "categories", []) or [])
        for cat_id in detected_categories:
            if cat_id not in [a[0] for a in analysis]:
                sev = cat_severity.get(cat_id, 0)
                analysis.append(("(category)", sev, decision))

        return analysis

    # ---------------------------------------------------- expert system tab
    def _build_rules_tab(self) -> None:
        tab = self.tab_rules
        tab.columnconfigure(0, weight=1)
        tab.rowconfigure(1, weight=1)

        toolbar = ttk.Frame(tab)
        toolbar.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        toolbar.columnconfigure(0, weight=1)
        titles = ttk.Frame(toolbar)
        titles.grid(row=0, column=0, sticky="w")
        ttk.Label(titles, text="Expert System / Rule Explorer", style="Title.TLabel").pack(anchor="w")
        self.rules_summary_var = tk.StringVar(value="Loading knowledge baseâ€¦")
        self.rules_summary_label = ttk.Label(
            titles, textvariable=self.rules_summary_var, style="Subtitle.TLabel", wraplength=680, justify="left"
        )
        self.rules_summary_label.pack(anchor="w")

        buttons = ttk.Frame(toolbar)
        buttons.grid(row=0, column=1, sticky="ne")
        self.reload_kb_button = ttk.Button(
            buttons, text="Reload Knowledge Base", style="Accent.TButton", command=self._on_reload_kb_clicked
        )
        self.reload_kb_button.grid(row=0, column=0, padx=(0, 6))
        self.restore_kb_button = ttk.Button(
            buttons, text="Restore Defaults", command=self._on_restore_kb_clicked
        )
        self.restore_kb_button.grid(row=0, column=1)

        self.kb_error_var = tk.StringVar(value="")
        self.kb_error_label = tk.Label(
            tab,
            textvariable=self.kb_error_var,
            bg=COLORS["danger_bg"],
            fg=COLORS["danger"],
            font=ui_font(9, "bold"),
            anchor="w",
            justify="left",
            padx=10,
            pady=7,
            wraplength=980,
        )
        self.kb_error_label.grid(row=1, column=0, sticky="ew", pady=(0, 8))
        self.kb_error_label.grid_remove()        # ---- Knowledge Base Manager section --------------------------------
        kb_manager = ttk.Frame(tab, style="Card.TFrame", padding=10)
        kb_manager.grid(row=1, column=0, sticky="nsew", pady=(0, 8))
        kb_manager.columnconfigure(0, weight=1)
        kb_manager.rowconfigure(1, weight=1)

        # Search bar
        search_frame = ttk.Frame(kb_manager, style="Surface.TFrame", padding=(6, 4))
        search_frame.grid(row=0, column=0, sticky="ew", pady=(0, 6))
        search_frame.columnconfigure(0, weight=1)
        self.kb_search_var = tk.StringVar()
        self.kb_search_entry = ttk.Entry(search_frame, textvariable=self.kb_search_var)
        self.kb_search_entry.grid(row=0, column=0, sticky="ew", padx=(0, 6))
        # Use variable trace instead of key release bind
        # This avoids tkinter callback resolution issues in frozen environments
        self.kb_search_var.trace_add("write", lambda *args: self._on_kb_search())
        ttk.Label(search_frame, text="Search words/phrases", style="CardMuted.TLabel").grid(row=0, column=1, sticky="w")

        # KB table
        table_frame = ttk.Frame(kb_manager, style="Surface.TFrame", padding=(6, 4))
        table_frame.grid(row=1, column=0, sticky="nsew", pady=(0, 6))
        table_frame.columnconfigure(0, weight=1)
        table_frame.rowconfigure(0, weight=1)

        self.kb_tree = ttk.Treeview(
            table_frame,
            columns=("word", "category", "severity", "action"),
            show="headings",
            selectmode="browse",
        )
        kb_columns = [
            ("word", "Word / Phrase", 250, True),
            ("category", "Category", 140, False),
            ("severity", "Severity", 60, False),
            ("action", "Action", 70, False),
        ]
        for key, heading, width, stretch in kb_columns:
            self.kb_tree.heading(key, text=heading, anchor="w")
            self.kb_tree.column(key, width=width, minwidth=30, stretch=stretch, anchor="w")
        self.kb_tree.grid(row=0, column=0, sticky="nsew")

        kb_vsb = ttk.Scrollbar(table_frame, orient="vertical", command=self.kb_tree.yview)
        kb_vsb.grid(row=0, column=1, sticky="ns")
        kb_hsb = ttk.Scrollbar(table_frame, orient="horizontal", command=self.kb_tree.xview)
        kb_hsb.grid(row=1, column=0, sticky="ew")
        self.kb_tree.configure(yscrollcommand=kb_vsb.set, xscrollcommand=kb_hsb.set)

        # Buttons row
        btn_frame = ttk.Frame(kb_manager, style="Surface.TFrame", padding=(6, 4))
        btn_frame.grid(row=2, column=0, sticky="ew", pady=(4, 0))
        btn_frame.columnconfigure((0, 1, 2, 3), weight=1)

        self.kb_add_button = ttk.Button(btn_frame, text="Add Word", style="Tool.TButton", command=lambda: self._on_kb_add_clicked())
        self.kb_add_button.grid(row=0, column=0, padx=(0, 4), sticky="ew")

        self.kb_edit_button = ttk.Button(btn_frame, text="Edit Severity", style="Tool.TButton", command=lambda: self._on_kb_edit_clicked(), state="disabled")
        self.kb_edit_button.grid(row=0, column=1, padx=(0, 4), sticky="ew")

        self.kb_delete_button = ttk.Button(btn_frame, text="Delete", style="Danger.TButton", command=lambda: self._on_kb_delete_clicked(), state="disabled")
        self.kb_delete_button.grid(row=0, column=2, padx=(0, 4), sticky="ew")

        self.kb_reload_button = ttk.Button(btn_frame, text="Reload from JSON", style="Accent.TButton", command=lambda: self._on_kb_reload_clicked())
        self.kb_reload_button.grid(row=0, column=3, padx=(4, 0), sticky="ew")

        # Status line
        self.kb_status_var = tk.StringVar(value="")
        ttk.Label(kb_manager, textvariable=self.kb_status_var, style="CardMuted.TLabel", anchor="w").grid(
            row=3, column=0, sticky="ew", pady=(6, 0)
        )

        # Word detail panel (right side - showing selected word's info)
        detail_frame = ttk.Frame(kb_manager, style="Card.TFrame", padding=10)
        detail_frame.grid(row=1, column=1, sticky="nsew", padx=(10, 0), pady=(0, 6))
        detail_frame.columnconfigure(0, weight=1)
        detail_frame.rowconfigure(5, weight=1)

        ttk.Label(detail_frame, text="Word Details", style="CardTitle.TLabel").grid(row=0, column=0, sticky="w", pady=(0, 6))

        self.kb_word_var = tk.StringVar(value="â€”")
        ttk.Label(detail_frame, text="Word / Phrase:").grid(row=1, column=0, sticky="w", pady=2)
        ttk.Label(detail_frame, textvariable=self.kb_word_var, style="CardValue.TLabel", wraplength=260).grid(row=2, column=0, sticky="w", pady=2)

        self.kb_cat_var = tk.StringVar(value="â€”")
        ttk.Label(detail_frame, text="Category:").grid(row=3, column=0, sticky="w", pady=2)
        ttk.Label(detail_frame, textvariable=self.kb_cat_var, style="CardValue.TLabel", wraplength=260).grid(row=4, column=0, sticky="w", pady=2)

        self.kb_sev_var = tk.StringVar(value="â€”")
        ttk.Label(detail_frame, text="Severity:").grid(row=5, column=0, sticky="w", pady=2)
        ttk.Label(detail_frame, textvariable=self.kb_sev_var, style="CardValue.TLabel", wraplength=260).grid(row=6, column=0, sticky="w", pady=2)

        self.kb_act_var = tk.StringVar(value="â€”")
        ttk.Label(detail_frame, text="Action:").grid(row=7, column=0, sticky="w", pady=2)
        ttk.Label(detail_frame, textvariable=self.kb_act_var, style="CardValue.TLabel", wraplength=260).grid(row=8, column=0, sticky="w", pady=2)

        # Bind tree selection
        self.kb_tree.bind("<<TreeviewSelect>>", lambda ev=None: self._on_kb_select(ev))

        # Initial load
        self._load_kb_into_tree()

    # ---- Knowledge Base Manager internals --------------------------------

    def _kb_path(self) -> Path:
        """Return the user-editable knowledge base JSON path."""
        return self.paths.user_knowledge_base

    def _load_kb_raw(self) -> dict[str, Any]:
        """Return the validated user knowledge base as a mutable JSON document.

        ``KnowledgeBase.load`` validates the file first, so callers can safely
        mutate the returned mapping (a deep copy) and hand it back to
        :meth:`_save_kb_raw` for re-validation and atomic persistence.
        """
        return KnowledgeBase.load(self._kb_path()).raw

    def _save_kb_raw(self, data: dict[str, Any]) -> bool:
        """Validate, atomically save, reload, and refresh a knowledge base document."""
        validated = KnowledgeBase.from_dict(data, source=self._kb_path())
        tmp_path = self._kb_path().with_suffix(".json.tmp")
        with open(tmp_path, "w", encoding="utf-8") as handle:
            json.dump(validated.to_dict(), handle, indent=2, ensure_ascii=False)
            handle.write("\n")
        os.replace(tmp_path, self._kb_path())
        # Rebuild the inference engine/graph and repopulate the table.
        self.knowledge_service.reload()
        self._load_kb_into_tree()
        return True

    def _load_kb_into_tree(self, search: str = "") -> None:
        """Populate the KB tree from the user knowledge base JSON."""
        try:
            kb = KnowledgeBase.load(self._kb_path())
            # Collect all terms from all categories
            rows: list[tuple[str, str, int, str]] = []
            for cat in kb.categories:
                for term in cat.terms:
                    rows.append((term, cat.label, cat.severity, cat.default_action))
            # Filter by search if provided
            if search:
                s = search.lower()
                rows = [r for r in rows if s in r[0].lower() or s in r[1].lower()]
            # Clear and repopulate
            for i in self.kb_tree.get_children():
                self.kb_tree.delete(i)
            for word, cat_label, sev, action in rows:
                self.kb_tree.insert("", "end", values=(word, cat_label, sev, action))
            self.kb_status_var.set(f"Loaded {len(rows)} word/phrase entries from knowledge base.")
            self.kb_error_var.set("")
            self.kb_error_label.grid_remove()
        except Exception as exc:  # noqa: BLE001 - show friendly error
            self.kb_status_var.set(f"Could not load knowledge base: {exc}")
            self.kb_error_var.set(str(exc))
            self.kb_error_label.grid()

    def refresh_kb_view(self) -> None:
        """Refresh the knowledge base view (tree + summary)."""
        try:
            self._load_kb_into_tree()
        except Exception:  # noqa: BLE001 - never crash the UI
            self.log.exception("Refresh knowledge base view failed")

    def _on_kb_select(self, _event: tk.Event | None = None) -> None:
        """Enable/disable edit/delete and show detail readout for the selected entry."""
        selection = self.kb_tree.selection()
        if not selection:
            self.kb_add_button.state(["!disabled"])
            self.kb_edit_button.state(["disabled"])
            self.kb_delete_button.state(["disabled"])
            self.kb_word_var.set("â€”")
            self.kb_cat_var.set("â€”")
            self.kb_sev_var.set("â€”")
            self.kb_act_var.set("â€”")
            return
        item = selection[0]
        values = self.kb_tree.item(item, "values")
        if values:
            word, cat_label, sev, action = values
            self.kb_word_var.set(word)
            self.kb_cat_var.set(cat_label or "â€”")
            self.kb_sev_var.set(str(sev) if sev is not None else "â€”")
            self.kb_act_var.set(action or "â€”")
            self.kb_add_button.state(["disabled"])
            self.kb_edit_button.state(["!disabled"])
            self.kb_delete_button.state(["!disabled"])

    def _on_kb_search(self, event: tk.Event | None = None) -> None:
        self._load_kb_into_tree(search=self.kb_search_var.get())

    def _on_kb_add_clicked(self) -> None:
        """Open a simple add-word dialog and persist the new entry."""
        dialog = tk.Toplevel(self)
        dialog.title("Add Word / Phrase")
        dialog.geometry("360x280")
        dialog.resizable(False, False)
        dialog.transient(self)
        dialog.grab_set()

        form = ttk.Frame(dialog, padding=12)
        form.grid(row=0, column=0, sticky="nsew")
        form.columnconfigure(1, weight=1)

        ttk.Label(form, text="Word / Phrase:").grid(row=0, column=0, sticky="w", pady=2)
        word_var = tk.StringVar()
        ttk.Entry(form, textvariable=word_var).grid(row=0, column=1, sticky="ew", pady=2)

        ttk.Label(form, text="Category Label:").grid(row=1, column=0, sticky="w", pady=2)
        cat_var = tk.StringVar(value="profanity")
        ttk.Entry(form, textvariable=cat_var).grid(row=1, column=1, sticky="ew", pady=2)

        ttk.Label(form, text="Severity (1-5):").grid(row=2, column=0, sticky="w", pady=2)
        sev_var = tk.StringVar(value="1")
        ttk.Entry(form, textvariable=sev_var, width=6).grid(row=2, column=1, sticky="w", pady=2)

        ttk.Label(form, text="Action (WARN/BLOCK):").grid(row=3, column=0, sticky="w", pady=2)
        act_var = tk.StringVar(value="WARN")
        act_combo = ttk.Combobox(form, textvariable=act_var, values=["WARN", "BLOCK"], state="readonly", width=10)
        act_combo.grid(row=3, column=1, sticky="w", pady=2)

        def do_add() -> None:
            w = word_var.get().strip()
            c = cat_var.get().strip()
            try:
                s = int(sev_var.get())
            except ValueError:
                messagebox.showerror("Invalid severity", "Severity must be an integer 1â€“5.", parent=dialog)
                return
            if not (1 <= s <= 5):
                messagebox.showerror("Invalid severity", "Severity must be an integer 1â€“5.", parent=dialog)
                return
            a = act_var.get().strip().upper()
            if a not in ("WARN", "BLOCK"):
                messagebox.showerror("Invalid action", "Action must be WARN or BLOCK.", parent=dialog)
                return
            if not w:
                messagebox.showerror("Missing word", "Please enter a word or phrase.", parent=dialog)
                return
            # Persist to knowledge base JSON
            try:
                ok = self._kb_add_term(w, c, s, a)
                if ok:
                    self._load_kb_into_tree()
                    self._on_kb_select()  # refresh detail display
                    dialog.destroy()
                else:
                    messagebox.showerror("Add failed", "Could not add term to knowledge base.", parent=dialog)
            except Exception as exc:  # noqa: BLE001
                messagebox.showerror("Error", f"Failed to add word: {exc}", parent=dialog)
                _logger.exception("KB add term failed")

        btns = ttk.Frame(form)
        btns.grid(row=4, column=0, columnspan=2, pady=12)
        btns.columnconfigure((0, 1), weight=1)
        ttk.Button(btns, text="Add", command=do_add).grid(row=0, column=0, padx=6, sticky="ew")
        ttk.Button(btns, text="Cancel", command=dialog.destroy).grid(row=0, column=1, padx=6, sticky="ew")

    def _kb_add_term(self, term: str, category: str, severity: int, action: str) -> bool:
        """Add a term to the user knowledge base JSON. Returns True on success."""
        term = str(term).strip()
        category = str(category).strip()
        if not term or not category:
            return False
        try:
            data = self._load_kb_raw()
            categories = data.setdefault("categories", [])
            if not isinstance(categories, list):
                return False

            cat_id = re.sub(r"[^a-z0-9_]+", "_", category.lower()).strip("_")[:40] or "profanity"
            target: dict[str, Any] | None = None
            for cat in categories:
                if not isinstance(cat, dict):
                    continue
                if str(cat.get("label", "")).strip().lower() == category.lower() or cat.get("id") == cat_id:
                    target = cat
                    break

            if target is None:
                # Ensure the generated category id is unique.
                existing_ids = {str(cat.get("id")) for cat in categories if isinstance(cat, dict)}
                unique_id = cat_id
                suffix = 2
                while unique_id in existing_ids:
                    unique_id = f"{cat_id}_{suffix}"
                    suffix += 1
                categories.append(
                    {
                        "id": unique_id,
                        "label": category,
                        "description": f"User-added category: {category}",
                        "severity": int(severity),
                        "default_action": action,
                        "terms": [term],
                    }
                )
            else:
                terms = target.setdefault("terms", [])
                if not isinstance(terms, list):
                    return False
                if term in terms:
                    return True  # already present
                terms.append(term)
            return self._save_kb_raw(data)
        except Exception:  # noqa: BLE001 - never crash the dialog
            _logger.exception("Failed to add term to knowledge base")
            return False

    def _on_kb_edit_clicked(self) -> None:
        """Open an edit dialog for the selected word's severity/category."""
        selection = self.kb_tree.selection()
        if not selection:
            return
        item = selection[0]
        values = self.kb_tree.item(item, "values")
        if not values:
            return
        word, old_cat, old_sev, old_act = values

        dialog = tk.Toplevel(self)
        dialog.title("Edit Word / Phrase")
        dialog.geometry("360x280")
        dialog.resizable(False, False)
        dialog.transient(self)
        dialog.grab_set()

        form = ttk.Frame(dialog, padding=12)
        form.grid(row=0, column=0, sticky="nsew")
        form.columnconfigure(1, weight=1)

        ttk.Label(form, text="Word / Phrase:").grid(row=0, column=0, sticky="w", pady=2)
        word_var = tk.StringVar(value=word)
        w_entry = ttk.Entry(form, textvariable=word_var, state="readonly")
        w_entry.grid(row=0, column=1, sticky="ew", pady=2)

        ttk.Label(form, text="Category Label:").grid(row=1, column=0, sticky="w", pady=2)
        cat_var = tk.StringVar(value=old_cat)
        ttk.Entry(form, textvariable=cat_var).grid(row=1, column=1, sticky="ew", pady=2)

        ttk.Label(form, text="Severity (1-5):").grid(row=2, column=0, sticky="w", pady=2)
        sev_var = tk.StringVar(value=str(old_sev))
        ttk.Entry(form, textvariable=sev_var, width=6).grid(row=2, column=1, sticky="w", pady=2)

        ttk.Label(form, text="Action (WARN/BLOCK):").grid(row=3, column=0, sticky="w", pady=2)
        act_var = tk.StringVar(value=old_act)
        act_combo = ttk.Combobox(form, textvariable=act_var, values=["WARN", "BLOCK"], state="readonly", width=10)
        act_combo.grid(row=3, column=1, sticky="w", pady=2)

        def do_edit() -> None:
            w = word_var.get().strip()
            c = cat_var.get().strip()
            try:
                s = int(sev_var.get())
            except ValueError:
                messagebox.showerror("Invalid severity", "Severity must be an integer 1â€“5.", parent=dialog)
                return
            if not (1 <= s <= 5):
                messagebox.showerror("Invalid severity", "Severity must be an integer 1â€“5.", parent=dialog)
                return
            a = act_var.get().strip().upper()
            if a not in ("WARN", "BLOCK"):
                messagebox.showerror("Invalid action", "Action must be WARN or BLOCK.", parent=dialog)
                return
            # Persist the edit
            try:
                ok = self._kb_edit_term(w, word, c, s, a)
                if ok:
                    self._load_kb_into_tree()
                    self._on_kb_select()
                    dialog.destroy()
                else:
                    messagebox.showerror("Edit failed", "Could not edit term in knowledge base.", parent=dialog)
            except Exception as exc:  # noqa: BLE001
                messagebox.showerror("Error", f"Failed to edit word: {exc}", parent=dialog)
                _logger.exception("KB edit term failed")

        btns = ttk.Frame(form)
        btns.grid(row=4, column=0, columnspan=2, pady=12)
        btns.columnconfigure((0, 1), weight=1)
        ttk.Button(btns, text="Save", command=do_edit).grid(row=0, column=0, padx=6, sticky="ew")
        ttk.Button(btns, text="Cancel", command=dialog.destroy).grid(row=0, column=1, padx=6, sticky="ew")

    def _kb_edit_term(self, term: str, old_term: str, category: str, severity: int, action: str) -> bool:
        """Edit a term in the user knowledge base JSON. Returns True on success."""
        term = str(term).strip()
        old_term = str(old_term or term).strip()
        category = str(category).strip()
        if not term or not category:
            return False
        try:
            data = self._load_kb_raw()
            categories = data.get("categories", [])
            target: dict[str, Any] | None = None
            for cat in categories:
                if isinstance(cat, dict) and old_term in (cat.get("terms") or []):
                    target = cat
                    break
            if target is None:
                # Not found where expected: add it instead of silently losing it.
                return self._kb_add_term(term, category, severity, action)

            terms = target.setdefault("terms", [])
            if term != old_term:
                if term not in terms:
                    terms.append(term)
                terms.remove(old_term)
            target["label"] = category
            target["severity"] = int(severity)
            target["default_action"] = action
            return self._save_kb_raw(data)
        except Exception:  # noqa: BLE001 - never crash the dialog
            _logger.exception("Failed to edit term in knowledge base")
            return False

    def _on_kb_delete_clicked(self) -> None:
        """Delete the selected word/phrase from the knowledge base."""
        selection = self.kb_tree.selection()
        if not selection:
            return
        item = selection[0]
        values = self.kb_tree.item(item, "values")
        if not values:
            return
        word, cat_label, sev, action = values

        if not messagebox.askyesno(
            "Delete Word / Phrase",
            f"Are you sure you want to delete {word} from the knowledge base?",
            parent=self,
        ):
            return

        try:
            data = self._load_kb_raw()
            categories = data.get("categories", [])
            removed = False
            for cat in list(categories):
                if not isinstance(cat, dict):
                    continue
                terms = cat.get("terms") or []
                if word in terms:
                    terms.remove(word)
                    if not terms:
                        # Remove empty category
                        categories.remove(cat)
                    removed = True
                    break

            if not removed:
                _logger.warning("Attempted to delete '%s' but term not found in KB", word)
                self.kb_status_var.set(f'Term "{word}" not found in knowledge base.')
                return

            self._save_kb_raw(data)
            self._on_kb_select()  # clear detail display
            self.kb_status_var.set(f'Deleted "{word}" from knowledge base.')
        except Exception as exc:  # noqa: BLE001
            _logger.exception("Failed to delete term from knowledge base")
            self.kb_status_var.set(f"Failed to delete term: {exc}")

    def _on_kb_reload_clicked(self) -> None:
        """Reload the knowledge base from the user JSON file."""
        try:
            ok = self.knowledge_service.reload()
            if ok:
                self._load_kb_into_tree()
                self._on_kb_select()
                self.kb_status_var.set("Knowledge base reloaded successfully.")
            else:
                self.kb_status_var.set(f"Reload failed: {self.knowledge_service.error or 'unknown error'}")
        except Exception as exc:  # noqa: BLE001
            _logger.exception("KB reload failed")
            self.kb_status_var.set(f"Reload failed: {exc}")

    # Convenience alias for tests/scripts; defined after restore_knowledge_base method.

    def reload_knowledge_base(self) -> bool:
        """Reload the user knowledge base from disk; rebuild tables and graph."""
        service = self.knowledge_service
        if service is None:
            self.set_status("Knowledge base service unavailable.", "error")
            return False
        try:
            ok = bool(service.reload())
        except Exception:  # noqa: BLE001
            self.log.exception("Knowledge base reload raised")
            ok = False
        if ok:
            self.last_result = None
            self.last_result_action = None
            self._analysis_stale = False
            self._clear_rule_analysis()
            self.refresh_kb_view()
            self.status_panel.clear("Knowledge base reloaded – check a message to analyze it with the updated rules.")
            return True
        # Failed reload: service keeps any previously working state and sets error.
        self.refresh_kb_view()
        self.set_status(
            "Knowledge base reload failed – see the validation message on the Expert System tab.", "error"
        )
        return False

    def restore_knowledge_base(self) -> bool:
        """Restore the bundled default knowledge base and reload it."""
        service = self.knowledge_service
        if service is None:
            self.set_status("Knowledge base service unavailable.", "error")
            return False
        try:
            ok = bool(service.restore_defaults())
        except Exception:  # noqa: BLE001
            self.log.exception("Restoring default knowledge base raised")
            ok = False
        if ok:
            self.last_result = None
            self.last_result_action = None
            self._analysis_stale = False
            self._clear_rule_analysis()
            self.refresh_kb_view()
            self.status_panel.clear("Default knowledge base restored – check a message to analyze it again.")
            self.set_status("Bundled default knowledge base restored and reloaded.", "success")
            return True
        self.refresh_kb_view()
        self.set_status("Could not restore the default knowledge base – see the Expert System tab.", "error")
        return False

    # Convenience alias for tests/scripts.
    restore_defaults = restore_knowledge_base

    def _on_reload_kb_clicked(self) -> None:
        self.reload_knowledge_base()

    def _on_restore_kb_clicked(self) -> None:
        self.restore_knowledge_base()

    # ------------------------------------------------------ ANN training tab
    def _build_ann_tab(self) -> None:
        tab = self.tab_ann
        tab.columnconfigure(0, weight=1)
        tab.rowconfigure(3, weight=1)

        header = ttf.Frame(tab)
        header.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        header.columnconfigure(0, weight=1)
        ttf.Label(header, text="ANN Training & Evaluation", style="Title.TLabel").grid(row=0, column=0, sticky="w")
        ttf.Label(
            header,
            text=(
                "Feed-forward next-word model implemented with NumPy and trained locally on CPU. "
                "The bundled corpus is small and educational; predictions are modest by design."
            ),
            style="Subtitle.TLabel",
        ).grid(row=1, column=0, sticky="w")

        self.model_status_var = tk.StringVar(value="Checking modelâ€¦")
        self.model_banner_label = tk.Label(
            tab,
            textvariable=self.model_status_var,
            bg=COLORS["info_bg"],
            fg=COLORS["info"],
            font=ui_font(10, "bold"),
            anchor="w",
            justify="left",
            padx=12,
            pady=8,
            wraplength=980,
        )
        self.model_banner_label.grid(row=1, column=0, sticky="ew", pady=(0, 10))

        top = ttf.Frame(tab)
        top.grid(row=2, column=0, sticky="ew")
        top.columnconfigure(0, weight=1)
        top.columnconfigure(1, weight=1)

        # ---- metrics card ---------------------------------------------------
        metrics_card = ttf.Frame(top, style="Card.TFrame", padding=12)
        metrics_card.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        metrics_card.columnconfigure(0, weight=1)
        ttf.Label(metrics_card, text="Model & evaluation metrics", style="CardTitle.TLabel").grid(
            row=0, column=0, sticky="w", pady=(0, 8)
        )
        self.vocab_var = tk.StringVar(value="â€”")
        self.ann_context_var = tk.StringVar(value="â€”")
        self.ann_epochs_var = tk.StringVar(value="â€”")
        self.ann_params_var = tk.StringVar(value="â€”")
        self.ann_train_loss_var = tk.StringVar(value="â€”")
        self.ann_val_loss_var = tk.StringVar(value="â€”")
        self.ann_perplexity_var = tk.StringVar(value="â€”")
        self.ann_best_var = tk.StringVar(value="â€”")
        self.ann_top1_var = tk.StringVar(value="â€”")
        self.ann_top3_var = tk.StringVar(value="â€”")
        self.ann_arch_var = tk.StringVar(value="â€”")
        self.ann_files_var = tk.StringVar(value="No weights file loaded.")

        self._metric_vars: dict[str, tk.StringVar] = {}

        def add_tile(parent: ttf.Frame, row: int, col: int, label: str, var: tk.StringVar, **grid_kw: Any) -> None:
            tile = ttf.Frame(parent, style="Tint.TFrame", padding=(9, 6))
            grid_options: dict[str, Any] = {"sticky": "ew", "padx": 3, "pady": 3}
            grid_options.update(grid_kw)
            tile.grid(row=row, column=col, **grid_options)
            ttf.Label(tile, text=label, style="TileMuted.TLabel").pack(anchor="w")
            ttf.Label(tile, textvariable=var, style="TileValue.TLabel", wraplength=150, justify="left").pack(anchor="w")

        metrics_card.columnconfigure(0, weight=1)
        tile_grid = ttf.Frame(metrics_card, style="Surface.TFrame")
        tile_grid.grid(row=1, column=0, sticky="ew")
        for col in range(4):
            tile_grid.columnconfigure(col, weight=1)
        add_tile(tile_grid, 0, 0, "Vocabulary size", self.vocab_var)
        add_tile(tile_grid, 0, 1, "Context length", self.ann_context_var)
        add_tile(tile_grid, 0, 2, "Epochs completed", self.ann_epochs_var)
        add_tile(tile_grid, 0, 3, "Parameters", self.ann_params_var)
        add_tile(tile_grid, 1, 0, "Training loss", self.ann_train_loss_var)
        add_tile(tile_grid, 1, 1, "Validation loss", self.ann_val_loss_var)
        add_tile(tile_grid, 1, 2, "Perplexity", self.ann_perplexity_var)
        add_tile(tile_grid, 1, 3, "Best val loss", self.ann_best_var)
        add_tile(tile_grid, 2, 0, "Top-1 accuracy", self.ann_top1_var)
        add_tile(tile_grid, 2, 1, "Top-3 accuracy", self.ann_top3_var)
        add_tile(tile_grid, 2, 2, "Architecture", self.ann_arch_var, columnspan=2, sticky="ew")
        files_label = ttf.Label(
            metrics_card, textvariable=self.ann_files_var, style="CardMuted.TLabel", wraplength=480, justify="left"
        )
        files_label.grid(row=2, column=0, sticky="ew", pady=(7, 0))

        weights_actions = ttf.Frame(metrics_card, style="Surface.TFrame")
        weights_actions.grid(row=3, column=0, sticky="ew", pady=(8, 0))
        self.export_weights_button = ttf.Button(
            weights_actions, text="Export Weights (.txt)â€¦", style="Tool.TButton", command=self._on_export_weights_clicked
        )
        self.export_weights_button.grid(row=0, column=0, padx=(0, 6))
        self.import_weights_button = ttf.Button(
            weights_actions, text="Import Weights (.txt)â€¦", style="Tool.TButton", command=self._on_import_weights_clicked
        )
        self.import_weights_button.grid(row=0, column=1, padx=(0, 6))
        self.open_models_button = ttf.Button(
            weights_actions, text="Open Model Folder", style="Tool.TButton", command=self._on_open_models_folder_clicked
        )
        self.open_models_button.grid(row=0, column=2)

        # ---- training controls card ----------------------------------------
        train_card = ttf.Frame(top, style="Card.TFrame", padding=12)
        train_card.grid(row=0, column=1, sticky="nsew")
        train_card.columnconfigure(0, weight=1)
        ttf.Label(train_card, text="Train / re-train the ANN", style="CardTitle.TLabel").grid(
            row=0, column=0, sticky="w", pady=(0, 6)
        )

        ttf.Label(train_card, text="Training corpus", style="CardSection.TLabel").grid(row=1, column=0, sticky="w")
        self.corpus_path_var = tk.StringVar(value="Bundled default corpus")
        self.corpus_path_label = ttf.Label(
            train_card, textvariable=self.corpus_path_var, style="CardMuted.TLabel", wraplength=400, justify="left"
        )
        self.corpus_path_label.grid(row=2, column=0, sticky="ew", pady=(1, 4))
        self.import_button = ttf.Button(
            train_card, text="Import Training Textâ€¦", style="Tool.TButton", command=self._on_import_clicked
        )
        self.import_button.grid(row=3, column=0, sticky="w", pady=(0, 8))

        self.epochs_override_var = tk.StringVar(value="")
        self.default_epochs_var = tk.StringVar(value="Leave blank to use the configured default (20 epochs).")
        epochs_row = ttf.Frame(train_card, style="Surface.TFrame")
        epochs_row.grid(row=4, column=0, sticky="ew")
        ttf.Label(epochs_row, text="Epochs override", style="CardSection.TLabel").grid(row=0, column=0, sticky="w")
        self.epochs_entry = ttf.Entry(epochs_row, textvariable=self.epochs_override_var, width=7)
        self.epochs_entry.grid(row=0, column=1, padx=(8, 0), sticky="w")
        ttf.Label(
            train_card, textvariable=self.default_epochs_var, style="CardMuted.TLabel", wraplength=400, justify="left"
        ).grid(row=5, column=0, sticky="ew", pady=(2, 7))

        self.online_training_var = tk.BooleanVar(value=self.online_training_enabled)
        self.online_training_check = ttf.Checkbutton(
            train_card,
            text="Train on typed words at runtime",
            variable=self.online_training_var,
            command=self._on_online_training_toggled,
        )
        self.online_training_check.grid(row=6, column=0, sticky="w", pady=(0, 6))

        train_actions = ttf.Frame(train_card, style="Surface.TFrame")
        train_actions.grid(row=7, column=0, sticky="ew", pady=(0, 8))
        self.train_button = ttf.Button(
            train_actions, text="Train Model", style="Accent.TButton", command=self._on_train_clicked
        )
        self.train_button.grid(row=0, column=0, padx=(0, 6))
        self.stop_button = ttf.Button(
            train_actions, text="Stop Training", style="Danger.TButton", command=self._on_stop_clicked, state="normal"
        )
        self.stop_button.grid(row=0, column=1)
        self.fresh_model_button = ttf.Button(
            train_actions,
            text="Start Fresh Personal Model",
            style="Tool.TButton",
            command=self._on_start_fresh_model_clicked,
        )
        self.fresh_model_button.grid(row=0, column=2, padx=(6, 0))

        self.training_progress = ttf.Progressbar(
            train_card, orient="horizontal", mode="determinate", maximum=100.0, value=0.0
        )
        self.training_progress.grid(row=8, column=0, sticky="ew")
        self.progress_text_var = tk.StringVar(value="Idle")
        self.progress_text_label = ttf.Label(
            train_card, textvariable=self.progress_text_var, style="CardMuted.TLabel", wraplength=400, justify="left"
        )
        self.progress_text_label.grid(row=9, column=0, sticky="w", pady=(2, 4))

        self.training_status_var = tk.StringVar(value="Runtime learning active while typing.")
        self.training_status_label = tk.Label(
            train_card,
            textvariable=self.training_status_var,
            bg=COLORS["surface"],
            fg=COLORS["text_muted"],
            font=ui_font(9),
            anchor="w",
            justify="left",
            wraplength=400,
        )
        self.training_status_label.grid(row=10, column=0, sticky="ew")

        # ---- epoch log card -------------------------------------------------
        log_card = ttf.Frame(tab, style="Card.TFrame", padding=10)
        log_card.grid(row=3, column=0, sticky="nsew", pady=(10, 0))
        log_card.columnconfigure(0, weight=1)
        log_card.rowconfigure(1, weight=1)
        log_header = ttf.Frame(log_card, style="Surface.TFrame")
        log_header.grid(row=0, column=0, sticky="ew", pady=(0, 4))
        log_header.columnconfigure(0, weight=1)
        ttf.Label(log_header, text="Epoch log", style="CardSection.TLabel").grid(row=0, column=0, sticky="w")
        ttf.Label(
            log_header,
            text="Per-epoch training / validation loss and accuracy. Messages are never logged.",
            style="CardMuted.TLabel",
        ).grid(row=0, column=1, sticky="e")
        log_frame = ttf.Frame(log_card, style="Surface.TFrame")
        log_frame.grid(row=1, column=0, sticky="nsew")
        log_frame.columnconfigure(0, weight=1)
        log_frame.rowconfigure(0, weight=1)
        self.training_log = tk.Text(log_frame, height=6, wrap="none", state="disabled", takefocus=False)
        style_text_widget(self.training_log, mono=True, size=9, readonly=True)
        self.training_log.grid(row=0, column=0, sticky="nsew")
        log_vsb = ttf.Scrollbar(log_frame, orient="vertical", command=self.training_log.yview)
        log_vsb.grid(row=0, column=1, sticky="ns")
        log_hsb = ttf.Scrollbar(log_frame, orient="horizontal", command=self.training_log.xview)
        log_hsb.grid(row=1, column=0, sticky="ew")
        self.training_log.configure(yscrollcommand=log_vsb.set, xscrollcommand=log_hsb.set)

        tab.bind("<Configure>", self._on_ann_tab_configure)

    def _on_ann_tab_configure(self, event: tk.Event) -> None:
        width = max(int(getattr(event, "width", 0)), 600)
        try:
            self.model_banner_label.configure(wraplength=max(300, width - 24))
        except tk.TclError:
            pass

    # ----------------------------------------------------- ANN helpers
    def _default_corpus_path(self) -> Path | None:
        service = self.model_service
        if service is not None:
            try:
                default_fn = getattr(service, "default_corpus_path", None)
                if callable(default_fn):
                    return Path(default_fn())
            except Exception:  # noqa: BLE001
                self.log.exception("Could not resolve default corpus path")
        fallback = self.paths.bundled_data_dir / "corpus.txt"
        return fallback

    def _update_corpus_display(self) -> None:
        if not hasattr(self, "corpus_path_var"):
            return
        if self.selected_corpus_path is not None:
            self.corpus_path_var.set(f"Imported copy: {self.selected_corpus_path}")
        else:
            default = self._default_corpus_path()
            self.corpus_path_var.set(f"Bundled default: {default}" if default is not None else "Bundled default corpus")

    def _append_training_log(self, text: str) -> None:
        widget = getattr(self, "training_log", None)
        if widget is None:
            return
        try:
            was_disabled = str(widget.cget("state")) == "disabled"
            if was_disabled:
                widget.configure(state="normal")
            widget.insert("end", str(text).rstrip("\n") + "\n")
            # Keep the widget light even after very long training runs.
            try:
                last_line = int(str(widget.index("end-1c")).split(".")[0])
                if last_line > 1400:
                    widget.delete("1.0", f"{last_line - 1000}.0")
            except (ValueError, tk.TclError):
                pass
            widget.see("end")
            if was_disabled:
                widget.configure(state="disabled")
        except tk.TclError:
            pass

    def _set_training_status(self, text: str, level: str = "info") -> None:
        self.training_status_var.set(str(text))
        colors = {
            "info": COLORS["text_muted"],
            "success": COLORS["success"],
            "warning": COLORS["warning"],
            "danger": COLORS["danger"],
            "error": COLORS["danger"],
        }
        try:
            self.training_status_label.configure(fg=colors.get(level, COLORS["text_muted"]))
        except tk.TclError:
            pass

    def _on_online_training_toggled(self) -> None:
        self.online_training_enabled = bool(self.online_training_var.get())
        self._set_training_controls(self.training_active)
        if self.online_training_enabled:
            self._set_training_status("Runtime learning active while typing.", "info")
        else:
            self._set_training_status("Runtime learning paused.", "warning")

    def _set_training_controls(self, running: bool) -> None:
        try:
            loaded = bool(getattr(self.model_service, "is_loaded", False))
            if running:
                self.train_button.configure(state="disabled", text="Trainingâ€¦")
                self.stop_button.configure(state="normal")
                self.import_button.configure(state="disabled")
                self.epochs_entry.configure(state="disabled")
                if hasattr(self, "fresh_model_button"):
                    self.fresh_model_button.configure(state="disabled")
                if hasattr(self, "online_training_check"):
                    self.online_training_check.configure(state="disabled")
            else:
                self.train_button.configure(state="normal", text="Re-train Model" if loaded else "Train Model")
                self.stop_button.configure(
                    state="normal" if (loaded and self.online_training_enabled) else "disabled"
                )
                self.import_button.configure(state="normal")
                self.epochs_entry.configure(state="normal")
                if hasattr(self, "fresh_model_button"):
                    self.fresh_model_button.configure(state="normal")
                if hasattr(self, "online_training_check"):
                    self.online_training_check.configure(state="normal")
        except (tk.TclError, AttributeError):
            pass

    def _format_acc(self, value: Any) -> str:
        number = _as_float(value)
        if number is None:
            return "â€”"
        return f"{number * 100:.1f}%"

    def _format_loss(self, value: Any) -> str:
        number = _as_float(value)
        return f"{number:.4f}" if number is not None else "â€”"

    def _format_int(self, value: Any) -> str:
        number = _as_int(value)
        return f"{number:,}" if number is not None else "â€”"

    def _model_context_length(self) -> int | None:
        service = self.model_service
        if service is None or not getattr(service, "is_loaded", False):
            return None
        metadata = getattr(service, "metadata", None)
        if not isinstance(metadata, Mapping):
            return None
        ctx = (
            _as_int(metadata.get("context_length"))
            or _as_int(_mapping_get(metadata, "config", "context_length"))
            or _as_int(_mapping_get(metadata, "training", "context_length"))
        )
        return ctx

    def refresh_model_view(self, force_load: bool = False) -> bool:
        """Refresh the ANN model banner, metric tiles, corpus label, and buttons."""
        service = self.model_service
        if service is None:
            self.model_status_var.set("Model service unavailable. Training and prediction are disabled.")
            self.model_banner_label.configure(bg=COLORS["danger_bg"], fg=COLORS["danger"])
            return False
        if force_load:
            try:
                service.load(top_k=self.settings.top_k)
            except Exception:  # noqa: BLE001
                self.log.exception("Reloading model after training failed")
        is_loaded = bool(getattr(service, "is_loaded", False))
        metadata = getattr(service, "metadata", None)
        if not isinstance(metadata, Mapping):
            metadata = {}
        error = getattr(service, "error", None)
        warning = getattr(service, "warning", None)
        weights_path = getattr(service, "weights_path", None)
        meta_path = getattr(service, "meta_path", None)

        vars_to_reset = [
            self.vocab_var,
            self.ann_context_var,
            self.ann_epochs_var,
            self.ann_params_var,
            self.ann_train_loss_var,
            self.ann_val_loss_var,
            self.ann_perplexity_var,
            self.ann_best_var,
            self.ann_top1_var,
            self.ann_top3_var,
            self.ann_arch_var,
        ]
        self.model_context_length: int | None = None

        if is_loaded:
            metrics = metadata.get("metrics") if isinstance(metadata.get("metrics"), Mapping) else {}
            history = metadata.get("history") if isinstance(metadata.get("history"), Mapping) else {}
            config_meta = metadata.get("config") if isinstance(metadata.get("config"), Mapping) else {}
            training_meta = metadata.get("training") if isinstance(metadata.get("training"), Mapping) else {}

            vocab_size = _as_int(metadata.get("vocab_size"))
            if vocab_size is None and isinstance(metadata.get("vocabulary"), list):
                vocab_size = len(metadata["vocabulary"])
            ctx = self._model_context_length()
            self.model_context_length = ctx

            epochs_completed = _as_int(metrics.get("epochs_completed"))
            configured_epochs = (
                _as_int(metrics.get("configured_epochs"))
                or _as_int(config_meta.get("epochs"))
                or _as_int(training_meta.get("epochs"))
            )

            train_loss = _as_float(metrics.get("final_train_loss"))
            if train_loss is None:
                train_loss = _as_float(metrics.get("training_loss"))
            if train_loss is None and isinstance(history.get("train_loss"), list) and history["train_loss"]:
                train_loss = _as_float(history["train_loss"][-1])

            val_loss = _as_float(metrics.get("final_validation_loss"))
            if val_loss is None:
                val_loss = _as_float(metrics.get("validation_loss"))
            if val_loss is None and isinstance(history.get("val_loss"), list) and history["val_loss"]:
                val_loss = _as_float(history["val_loss"][-1])

            top1 = _as_float(metrics.get("top1_accuracy"))
            if top1 is None and isinstance(history.get("val_top1_accuracy"), list) and history["val_top1_accuracy"]:
                top1 = _as_float(history["val_top1_accuracy"][-1])
            top3 = _as_float(metrics.get("top3_accuracy"))
            if top3 is None and isinstance(history.get("val_top3_accuracy"), list) and history["val_top3_accuracy"]:
                top3 = _as_float(history["val_top3_accuracy"][-1])

            best_val = _as_float(metrics.get("best_validation_loss"))
            best_epoch = _as_int(metrics.get("best_epoch"))
            ppl = _as_float(metrics.get("perplexity"))
            if ppl is None and val_loss is not None and val_loss < 50:
                try:
                    import math

                    ppl = math.exp(val_loss)
                except (OverflowError, ValueError):
                    ppl = None

            self.vocab_var.set(str(vocab_size) if vocab_size is not None else "â€”")
            self.ann_context_var.set(str(ctx) if ctx is not None else "â€”")
            if epochs_completed is not None and configured_epochs is not None:
                self.ann_epochs_var.set(f"{epochs_completed} / {configured_epochs}")
            elif epochs_completed is not None:
                self.ann_epochs_var.set(str(epochs_completed))
            elif configured_epochs is not None:
                self.ann_epochs_var.set(str(configured_epochs))
            else:
                self.ann_epochs_var.set("â€”")
            self.ann_params_var.set(self._format_int(metadata.get("parameter_count")))
            self.ann_train_loss_var.set(self._format_loss(train_loss))
            self.ann_val_loss_var.set(self._format_loss(val_loss))
            self.ann_perplexity_var.set(f"{ppl:.2f}" if ppl is not None else "â€”")
            if best_val is not None:
                best_text = f"{best_val:.4f}"
                if best_epoch is not None:
                    best_text += f" (ep {best_epoch})"
                self.ann_best_var.set(best_text)
            else:
                self.ann_best_var.set("â€”")
            self.ann_top1_var.set(self._format_acc(top1))
            self.ann_top3_var.set(self._format_acc(top3))

            emb = _as_int(metadata.get("embedding_dim")) or _as_int(config_meta.get("embedding_dim"))
            hidden = _as_int(metadata.get("hidden_dim")) or _as_int(config_meta.get("hidden_dim"))
            if emb is not None and hidden is not None and vocab_size is not None:
                self.ann_arch_var.set(f"{emb} emb –> {hidden} ReLU –> {vocab_size} softmax")
            elif metadata.get("architecture"):
                self.ann_arch_var.set(str(metadata.get("architecture")))
            else:
                self.ann_arch_var.set("â€”")

            version = metadata.get("model_version") or self.version
            files_bits: list[str] = [f"Model version: {version}"]
            if weights_path:
                files_bits.append(f"Weights: {weights_path}")
            if meta_path:
                files_bits.append(f"Metadata: {meta_path}")
            if metadata.get("weights_format"):
                fmt = str(metadata.get("weights_format"))
                fmt_label = "text (plain text)" if fmt == "text" else fmt
                files_bits.append(f"Format: {fmt_label}")
            self.ann_files_var.set(" Â· ".join(files_bits))

            if warning:
                self.model_banner_label.configure(bg=COLORS["warning_bg"], fg=COLORS["warning"])
                self.model_status_var.set(
                    f"Model loaded with a warning – version {version} – vocabulary {vocab_size or '—'} – "
                    f"context length {ctx if ctx is not None else '—'}. {warning}"
                )
            else:
                self.model_banner_label.configure(bg=COLORS["success_bg"], fg=COLORS["success"])
                self.model_status_var.set(
                    f"Model loaded – version {version} – vocabulary {vocab_size or '—'} – "
                    f"context length {ctx if ctx is not None else '—'} – ready for local prediction."
                )
            if not self._log_seeded:
                self._append_training_log(
                    "Loaded model metadata: "
                    + f"vocab {vocab_size or '—'}, context {ctx if ctx is not None else '—'}, "
                    + f"train loss {self._format_loss(train_loss)}, val loss {self._format_loss(val_loss)}, "
                    + f"top-1 {self._format_acc(top1)}, top-3 {self._format_acc(top3)}."
                )
                self._log_seeded = True
        else:
            for var in vars_to_reset:
                var.set("â€”")
            self.ann_files_var.set("No trained weights file is loaded.")
            if error:
                lowered = str(error).lower()
                missing = any(token in lowered for token in ("missing", "not found", "no trained", "no model", "does not exist"))
                if missing:
                    self.model_banner_label.configure(bg=COLORS["warning_bg"], fg=COLORS["warning"])
                    banner = f"No trained model is loaded yet: {error}"
                else:
                    self.model_banner_label.configure(bg=COLORS["danger_bg"], fg=COLORS["danger"])
                    banner = f"Model file problem: {error}"
                banner += " Click Train Model to train a fresh model from the local corpus shown in the training panel."
                self.model_status_var.set(banner)
            else:
                self.model_banner_label.configure(bg=COLORS["warning_bg"], fg=COLORS["warning"])
                self.model_status_var.set(
                    "No trained model is loaded yet. Click Train Model to train one from the local corpus – "
                    "the rest of the app remains usable."
                )
            if not self._log_seeded:
                self._append_training_log(
                    "No trained model loaded. Use Train Model to train the ANN from the bundled corpus; "
                    "missing or corrupt model files never crash the app."
                )
                self._log_seeded = True

        self._update_corpus_display()
        default_epochs = _as_int(_mapping_get(self.settings.model_config, "epochs")) or 20
        self.default_epochs_var.set(
            f"Leave blank to use the configured default ({default_epochs}); range 1–500."
        )

        if hasattr(self, "train_button"):
            self._set_training_controls(bool(self.training_active))
        if not self.training_active:
            if is_loaded:
                if self.last_training_result is None:
                    self._set_training_status(
                        "Model ready. Re-training overwrites the saved weights and metadata when a run completes.",
                        "info",
                    )
                    self.progress_text_var.set("Idle – using loaded model")
            else:
                if self.last_training_error is None:
                    self._set_training_status(
                        "No trained model yet – click Train Model to get started (local CPU training).",
                        "warning",
                    )
                    self.progress_text_var.set("Idle – no model loaded")
        return is_loaded

    # ---------------------------------------------------- training lifecycle
    def _parse_epochs_override(self) -> tuple[int | None, str | None]:
        raw = self.epochs_override_var.get().strip() if hasattr(self, "epochs_override_var") else ""
        if raw == "":
            return None, None
        try:
            value = int(raw)
        except (TypeError, ValueError):
            return None, "Epochs override must be a whole number between 1 and 500, or left blank."
        if not (1 <= value <= 500):
            return None, "Epochs override must be between 1 and 500, or left blank to use the default."
        return value, None

    def import_training_corpus(self, source_path: str | Path | None = None) -> Path | None:
        """Copy a user-selected plain-text corpus via ``model_service.import_corpus``."""
        if self.training_active:
            self.set_status("Stop the current training run before importing a new corpus.", "warning")
            return None
        source: Path | None
        if source_path is None:
            try:
                chosen = filedialog.askopenfilename(
                    parent=self,
                    title="Import Training Text",
                    filetypes=[("Text files", "*.txt"), ("All files", "*.*")],
                )
            except Exception:  # noqa: BLE001
                self.log.exception("File dialog failed")
                self.set_status("Could not open the file picker. See the local log for details.", "error")
                return None
            if not chosen:
                return None
            source = Path(chosen)
        else:
            source = Path(source_path)
        service = self.model_service
        if service is None:
            self.set_status("Model service unavailable; cannot import training text.", "error")
            return None
        try:
            destination = Path(service.import_corpus(source))
        except Exception as exc:  # noqa: BLE001
            self.log.exception("Corpus import failed")
            detail = str(exc).strip() or "The file could not be imported."
            if len(detail) > 300:
                detail = detail[:297] + "â€¦"
            self._set_training_status(f"Import failed: {detail}", "danger")
            self.set_status(f"Training text import failed: {detail}", "error")
            return None
        self.selected_corpus_path = destination
        self._update_corpus_display()
        self._append_training_log(f"Imported corpus copy: {destination}")
        self._set_training_status(
            f"Imported corpus copy ready: {destination}. Train Model will use this file.", "success"
        )
        self.set_status(f"Imported training text into the local user folder: {destination.name}", "success")
        return destination

    def _on_export_weights_clicked(self) -> None:
        service = self.model_service
        if service is None or not getattr(service, "is_loaded", False):
            self.set_status("No trained model is loaded to export.", "warning")
            return
        try:
            dest = filedialog.asksaveasfilename(
                parent=self,
                title="Export ANN Weights (.txt)",
                defaultextension=".txt",
                initialfile="model_weights.txt",
                filetypes=[("Plain-text weights", "*.txt"), ("All files", "*.*")],
            )
        except Exception:  # noqa: BLE001
            self.log.exception("Export weights dialog failed")
            self.set_status("Could not open the save dialog.", "error")
            return
        if not dest:
            return
        try:
            saved = service.export_weights(dest)
            self._append_training_log(f"Exported weights file: {saved}")
            self._set_training_status(f"Exported weights to {saved}.", "success")
            self.set_status(f"Exported model weights to {saved.name}.", "success")
        except Exception as exc:  # noqa: BLE001
            self.log.exception("Exporting weights failed")
            self._set_training_status(f"Export failed: {exc}", "danger")
            self.set_status("Could not export model weights. See the local log for details.", "error")

    def _on_import_weights_clicked(self) -> None:
        if self.training_active:
            self.set_status("Stop the current training run before importing weights.", "warning")
            return
        service = self.model_service
        if service is None:
            self.set_status("Model service unavailable.", "error")
            return
        try:
            weights_file = filedialog.askopenfilename(
                parent=self,
                title="Import ANN Weights (.txt)",
                filetypes=[("Plain-text weights", "*.txt"), ("NumPy archives", "*.npz"), ("All files", "*.*")],
            )
        except Exception:  # noqa: BLE001
            self.log.exception("Import weights dialog failed")
            self.set_status("Could not open the file picker.", "error")
            return
        if not weights_file:
            return
        wpath = Path(weights_file)
        sibling_meta = wpath.with_name("model_meta.json")
        meta_file: str | Path | None = sibling_meta if sibling_meta.is_file() else None
        if meta_file is None:
            try:
                chosen_meta = filedialog.askopenfilename(
                    parent=self,
                    title="Select Companion model_meta.json",
                    filetypes=[("JSON metadata", "*.json"), ("All files", "*.*")],
                )
            except Exception:  # noqa: BLE001
                chosen_meta = ""
            if not chosen_meta:
                self.set_status("Import cancelled: companion model_meta.json is required.", "warning")
                return
            meta_file = Path(chosen_meta)
        ok, msg = service.import_weights(wpath, meta_file)
        if ok:
            self.refresh_model_view(force_load=False)
            self.refresh_predictions()
            self._append_training_log(msg)
            self._set_training_status(msg, "success")
            self.set_status(msg, "success")
        else:
            self._set_training_status(msg, "danger")
            self.set_status(msg, "error")

    def _on_open_models_folder_clicked(self) -> None:
        target = self.paths.user_models_dir
        try:
            target.mkdir(parents=True, exist_ok=True)
            if os.name == "nt":
                os.startfile(str(target))  # type: ignore[attr-defined]
            elif sys.platform == "darwin":
                subprocess.Popen(["open", str(target)])
            else:
                subprocess.Popen(["xdg-open", str(target)])
            self.set_status(f"Opened model folder: {target}", "info")
        except Exception:  # noqa: BLE001
            self.log.exception("Could not open model folder")
            self.set_status(f"Model folder location: {target}", "info")

    def start_training(self, epochs: int | None = None, corpus_path: str | Path | None = None) -> bool:
        """Start an ANN training run in a background thread and poll its queue."""
        if self.training_active:
            self.set_status("Training is already running. Use Stop Training to cancel after the current epoch.", "info")
            return False
        service = self.model_service
        if service is None:
            self._set_training_status("Model service is unavailable; training cannot start.", "danger")
            self.set_status("Model service unavailable.", "error")
            return False

        # ---- validate epochs override --------------------------------------
        if epochs is None:
            epochs_value, error = self._parse_epochs_override()
            if error:
                self._set_training_status(error, "danger")
                self.set_status(error, "error")
                return False
        else:
            value = _as_int(epochs)
            if value is None or not (1 <= value <= 500):
                error = "Epochs override must be a whole number between 1 and 500."
                self._set_training_status(error, "danger")
                self.set_status(error, "error")
                return False
            epochs_value = value

        # ---- resolve corpus path -------------------------------------------
        if corpus_path is not None:
            corpus = Path(corpus_path)
        elif self.selected_corpus_path is not None:
            corpus = self.selected_corpus_path
        else:
            corpus = self._default_corpus_path()
        if corpus is not None and not corpus.exists():
            error = f"Training corpus file not found: {corpus}. Import a text file or restore the bundled data."
            self._set_training_status(error, "danger")
            self.set_status(error, "error")
            return False

        # ---- launch worker --------------------------------------------------
        self.training_active = True
        self.last_training_error = None
        stop_event = threading.Event()
        train_queue: queue.Queue = queue.Queue()
        self._stop_event = stop_event
        self._train_queue = train_queue
        self._set_training_controls(True)
        self.training_progress.configure(value=0.0)
        self.progress_text_var.set("Starting trainingâ€¦")
        self._set_training_status("Training is running in the background on the CPU; the interface stays responsive.", "info")
        configured = epochs_value if epochs_value is not None else (_as_int(_mapping_get(self.settings.model_config, "epochs")) or 20)
        corpus_label = str(corpus) if corpus is not None else "(service default corpus)"
        self._append_training_log(
            f"--- Training started {time.strftime('%H:%M:%S')} | corpus: {corpus_label} | epochs: {configured} ---"
        )
        self.set_status("Training the ANN in the backgroundâ€¦", "info")

        def progress_callback(payload: Any) -> None:
            # Called from the worker thread: only enqueue, never touch Tk.
            try:
                train_queue.put(("progress", dict(payload) if isinstance(payload, Mapping) else {"raw": payload}))
            except Exception:  # pragma: no cover - defensive
                pass

        def worker() -> None:
            try:
                result = service.train(
                    corpus_path=corpus,
                    epochs=epochs_value,
                    progress_callback=progress_callback,
                    should_stop=stop_event.is_set,
                    reload_on_finish=False,
                )
                train_queue.put(("done", result))
            except Exception as exc:  # noqa: BLE001 - report through queue, no Tk access
                self.log.exception("ANN training failed in worker thread")
                detail = str(exc).strip() or type(exc).__name__
                train_queue.put(("error", detail))

        thread = threading.Thread(target=worker, name="TypeBoardTrainWorker", daemon=True)
        self._train_thread = thread
        thread.start()
        self._schedule_train_poll()
        return True

    def _schedule_train_poll(self) -> None:
        if self._closing:
            return
        if self._train_poll_id is not None:
            try:
                self.after_cancel(self._train_poll_id)
            except tk.TclError:
                pass
        self._train_poll_id = self.after(self.TRAIN_POLL_MS, self._poll_training_queue)

    def _poll_training_queue(self) -> None:
        self._train_poll_id = None
        if self._closing:
            return
        active = self.training_active
        try:
            for _ in range(200):
                try:
                    kind, payload = self._train_queue.get_nowait()
                except queue.Empty:
                    break
                if kind == "progress":
                    self._handle_training_progress(payload)
                elif kind == "done":
                    self.training_active = False
                    self._finish_training(payload)
                    active = False
                    break
                elif kind == "error":
                    self.training_active = False
                    self._handle_training_error(str(payload))
                    active = False
                    break
        except Exception:  # noqa: BLE001
            self.log.exception("Polling the training queue failed")
            self.training_active = False
            self._handle_training_error("An unexpected interface error occurred while reading training progress.")
            active = False
        if self.training_active and not self._closing:
            self._schedule_train_poll()

    def _handle_training_progress(self, payload: Mapping[str, Any]) -> None:
        event = str(payload.get("event", "epoch"))
        if event == "done":
            return
        epoch = _as_int(payload.get("epoch")) or 0
        total = _as_int(payload.get("epochs")) or (_as_int(_mapping_get(self.settings.model_config, "epochs")) or 0)
        progress = _as_float(payload.get("progress"))
        if progress is None and total:
            progress = epoch / max(total, 1)
        pct = max(0.0, min(100.0, (progress or 0.0) * 100.0))
        try:
            self.training_progress.configure(value=pct)
        except tk.TclError:
            pass
        self.progress_text_var.set(f"Epoch {epoch} / {total} ({pct:.0f}%)" if total else f"Epoch {epoch} ({pct:.0f}%)"
)
        train_loss = _as_float(payload.get("train_loss"))
        val_loss = _as_float(payload.get("val_loss"))
        train_top1 = _as_float(payload.get("train_top1_accuracy"))
        val_top1 = _as_float(payload.get("val_top1_accuracy"))
        val_top3 = _as_float(payload.get("val_top3_accuracy"))
        line = (
            f"Epoch {epoch:02d}/{total if total else '?'} | "
            f"train loss {self._format_loss(train_loss)} | val loss {self._format_loss(val_loss)} | "
            f"train top-1 {self._format_acc(train_top1)} | val top-1 {self._format_acc(val_top1)} | "
            f"val top-3 {self._format_acc(val_top3)}"
        )
        self._append_training_log(line)
        self._set_training_status(
            f"Trainingâ€¦ epoch {epoch}/{total if total else '?'} | train loss {self._format_loss(train_loss)} | "
            f"val loss {self._format_loss(val_loss)} | val top-1 {self._format_acc(val_top1)}",
            "info",
        )

    def stop_training(self) -> None:
        """Stop batch or runtime training and export weights to model_weights.txt."""
        if self.training_active:
            self._stop_event.set()
            try:
                self.stop_button.configure(state="disabled")
            except tk.TclError:
                pass
            self._set_training_status("Stop requested – finishing the current epoch, then exporting weightsâ€¦", "warning")
            self.progress_text_var.set("Stopping after the current epochâ€¦")
            self._append_training_log("Stop requested by user; training will end after the current epoch.")
            self.set_status("Stopping training after the current epochâ€¦", "warning")
            return

        service = self.model_service
        if service is None or not getattr(service, "is_loaded", False):
            self.set_status("No active model is loaded to stop or export.", "info")
            return

        self.online_training_enabled = False
        if hasattr(self, "online_training_var"):
            self.online_training_var.set(False)
        try:
            saved_paths = service.save_active_weights(include_bundled_models=True)
            joined = " ; ".join(str(p) for p in saved_paths)
            self._append_training_log(
                f"Runtime training stopped ({service.online_updates} word update(s)). Exported weights: {joined}"
            )
            self._set_training_status(f"Training stopped. Weights exported to {saved_paths[-1]}.", "success")
            self.progress_text_var.set("Stopped – weights exported to model_weights.txt")
            self.set_status(f"Runtime training stopped; weights exported to {saved_paths[-1]}.", "success")
            self.refresh_model_view(force_load=False)
        except Exception as exc:  # noqa: BLE001
            self.log.exception("Failed to export weights when stopping runtime training")
            self._set_training_status(f"Could not export weights: {exc}", "danger")
            self.set_status("Failed to export weights. See local log for details.", "error")
        finally:
            self._set_training_controls(False)

    def _finish_training(self, result: Any) -> None:
        self.last_training_result = result
        self._set_training_controls(False)
        config = getattr(result, "config", None)
        metrics = getattr(result, "metrics", None)
        if not isinstance(metrics, Mapping):
            metrics = {}
        epochs_completed = _as_int(metrics.get("epochs_completed"))
        configured_epochs = _as_int(metrics.get("configured_epochs")) or _as_int(getattr(config, "epochs", None))
        stopped_early = (
            epochs_completed is not None and configured_epochs is not None and epochs_completed < configured_epochs
        )
        val_loss = _as_float(metrics.get("final_validation_loss"))
        train_loss = _as_float(metrics.get("final_train_loss"))
        top1 = _as_float(metrics.get("top1_accuracy"))
        top3 = _as_float(metrics.get("top3_accuracy"))
        duration = _as_float(metrics.get("duration_seconds"))
        paths = [str(p) for p in (getattr(result, "model_paths", None) or [])]

        try:
            current_progress = float(self.training_progress["value"])
            self.training_progress.configure(value=100.0 if not stopped_early else max(current_progress, 0.0))
        except (tk.TclError, TypeError, ValueError):
            pass
        if stopped_early:
            self.progress_text_var.set(
                f"Stopped after epoch {epochs_completed} / {configured_epochs}; partial model saved."
            )
            summary = (
                f"Training stopped early after {epochs_completed} of {configured_epochs} epochs. "
                f"Val loss {self._format_loss(val_loss)} – val top-1 {self._format_acc(top1)} – "
                f"val top-3 {self._format_acc(top3)}."
            )
            level = "warning"
        else:
            completed = epochs_completed if epochs_completed is not None else configured_epochs
            self.progress_text_var.set(f"Training complete – {completed if completed is not None else '?'} epochs")
            summary = (
                f"Training complete. Train loss {self._format_loss(train_loss)} – val loss {self._format_loss(val_loss)} – "
                f"val top-1 {self._format_acc(top1)} – val top-3 {self._format_acc(top3)}."
            )
            level = "success"

        self._append_training_log(
            f"Training finished after {epochs_completed if epochs_completed is not None else '?'} epoch(s)"
            + (f" in {duration:.1f}s" if duration is not None else "")
            + f" | final train loss {self._format_loss(train_loss)} | final val loss {self._format_loss(val_loss)} | "
            + f"val top-1 {self._format_acc(top1)} | val top-3 {self._format_acc(top3)}"
        )
        if paths:
            self._append_training_log("Saved model artifacts: " + " ; ".join(paths))

        # Reload the saved model and refresh all dependent views.
        try:
            self.refresh_model_view(force_load=True)
            if stopped_early and self.model_service is not None and getattr(self.model_service, "is_loaded", False):
                saved_paths = self.model_service.save_active_weights(include_bundled_models=True)
                self._append_training_log(
                    "Exported stopped-training weights: " + " ; ".join(str(p) for p in saved_paths)
                )
        except Exception:  # noqa: BLE001
            self.log.exception("Refreshing model view after training failed")
        self.refresh_predictions()
        loaded = bool(getattr(self.model_service, "is_loaded", False))
        if not loaded:
            load_error = getattr(self.model_service, "error", None) or "the saved model could not be reloaded"
            summary += f" However, reloading the saved model failed: {load_error}"
            level = "danger"
        self._set_training_status(summary, level)
        self.set_status(summary, "warning" if level == "warning" else ("error" if level == "danger" else "success"))

    def _handle_training_error(self, detail: str) -> None:
        self.last_training_error = detail
        self._set_training_controls(False)
        friendly = detail.strip() or "Unknown training error"
        if len(friendly) > 320:
            friendly = friendly[:317] + "â€¦"
        self.progress_text_var.set("Training failed – see message below")
        self._set_training_status(f"Training failed: {friendly}", "danger")
        self._append_training_log(f"ERROR: {friendly}")
        self.set_status("Training failed – see the ANN Training tab and local log for details.", "error")
        try:
            self.refresh_model_view(force_load=False)
        except Exception:  # noqa: BLE001
            self.log.exception("Refreshing model view after training error failed")

    def _on_train_clicked(self) -> None:
        self.start_training()

    def _on_stop_clicked(self) -> None:
        self.stop_training()

    def _on_start_fresh_model_clicked(self) -> None:
        self.start_fresh_personal_model()

    def start_fresh_personal_model(self) -> bool:
        """Replace the model with an empty one that learns from this user's typing."""
        if self.training_active:
            self.set_status("Stop the current training run before starting a fresh model.", "warning")
            return False
        if not messagebox.askyesno(
            "Start Fresh Personal Model",
            "This replaces the current next-word model with an empty model.\n\n"
            "Its vocabulary starts empty and grows with the words you type, so it learns "
            "your own patterns. You can re-train from the corpus afterwards if you want "
            "the full bundled model back.\n\n"
            "Continue?",
            parent=self,
        ):
            return False
        service = self.model_service
        if service is None:
            self.set_status("Model service unavailable.", "error")
            return False
        try:
            service.start_fresh_personal_model()
        except Exception as exc:  # noqa: BLE001 - never crash the UI
            self.log.exception("Starting a fresh personal model failed")
            self.set_status(f"Could not start a fresh model: {exc}", "error")
            return False
        self._online_trained_token_count = 0
        self.refresh_model_view(force_load=False)
        self.refresh_predictions()
        self._set_training_status(
            "Fresh personal model started with an empty vocabulary – it grows as you type.",
            "info",
        )
        self.set_status("Fresh personal model started. Vocabulary will grow as you type.", "success")
        return True

    def _on_import_clicked(self) -> None:
        self.import_training_corpus()

    # --------------------------------------------------------------- about tab
    def _build_about_tab(self) -> None:
        tab = self.tab_about
        tab.columnconfigure(0, weight=1)
        tab.rowconfigure(0, weight=1)

        # ---- About card -----------------------------------------------------
        about_card = ttf.Frame(tab, style="Card.TFrame", padding=12)
        about_card.grid(row=0, column=0, sticky="nsew")
        about_card.columnconfigure(0, weight=1)
        about_card.rowconfigure(1, weight=1)
        ttf.Label(about_card, text="About TypeBoard", style="CardTitle.TLabel").grid(
            row=0, column=0, sticky="w", pady=(0, 6)
        )
        about_frame = ttf.Frame(about_card, style="Surface.TFrame")
        about_frame.grid(row=1, column=0, sticky="nsew")
        about_frame.columnconfigure(0, weight=1)
        about_frame.rowconfigure(0, weight=1)
        self.about_text = tk.Text(about_frame, wrap="word", state="disabled", takefocus=False)
        style_text_widget(self.about_text, size=10, readonly=True)
        self.about_text.grid(row=0, column=0, sticky="nsew")
        about_vsb = ttf.Scrollbar(about_frame, orient="vertical", command=self.about_text.yview)
        about_vsb.grid(row=0, column=1, sticky="ns")
        self.about_text.configure(yscrollcommand=about_vsb.set)

    def _build_about_text(self) -> str:
        paths = self.paths
        service = self.model_service
        active_weights = getattr(service, "weights_path", None) if service is not None else None
        active_meta = getattr(service, "meta_path", None) if service is not None else None
        model_weights = active_weights or (paths.user_models_dir / "model_weights.txt")
        model_meta = active_meta or (paths.user_models_dir / "model_meta.json")
        return (
            f"{APP_NAME} v{self.version} – Offline Educational Prototype\n"
            "============================================================\n\n"

            "TypeBoard is a desktop keyboard simulator demonstrating two different AI approaches:\n"
            "  – Next-word prediction: a feed-forward Artificial Neural Network (ANN) implemented\n"
            "    from scratch with NumPy and trained on a local sentence corpus.\n"
            "  – Abusive-language detection: a Knowledge-Based Expert System (KBES) driven by a\n"
            "    human-editable JSON knowledge base with facts, IF–THEN rules, priorities,\n"
            "    explanations, and a real knowledge graph drawn on a Tkinter Canvas.\n\n"

            "PRIVACY & OFFLINE USE\n"
            "----------------------\n"
            "  – All text processing happens locally on this computer.\n"
            "  – No network requests, cloud inference, accounts, API keys, or telemetry.\n"
            "  – Message content is never logged. Only technical events are written to the\n"
            "    local log file listed below.\n"
            "  – 'Send / Accept Message' is a local simulation; no real message leaves the app.\n\n"

            "LIMITATIONS\n"
            "-----------\n"
            "  – Educational prototype only – not production-grade moderation or prediction.\n"
            "  – Lexicon/rule-based detection cannot understand sarcasm, quotation, reclaimed\n"
            "    language, context, or all multilingual text.\n"
            "  – Predictions are only as broad as the training corpus. The bundled starter\n"
            "    corpus is small and intentionally modest.\n"
            "  – Context length changes require retraining the ANN before they take effect.\n\n"

            "EDITING LOCAL DATA SAFELY\n"
            "-------------------------\n"
            f"  – User knowledge base (UTF-8 JSON):\n      {paths.user_knowledge_base}\n"
            "      Back up the file, edit it with a UTF-8 plain-text editor, and keep valid JSON.\n"
            "      Then use 'Reload Knowledge Base' in Expert System / Rules. Malformed JSON\n"
            "      shows a validation error, keeps the previous working rules, and never crashes.\n"
            "      'Restore Defaults' copies the bundled read-only JSON back into your user folder.\n"
            f"  – Bundled read-only defaults: {paths.bundled_data_dir}\n"
            f"  – User training corpus copy: {paths.user_corpus_file}\n"
            f"  – Imported corpora folder: {paths.user_corpus_dir}\n"
            f"  – User dictionary copy: {paths.user_dictionary_file}\n"
            f"  – User settings: {paths.settings_file}\n"
            f"  – Trained ANN model: {model_weights}\n      and metadata {model_meta}\n"
            "      Both files are written together and may be copied as a pair to transport the model.\n"
            f"  – Local log file (technical events only): {paths.log_file}\n\n"

            "RULES OF THE MODERATION SIMULATION\n"
            "----------------------------------\n"
            "  – ALLOW: no configured abusive term was detected; the message can be sent.\n"
            "  – WARN: lower-severity abuse was detected; edit the text or send with a warning.\n"
            "  – BLOCK: high-severity abuse was detected; the message is never accepted or sent.\n"
            "  – Editing and deleting your own text is always allowed in the composition area.\n"
        )

    def refresh_about_view(self) -> None:
        try:
            self._set_readonly_text(self.about_text, self._build_about_text())
        except Exception:  # noqa: BLE001
            self.log.exception("Refreshing about view failed")

    # ------------------------------------------------------------- shutdown
    def on_close(self) -> None:
        """Stop background work cleanly and close the window."""
        if self._closing:
            return
        self._closing = True
        try:
            if self.training_active:
                self._stop_event.set()
        except Exception:  # noqa: BLE001
            pass
        for attr in ("_prediction_after_id", "_train_poll_id"):
            after_id = getattr(self, attr, None)
            if after_id is not None:
                try:
                    self.after_cancel(after_id)
                except Exception:  # noqa: BLE001
                    pass
                setattr(self, attr, None)
        # Persist any runtime-learning updates made since the last save.
        try:
            if not self.training_active and getattr(self.model_service, "online_updates", 0) > 0:
                self._save_weights_after_typing_cycle()
        except Exception:  # noqa: BLE001 - closing must never fail
            pass
        try:
            self.destroy()
        except Exception:  # noqa: BLE001
            pass

    def _set_readonly_text(self, widget: tk.Text, text: str) -> None:
        """Safely replace the contents of a read-only Text widget."""
        was_disabled = str(widget.cget("state")) == "disabled"
        if was_disabled:
            widget.configure(state="normal")
        widget.delete("1.0", "end")
        widget.insert("1.0", str(text))
        if was_disabled:
            widget.configure(state="disabled")


def _run_app() -> int:
    """Create and run the application; returns a process exit code."""
    app = TypeBoardApp()
    app.mainloop()
    return 0