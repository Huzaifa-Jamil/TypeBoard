"""Next-word suggestion panel widget for TypeBoard."""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk
from typing import Any, Callable, Iterable, Sequence

from app.theme import COLORS

__all__ = ["PredictionPanel"]

SelectCallback = Callable[[str], None]


def _extract(item: Any) -> tuple[str, float | None]:
    """Return ``(word, probability)`` from a Prediction, dict, tuple, or str."""
    if item is None:
        return "", None
    if isinstance(item, str):
        return item, None
    word = getattr(item, "word", None)
    probability = getattr(item, "probability", None)
    if word is not None:
        try:
            prob = float(probability) if probability is not None else None
        except (TypeError, ValueError):
            prob = None
        return str(word), prob
    if isinstance(item, dict):
        word = item.get("word") or item.get("token") or item.get("text") or ""
        prob_raw = item.get("probability", item.get("prob", item.get("score")))
        try:
            prob = float(prob_raw) if prob_raw is not None else None
        except (TypeError, ValueError):
            prob = None
        return str(word), prob
    if isinstance(item, (tuple, list)) and item:
        word = str(item[0])
        prob = None
        if len(item) > 1:
            try:
                prob = float(item[1])
            except (TypeError, ValueError):
                prob = None
        return word, prob
    return str(item), None


def _format_probability(probability: float | None) -> str:
    if probability is None:
        return ""
    try:
        value = float(probability)
    except (TypeError, ValueError):
        return ""
    if value != value:  # NaN
        return ""
    if value < 0:
        return ""
    # Probabilities are 0..1; tolerate already-percentage values gracefully.
    percent = value * 100.0 if value <= 1.0001 else value
    if percent >= 10:
        return f"{percent:.0f}%"
    if percent >= 1:
        return f"{percent:.1f}%"
    return f"{percent:.2f}%"


class PredictionPanel(ttk.Frame):
    """Card showing clickable next-word suggestions with probabilities."""

    def __init__(
        self,
        parent: tk.Misc,
        on_select: SelectCallback | None = None,
        *,
        max_slots: int = 10,
        **kwargs: Any,
    ) -> None:
        kwargs.setdefault("style", "Card.TFrame")
        kwargs.setdefault("padding", 12)
        super().__init__(parent, **kwargs)
        self.on_select = on_select
        self.max_slots = max(1, int(max_slots))
        self._predictions: list[tuple[str, float | None]] = []
        self.buttons: list[ttk.Button] = []
        self._rows: list[tk.Frame] = []

        self.columnconfigure(0, weight=1)

        header = ttk.Frame(self, style="Surface.TFrame")
        header.grid(row=0, column=0, sticky="ew")
        header.columnconfigure(0, weight=1)
        ttk.Label(header, text="Next-word predictions", style="CardTitle.TLabel").grid(
            row=0, column=0, sticky="w"
        )
        self.count_var = tk.StringVar(value="")
        self.count_label = ttk.Label(header, textvariable=self.count_var, style="CardMuted.TLabel")
        self.count_label.grid(row=0, column=1, sticky="e")

        self.status_var = tk.StringVar(value="Waiting for text…")

        self.container = ttk.Frame(self, style="Surface.TFrame")
        self.container.grid(row=1, column=0, sticky="ew", pady=(6, 0))
        self.container.columnconfigure(0, weight=1)

        self._loading_label = ttk.Label(
            self.container,
            text="Start typing to see suggestions.",
            style="CardMuted.TLabel",
            wraplength=330,
            justify="left",
        )
        self._loading_label.grid(row=0, column=0, sticky="w", pady=(2, 2))
        self.bind("<Configure>", self._on_configure)

    # ---------------------------------------------------------------- helpers
    @property
    def suggestions(self) -> list[str]:
        return [word for word, _prob in self._predictions]

    @property
    def predictions(self) -> list[tuple[str, float | None]]:
        return list(self._predictions)

    def _on_configure(self, event: tk.Event) -> None:
        width = max(int(getattr(event, "width", 0)), 220)
        wrap = max(140, width - 28)
        self._loading_label.configure(wraplength=wrap)
        for row in self._rows:
            for child in row.winfo_children():
                try:
                    child.configure(wraplength=wrap)
                except tk.TclError:
                    pass

    def _clear_rows(self) -> None:
        for button in self.buttons:
            try:
                button.destroy()
            except tk.TclError:
                pass
        self.buttons.clear()
        for row in self._rows:
            try:
                row.destroy()
            except tk.TclError:
                pass
        self._rows.clear()

    def _show_placeholder(self, text: str) -> None:
        self._loading_label.configure(text=text)
        if not self._loading_label.winfo_ismapped():
            try:
                self._loading_label.grid(row=0, column=0, sticky="w", pady=(2, 2))
            except tk.TclError:
                pass

    # ------------------------------------------------------------------- API
    def set_message(self, text: str, kind: str = "info") -> None:
        """Show an explanatory status line (no suggestion buttons)."""
        self._clear_rows()
        self._predictions = []
        self.count_var.set("")
        self.status_var.set("")
        self._show_placeholder(text)

    def clear(self, message: str | None = None) -> None:
        """Clear suggestions and optionally show a message."""
        self._clear_rows()
        self._predictions = []
        self.count_var.set("")
        self.status_var.set("")
        self._show_placeholder(message or "Start typing to see suggestions.")

    def set_predictions(
        self,
        predictions: Iterable[Any] | None,
        *,
        context: str | None = None,
    ) -> None:
        """Display up to ``max_slots`` clickable suggestions."""
        self._clear_rows()
        items = [_extract(item) for item in (predictions or [])]
        items = [(word, prob) for word, prob in items if word]
        if len(items) > self.max_slots:
            items = items[: self.max_slots]
        self._predictions = list(items)

        if not items:
            self.count_var.set("")
            self.status_var.set("")
            self._show_placeholder("No suggestion available for this context. Keep typing.")
            return

        self._loading_label.grid_remove()
        self.count_var.set(f"Top {len(items)}")
        if context is not None:
            trimmed = " ".join(str(context).split())
            if len(trimmed) > 46:
                trimmed = "…" + trimmed[-45:]
            self.status_var.set(f"After: {trimmed}" if trimmed else "Starting context")
        else:
            self.status_var.set("Click a suggestion to insert it at the cursor.")

        for index, (word, probability) in enumerate(items, start=1):
            label = f"{index}.  {word}"
            prob_text = _format_probability(probability)
            if prob_text:
                label += f"    {prob_text}"
            button = ttk.Button(
                self.container,
                text=label,
                style="Suggestion.TButton",
                command=lambda w=word: self._select(w),
            )
            button.grid(row=index, column=0, sticky="ew", pady=2)
            self.buttons.append(button)

    def _select(self, word: str) -> None:
        if self.on_select is not None:
            self.on_select(word)

    def select_index(self, index: int) -> None:
        """Programmatically activate suggestion ``index`` (0-based)."""
        if 0 <= index < len(self._predictions):
            self._select(self._predictions[index][0])

    def select_word(self, word: str) -> None:
        """Programmatically activate the suggestion matching ``word``."""
        normalized = word.strip().lower()
        for candidate, _prob in self._predictions:
            if candidate.lower() == normalized:
                self._select(candidate)
                return

    def invoke_button(self, index: int) -> None:
        """Invoke a rendered suggestion button (0-based) if present."""
        if 0 <= index < len(self.buttons):
            self.buttons[index].invoke()

    # Convenience alias
    def refresh(self, predictions: Iterable[Any] | None) -> None:
        self.set_predictions(predictions)
