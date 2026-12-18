"""Moderation-result feedback panel for the TypeBoard Smart Keyboard tab.

The panel never displays unredacted matched terms from a user message.  Any
expert-system explanation or reasoning trace that might echo a matched term is
passed through :func:`sanitize_result_text` before display.
"""

from __future__ import annotations

import re
import tkinter as tk
from tkinter import ttk
from typing import Any, Iterable, Sequence

from app.theme import COLORS, ui_font
from expert_system import ModerationResult, redact_term

__all__ = [
    "StatusPanel",
    "sanitize_result_text",
    "redacted_terms_text",
    "redacted_terms_for",
]

_LEVELS: dict[str, tuple[str, str]] = {
    "info": (COLORS["info_bg"], COLORS["info"]),
    "success": (COLORS["success_bg"], COLORS["success"]),
    "warning": (COLORS["warning_bg"], COLORS["warning"]),
    "danger": (COLORS["danger_bg"], COLORS["danger"]),
    "neutral": (COLORS["neutral_bg"], COLORS["neutral"]),
    "error": (COLORS["danger_bg"], COLORS["danger"]),
}

_DECISION_LEVEL = {"ALLOW": "success", "WARN": "warning", "BLOCK": "danger"}


def _terms_for(result: Any) -> list[str]:
    """Collect sensitive matched terms/variants from a result object."""
    terms: list[str] = []
    if result is None:
        return terms
    for attr in ("matched_terms", "matched_phrases"):
        values = getattr(result, attr, None) or []
        if isinstance(values, str):
            values = [values]
        for value in values:
            if isinstance(value, str) and value.strip():
                terms.append(value)
    matches = getattr(result, "matches", None) or []
    if isinstance(matches, list):
        for match in matches:
            if not isinstance(match, dict):
                continue
            for key in ("term", "normalized_term"):
                value = match.get(key)
                if isinstance(value, str) and value.strip():
                    terms.append(value)
    # Unique, longest first so phrases are masked before their component words.
    unique: dict[str, str] = {}
    for term in terms:
        unique.setdefault(term.casefold(), term)
    return sorted(unique.values(), key=len, reverse=True)


def sanitize_result_text(text: Any, result: Any) -> str:
    """Mask any matched terms that appear inside ``text`` (explanation/trace)."""
    if text is None:
        return ""
    output = str(text)
    if not output or result is None:
        return output
    for term in _terms_for(result):
        escaped = re.escape(term)
        # Use word boundaries only where the term itself starts/ends with a word
        # character so short terms do not corrupt unrelated words.
        prefix = r"(?<!\w)" if term[:1].isalnum() or term[:1] == "_" else ""
        suffix = r"(?!\w)" if term[-1:].isalnum() or term[-1:] == "_" else ""
        pattern = re.compile(prefix + escaped + suffix, re.IGNORECASE)
        output = pattern.sub(lambda _m, t=term: redact_term(t), output)
    return output


def redacted_terms_for(result: Any) -> list[str]:
    """Return safely redacted matched terms from a moderation result."""
    if result is None:
        return []
    redacted = getattr(result, "redacted_terms", None)
    if redacted:
        try:
            return [str(item) for item in redacted]
        except TypeError:
            pass
    return [redact_term(term) for term in (getattr(result, "matched_terms", None) or []) if isinstance(term, str)]


def redacted_terms_text(result: Any, *, separator: str = ", ") -> str:
    """Return a display string for the redacted matched terms."""
    redacted = redacted_terms_for(result)
    if not redacted:
        return "None (no configured term matched)"
    return separator.join(redacted)


class StatusPanel(ttk.Frame):
    """Card that shows the latest expert-system decision and feedback."""

    def __init__(self, parent: tk.Misc, **kwargs: Any) -> None:
        kwargs.setdefault("style", "Card.TFrame")
        kwargs.setdefault("padding", 12)
        super().__init__(parent, **kwargs)

        self.result: ModerationResult | None = None
        self.feedback_level = "info"
        self.last_reasoning_labels: list[str] = []

        self.feedback_var = tk.StringVar(value="No message checked yet.")
        self.placeholder_var = tk.StringVar(
            value="Type a message and choose Check Message to inspect the decision, rule, and reasoning path."
        )
        self.headline_var = tk.StringVar(value="")
        self.decision_var = tk.StringVar(value="—")
        self.category_var = tk.StringVar(value="—")
        self.severity_var = tk.StringVar(value="—")
        self.matched_var = tk.StringVar(value="—")
        self.rule_var = tk.StringVar(value="—")
        self.explanation_var = tk.StringVar(value="—")
        self.reasoning_var = tk.StringVar(value="—")

        self.columnconfigure(0, weight=1)

        # Header row: title.
        header = ttk.Frame(self, style="Surface.TFrame")
        header.grid(row=0, column=0, sticky="ew")
        header.columnconfigure(0, weight=1)
        ttk.Label(header, text="Moderation analysis", style="CardTitle.TLabel").grid(
            row=0, column=0, sticky="w"
        )

        # Placeholder shown until a result exists.
        self.placeholder_label = ttk.Label(
            self,
            textvariable=self.placeholder_var,
            style="CardMuted.TLabel",
            wraplength=340,
            justify="left",
        )
        self.placeholder_label.grid(row=1, column=0, sticky="ew", pady=(8, 0))

        # Details grid.
        self.details_frame = ttk.Frame(self, style="Surface.TFrame")
        self.details_frame.grid(row=1, column=0, sticky="nsew", pady=(8, 0))
        self.details_frame.columnconfigure(1, weight=1)
        self.headline_label = ttk.Label(
            self.details_frame,
            textvariable=self.headline_var,
            style="CardValue.TLabel",
            wraplength=310,
            justify="left",
        )
        self.headline_label.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(2, 6))

        fields = [
            ("Category", self.category_var),
            ("Severity", self.severity_var),
            ("Matched phrase", self.matched_var),
            ("Applied rule", self.rule_var),
            ("Explanation", self.explanation_var),
            ("Reasoning path", self.reasoning_var),
        ]
        self._value_labels: dict[str, ttk.Label] = {}
        self._field_labels: dict[str, ttk.Label] = {}
        for row, (name, var) in enumerate(fields, start=1):
            key = name.lower().replace(" ", "_")
            field_label = ttk.Label(
                self.details_frame,
                text=name,
                style="CardMuted.TLabel",
                anchor="nw",
                width=14,
            )
            field_label.grid(row=row, column=0, sticky="nw", padx=(0, 8), pady=(0, 5))
            value_style = "CardValue.TLabel" if name in ("Matched phrase", "Applied rule") else "Card.TLabel"
            value_label = ttk.Label(
                self.details_frame,
                textvariable=var,
                style=value_style,
                wraplength=250,
                justify="left",
                anchor="w",
            )
            value_label.grid(row=row, column=1, sticky="ew", pady=(0, 5))
            self._field_labels[key] = field_label
            self._value_labels[key] = value_label

        self._set_details_visible(False)
        self._set_feedback_colors("info")
        self.bind("<Configure>", self._on_configure)

    # ---------------------------------------------------------------- helpers
    def _set_details_visible(self, visible: bool) -> None:
        if visible:
            self.placeholder_label.grid_remove()
            self.details_frame.grid()
        else:
            self.details_frame.grid_remove()
            self.placeholder_label.grid()

    def _set_feedback_colors(self, level: str) -> None:
        if hasattr(self, "feedback_label"):
            bg, fg = _LEVELS.get(level, _LEVELS["info"])
            self.feedback_label.configure(bg=bg, fg=fg)

    def _set_badge(self, decision: str) -> None:
        if hasattr(self, "decision_badge"):
            bg, fg = _LEVELS.get(_DECISION_LEVEL.get(decision, "neutral"), _LEVELS["neutral"])
            self.decision_badge.configure(bg=bg, fg=fg)

    def _on_configure(self, event: tk.Event) -> None:
        width = max(int(getattr(event, "width", 0)), 240)
        wrap_full = max(180, width - 24)
        wrap_value = max(120, width - 150)
        if hasattr(self, "feedback_label"):
            self.feedback_label.configure(wraplength=wrap_full)
        self.placeholder_label.configure(wraplength=wrap_full)
        self.headline_label.configure(wraplength=wrap_full)
        for label in self._value_labels.values():
            label.configure(wraplength=wrap_value)

    # ------------------------------------------------------------------- API
    def set_feedback(self, text: str, level: str = "info") -> None:
        """Update the coloured action-feedback banner."""
        self.feedback_level = level if level in _LEVELS else "info"
        self.feedback_var.set(str(text))
        self._set_feedback_colors(self.feedback_level)

    def set_stale(self, stale: bool) -> None:
        """Show or hide a subtle indicator when text was edited after the last check."""
        if self.result is None:
            return
        if stale:
            current = self.feedback_var.get()
            note = "Text edited since last check — click Check Message to re-analyze."
            if note not in current:
                self.feedback_var.set(note)
                self._set_feedback_colors("warn")
        else:
            # Restored when set_result or clear is called.
            pass

    def clear(self, message: str | None = None, level: str = "info") -> None:
        """Return to the placeholder state (no result displayed)."""
        self.result = None
        self.last_reasoning_labels = []
        self.decision_var.set("—")
        self._set_badge("—")
        self.feedback_var.set(message or "No message checked yet.")
        self.placeholder_var.set(
            "Type a message and choose Check Message to inspect the decision, rule, and reasoning path."
        )
        if message:
            self._set_feedback_colors(level)
            self.feedback_level = level if level in _LEVELS else "info"
        else:
            self._set_feedback_colors("info")
            self.feedback_level = "info"
        self._set_details_visible(False)

    def _default_feedback(self, decision: str, action: str | None) -> tuple[str, str]:
        if action == "sent":
            if decision == "ALLOW":
                return "Accepted and sent as a benign message.", "success"
            if decision == "WARN":
                return "Sent with a warning — this message was not classified as benign.", "warning"
            return "Not sent — blocked messages are never accepted as safe.", "danger"
        if action == "checked":
            return "Checked with the expert system. Not sent yet.", "info"
        if decision == "ALLOW":
            return "No configured abuse detected. You can keep editing or send this message.", "success"
        if decision == "WARN":
            return "Review the warning, edit the text if you wish, or send with a warning.", "warning"
        return "Message blocked. Edit the text to remove abusive content before sending.", "danger"

    def _headline(self, decision: str) -> str:
        if decision == "ALLOW":
            return "Safe to send — no configured abusive term was detected."
        if decision == "WARN":
            return "Warning — lower-severity abuse was detected."
        if decision == "BLOCK":
            return "Blocked — high-severity abuse was detected."
        return f"Decision: {decision}"

    def show_result(
        self,
        result: Any,
        *,
        action: str | None = None,
        reasoning_labels: Sequence[str] | None = None,
        feedback: str | None = None,
        feedback_level: str | None = None,
    ) -> None:
        """Display ``result`` safely; explanation and trace are sanitized."""
        self.result = result
        decision = str(getattr(result, "decision", "ALLOW") or "ALLOW").upper()
        severity = getattr(result, "severity", 0)
        category = getattr(result, "category", None)
        category_label = str(getattr(result, "category_label", "") or "").strip()
        rule_id = getattr(result, "rule_id", None) or getattr(result, "primary_rule_id", None)
        rule_name = str(getattr(result, "rule_name", "") or "").strip()

        self.decision_var.set(decision)
        self._set_badge(decision)
        self.headline_var.set(self._headline(decision))

        if category:
            self.category_var.set(
                sanitize_result_text(f"{category_label} ({category})" if category_label else str(category), result)
            )
        else:
            self.category_var.set("None recognised")

        try:
            self.severity_var.set(f"{int(severity)} / 5")
        except (TypeError, ValueError):
            self.severity_var.set(str(severity or "—"))

        self.matched_var.set(sanitize_result_text(redacted_terms_text(result), result))

        if rule_id:
            label = f"{rule_id} — {rule_name}" if rule_name else str(rule_id)
            self.rule_var.set(sanitize_result_text(label, result))
        else:
            self.rule_var.set("No IF–THEN rule fired (default policy)")

        explanation = getattr(result, "explanation", "") or "No explanation was returned."
        self.explanation_var.set(sanitize_result_text(explanation, result))

        # Reasoning path: prefer human-readable labels from the service.
        labels: Iterable[str] | None = reasoning_labels
        if not labels:
            labels = getattr(result, "reasoning_trace", None) or getattr(result, "reasoning_path", None) or []
        clean_labels = [sanitize_result_text(str(item), result) for item in labels]
        self.last_reasoning_labels = clean_labels
        self.reasoning_var.set(" → ".join(clean_labels) if clean_labels else "(no reasoning path available)")

        if feedback is None:
            feedback, default_level = self._default_feedback(decision, action)
            level = feedback_level or default_level
        else:
            level = feedback_level or _DECISION_LEVEL.get(decision, "info")
        self.set_feedback(feedback, level)
        self._set_details_visible(True)

    def show_error(self, message: str) -> None:
        """Show an error message in place of a result."""
        self.clear(message)
        self.set_feedback(message, "danger")

    # Accessible aliases -----------------------------------------------------
    def show(self, result: Any, **kwargs: Any) -> None:
        self.show_result(result, **kwargs)

    def reset(self) -> None:
        self.clear()
