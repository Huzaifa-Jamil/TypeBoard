"""Custom on-screen QWERTY keyboard widget for the TypeBoard Smart Keyboard tab."""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk
from typing import Callable

from app.theme import COLORS, ui_font

__all__ = ["KeyboardWidget"]

Callback = Callable[[str], None]


class KeyboardWidget(ttk.Frame):
    """A reusable on-screen QWERTY keyboard.

    The widget emits logical key names to ``on_key``:

    * single characters (``"a"``, ``"?"``) for printable keys, with shift
      applied to letters when active;
    * ``"SPACE"``, ``"BACKSPACE"`` and ``"ENTER"`` for editing keys.

    ``press(key)`` is public so tests or accessibility helpers can activate a
    key without synthesising mouse events.
    """

    LETTER_ROWS: tuple[tuple[str, ...], ...] = (
        ("q", "w", "e", "r", "t", "y", "u", "i", "o", "p"),
        ("a", "s", "d", "f", "g", "h", "j", "k", "l"),
        ("z", "x", "c", "v", "b", "n", "m"),
    )
    PUNCTUATION: tuple[str, ...] = ("!", "?", ".", ",", "'", "-", ":", ";", "@", "/")

    def __init__(
        self,
        parent: tk.Misc,
        on_key: Callback | None = None,
        *,
        show_hint: bool = True,
        **kwargs,
    ) -> None:
        kwargs.setdefault("style", "Surface.TFrame")
        super().__init__(parent, **kwargs)
        self.on_key = on_key
        self._shift = False
        self._letter_buttons: list[tuple[ttk.Button, str]] = []
        self.key_buttons: dict[str, ttk.Button] = {}
        self.shift_button: ttk.Button | None = None
        self.hint_label: ttk.Label | None = None

        self.columnconfigure(0, weight=1)
        self._build(show_hint=show_hint)

    # ------------------------------------------------------------------ build
    def _build(self, *, show_hint: bool) -> None:
        container = ttk.Frame(self, style="Surface.TFrame")
        container.grid(row=0, column=0, sticky="ew")
        for col in range(10):
            container.columnconfigure(col, weight=1, uniform="keycol")

        row_index = 0
        for row in self.LETTER_ROWS:
            row_frame = ttk.Frame(container, style="Surface.TFrame")
            row_frame.grid(row=row_index, column=0, columnspan=10, pady=(0, 5), sticky="ew")
            for col in range(len(row) + (2 if row_index == 2 else 0)):
                row_frame.columnconfigure(col, weight=1, uniform=f"row{row_index}")
            if row_index == 2:
                self.shift_button = ttk.Button(
                    row_frame,
                    text="Shift",
                    style="KeySpecial.TButton",
                    width=6,
                    takefocus=True,
                    command=self.toggle_shift,
                )
                self.shift_button.grid(row=0, column=0, padx=(0, 3), sticky="ew")
                offset = 1
            else:
                offset = 0

            for i, letter in enumerate(row):
                btn = ttk.Button(
                    row_frame,
                    text=letter,
                    style="Key.TButton",
                    width=3,
                    command=lambda k=letter: self.press(k),
                )
                btn.grid(row=0, column=offset + i, padx=2, sticky="ew")
                self._letter_buttons.append((btn, letter))
                self.key_buttons[letter] = btn
                self.key_buttons[letter.upper()] = btn

            if row_index == 2:
                back = ttk.Button(
                    row_frame,
                    text="Backspace",
                    style="KeySpecial.TButton",
                    width=9,
                    command=lambda: self.press("BACKSPACE"),
                )
                back.grid(row=0, column=offset + len(row) + 1, padx=(3, 0), sticky="ew")
                self.key_buttons["BACKSPACE"] = back
            row_index += 1

        # Punctuation, space, and enter row.
        bottom = ttk.Frame(container, style="Surface.TFrame")
        bottom.grid(row=row_index, column=0, columnspan=10, sticky="ew")
        for i, ch in enumerate(self.PUNCTUATION):
            bottom.columnconfigure(i, weight=0)
            btn = ttk.Button(
                bottom,
                text=ch,
                style="Key.TButton",
                width=3,
                command=lambda k=ch: self.press(k),
            )
            btn.grid(row=0, column=i, padx=2, sticky="ew")
            self.key_buttons[ch] = btn
        bottom.columnconfigure(len(self.PUNCTUATION), weight=1)

        space = ttk.Button(
            bottom,
            text="Space",
            style="KeySpecial.TButton",
            width=14,
            command=lambda: self.press("SPACE"),
        )
        space.grid(row=0, column=len(self.PUNCTUATION), padx=(6, 2), sticky="ew")
        self.key_buttons["SPACE"] = space

        enter = ttk.Button(
            bottom,
            text="Enter",
            style="KeySpecial.TButton",
            width=8,
            command=lambda: self.press("ENTER"),
        )
        enter.grid(row=0, column=len(self.PUNCTUATION) + 1, padx=(2, 0), sticky="ew")
        self.key_buttons["ENTER"] = enter

        if show_hint:
            self.hint_label = ttk.Label(
                self,
                text=(
                    "Click the keys or type directly in the message box. "
                    "Shift applies to the next letter; Ctrl+A/C/V/Z work in the text area."
                ),
                style="CardMuted.TLabel",
                wraplength=560,
                justify="left",
                font=ui_font(8),
            )
            self.hint_label.grid(row=1, column=0, sticky="w", pady=(6, 0))

    # ------------------------------------------------------------------ shift
    @property
    def shift_active(self) -> bool:
        return self._shift

    def toggle_shift(self) -> None:
        self.set_shift(not self._shift)

    def set_shift(self, active: bool) -> None:
        self._shift = bool(active)
        for btn, letter in self._letter_buttons:
            try:
                btn.configure(text=letter.upper() if self._shift else letter)
            except tk.TclError:
                pass
        if self.shift_button is not None:
            try:
                self.shift_button.configure(
                    style="KeyActive.TButton" if self._shift else "KeySpecial.TButton",
                    text="Shift ON" if self._shift else "Shift",
                )
            except tk.TclError:
                pass

    # ------------------------------------------------------------------ press
    def press(self, key: str) -> None:
        """Activate a logical key, calling ``on_key`` with the emitted token."""
        if key is None:
            return
        token = str(key)
        if token in ("Shift", "SHIFT"):
            self.toggle_shift()
            return
        if token in ("Backspace", "BACKSPACE"):
            emitted = "BACKSPACE"
        elif token in ("Space", "SPACE", " "):
            emitted = "SPACE"
        elif token in ("Enter", "ENTER", "\n"):
            emitted = "ENTER"
        elif len(token) == 1 and token.isalpha():
            emitted = token.upper() if self._shift else token.lower()
            if self._shift:
                self.set_shift(False)
        else:
            emitted = token
        if self.on_key is not None:
            self.on_key(emitted)

    # ----------------------------------------------------------------- button
    def button_for(self, key: str) -> ttk.Button | None:
        """Return the button associated with a logical key, if any."""
        return self.key_buttons.get(key)

    def invoke(self, key: str) -> None:
        """Alias for :meth:`press`."""
        self.press(key)
