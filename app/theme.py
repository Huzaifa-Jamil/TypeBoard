"""Tkinter/ttk theming helpers for TypeBoard.

A restrained, high-contrast light theme using the built-in ``clam`` ttk theme
so the application looks cohesive on Windows, Linux, and macOS without any
third-party UI dependencies.
"""

from __future__ import annotations

import sys
import tkinter as tk
import tkinter.font as tkfont
from tkinter import ttk
from typing import Any

__all__ = [
    "COLORS",
    "configure_theme",
    "style_text_widget",
    "ui_font",
    "mono_font",
]

COLORS: dict[str, str] = {
    "bg": "#F3F5F9",
    "surface": "#FFFFFF",
    "surface_alt": "#F8FAFC",
    "surface_hover": "#EFF6FF",
    "border": "#D8DEE9",
    "border_strong": "#CBD5E1",
    "text": "#0F172A",
    "text_muted": "#5B6B82",
    "text_inverse": "#FFFFFF",
    "accent": "#2563EB",
    "accent_hover": "#1D4ED8",
    "accent_soft": "#DBEAFE",
    "accent_border": "#93C5FD",
    "success": "#166534",
    "success_bg": "#DCFCE7",
    "success_border": "#86EFAC",
    "warning": "#92400E",
    "warning_bg": "#FEF3C7",
    "warning_border": "#FCD34D",
    "danger": "#991B1B",
    "danger_bg": "#FEE2E2",
    "danger_border": "#FCA5A5",
    "info": "#075985",
    "info_bg": "#E0F2FE",
    "info_border": "#7DD3FC",
    "neutral": "#475569",
    "neutral_bg": "#E2E8F0",
    "teal": "#0F766E",
    "teal_hover": "#115E59",
    "selection": "#BFDBFE",
}

DEFAULT_UI_FAMILY = "Segoe UI" if sys.platform == "win32" else "TkDefaultFont"
DEFAULT_MONO_FAMILY = "Consolas" if sys.platform == "win32" else "TkFixedFont"

_UI_FAMILY = DEFAULT_UI_FAMILY
_MONO_FAMILY = DEFAULT_MONO_FAMILY


def _pick_family(root: tk.Misc, preferred: tuple[str, ...], fallback: str) -> str:
    try:
        available = set(tkfont.families(root))
    except tk.TclError:
        return fallback
    for name in preferred:
        if name in available:
            return name
    return fallback


def ui_font(size: int = 10, weight: str = "normal") -> tuple[str, int, str]:
    """Return a UI font tuple using the resolved family."""
    return (_UI_FAMILY, int(size), weight)


def mono_font(size: int = 9, weight: str = "normal") -> tuple[str, int, str]:
    """Return a monospace font tuple using the resolved family."""
    return (_MONO_FAMILY, int(size), weight)


def configure_theme(root: tk.Misc) -> ttk.Style:
    """Apply the TypeBoard palette and ttk styles to ``root``."""
    global _UI_FAMILY, _MONO_FAMILY
    _UI_FAMILY = _pick_family(
        root,
        ("Segoe UI", "Segoe UI Variable Text", "Noto Sans", "DejaVu Sans", "Helvetica"),
        "TkDefaultFont",
    )
    _MONO_FAMILY = _pick_family(
        root,
        ("Cascadia Mono", "Consolas", "DejaVu Sans Mono", "Courier New"),
        "TkFixedFont",
    )

    style = ttk.Style(root)
    try:
        style.theme_use("clam")
    except tk.TclError:
        pass

    c = COLORS
    try:
        root.configure(background=c["bg"])
    except (AttributeError, tk.TclError):
        pass

    style.configure(
        ".",
        background=c["bg"],
        foreground=c["text"],
        font=ui_font(10),
        bordercolor=c["border"],
        darkcolor=c["border"],
        lightcolor=c["border"],
        troughcolor=c["surface_alt"],
        focuscolor=c["accent"],
        selectbackground=c["selection"],
        selectforeground=c["text"],
    )

    # ---- frames -----------------------------------------------------------
    style.configure("TFrame", background=c["bg"])
    style.configure("Surface.TFrame", background=c["surface"])
    style.configure(
        "Card.TFrame",
        background=c["surface"],
        relief="solid",
        borderwidth=1,
        bordercolor=c["border"],
        lightcolor=c["border"],
        darkcolor=c["border"],
    )
    style.configure(
        "Tint.TFrame",
        background=c["surface_alt"],
        relief="solid",
        borderwidth=1,
        bordercolor=c["border"],
    )

    # ---- labels -----------------------------------------------------------
    style.configure("TLabel", background=c["bg"], foreground=c["text"], font=ui_font(10))
    style.configure("Header.TLabel", font=ui_font(20, "bold"), foreground=c["text"])
    style.configure("Title.TLabel", font=ui_font(15, "bold"), foreground=c["text"])
    style.configure("Subtitle.TLabel", font=ui_font(10), foreground=c["text_muted"])
    style.configure("Section.TLabel", font=ui_font(11, "bold"), foreground=c["text"])
    style.configure("Badge.TLabel", background=c["accent_soft"], foreground=c["accent"], font=ui_font(9, "bold"), padding=(10, 4))

    style.configure("Card.TLabel", background=c["surface"], foreground=c["text"], font=ui_font(10))
    style.configure("CardTitle.TLabel", background=c["surface"], foreground=c["text"], font=ui_font(12, "bold"))
    style.configure("CardSection.TLabel", background=c["surface"], foreground=c["text"], font=ui_font(10, "bold"))
    style.configure("CardMuted.TLabel", background=c["surface"], foreground=c["text_muted"], font=ui_font(9))
    style.configure("CardValue.TLabel", background=c["surface"], foreground=c["text"], font=ui_font(10, "bold"))
    style.configure("CardKicker.TLabel", background=c["surface"], foreground=c["accent"], font=ui_font(9, "bold"))
    style.configure("TileMuted.TLabel", background=c["surface_alt"], foreground=c["text_muted"], font=ui_font(9))
    style.configure("TileValue.TLabel", background=c["surface_alt"], foreground=c["text"], font=ui_font(12, "bold"))

    # ---- buttons ----------------------------------------------------------
    btn_common: dict[str, Any] = {
        "font": ui_font(10),
        "padding": (12, 6),
        "relief": "flat",
        "borderwidth": 1,
        "background": c["surface"],
        "foreground": c["text"],
        "bordercolor": c["border_strong"],
        "lightcolor": c["surface"],
        "darkcolor": c["border_strong"],
    }
    style.configure("TButton", **btn_common)
    style.map(
        "TButton",
        background=[("disabled", c["surface_alt"]), ("pressed", c["border"]), ("active", c["surface_hover"])],
        foreground=[("disabled", c["text_muted"])],
        bordercolor=[("focus", c["accent"]), ("active", c["accent_border"])],
    )

    style.configure(
        "Accent.TButton",
        font=ui_font(10, "bold"),
        padding=(14, 7),
        relief="flat",
        borderwidth=1,
        background=c["accent"],
        foreground=c["text_inverse"],
        bordercolor=c["accent"],
        lightcolor=c["accent"],
        darkcolor=c["accent"],
    )
    style.map(
        "Accent.TButton",
        background=[("disabled", c["accent_border"]), ("pressed", c["accent_hover"]), ("active", c["accent_hover"])],
        foreground=[("disabled", c["surface"])],
        bordercolor=[("disabled", c["accent_border"]), ("active", c["accent_hover"])],
    )

    style.configure(
        "Send.TButton",
        font=ui_font(10, "bold"),
        padding=(14, 7),
        relief="flat",
        borderwidth=1,
        background=c["teal"],
        foreground=c["text_inverse"],
        bordercolor=c["teal"],
        lightcolor=c["teal"],
        darkcolor=c["teal"],
    )
    style.map(
        "Send.TButton",
        background=[("disabled", c["border_strong"]), ("pressed", c["teal_hover"]), ("active", c["teal_hover"])],
        foreground=[("disabled", c["surface"])],
        bordercolor=[("disabled", c["border_strong"]), ("active", c["teal_hover"])],
    )

    style.configure(
        "Danger.TButton",
        font=ui_font(10, "bold"),
        padding=(12, 7),
        relief="flat",
        borderwidth=1,
        background=c["danger_bg"],
        foreground=c["danger"],
        bordercolor=c["danger_border"],
        lightcolor=c["danger_bg"],
        darkcolor=c["danger_border"],
    )
    style.map(
        "Danger.TButton",
        background=[("disabled", c["surface_alt"]), ("pressed", "#FECACA"), ("active", "#FECACA")],
        foreground=[("disabled", c["text_muted"])],
        bordercolor=[("disabled", c["border"]), ("active", c["danger"])],
    )

    style.configure("Tool.TButton", font=ui_font(9), padding=(9, 4), background=c["surface"], foreground=c["text"])
    style.map("Tool.TButton", background=[("active", c["surface_hover"]), ("pressed", c["border"])])

    style.configure(
        "Suggestion.TButton",
        font=ui_font(10, "bold"),
        padding=(10, 6),
        background="#EFF6FF",
        foreground=c["accent"],
        bordercolor="#BFDBFE",
        lightcolor="#EFF6FF",
        darkcolor="#BFDBFE",
        width=22,
    )
    style.map(
        "Suggestion.TButton",
        background=[("pressed", c["accent_soft"]), ("active", c["accent_soft"])],
        foreground=[("pressed", c["accent_hover"]), ("active", c["accent_hover"])],
        bordercolor=[("active", c["accent"])],
    )

    style.configure("Key.TButton", font=ui_font(10), padding=(2, 5), background=c["surface"], foreground=c["text"], bordercolor=c["border_strong"])
    style.map("Key.TButton", background=[("pressed", c["accent_soft"]), ("active", c["surface_hover"])], bordercolor=[("active", c["accent"])])
    style.configure("KeyActive.TButton", font=ui_font(10, "bold"), padding=(2, 5), background=c["accent"], foreground=c["text_inverse"], bordercolor=c["accent"])
    style.map("KeyActive.TButton", background=[("active", c["accent_hover"])], foreground=[("active", c["text_inverse"])])
    style.configure("KeySpecial.TButton", font=ui_font(9), padding=(4, 5), background=c["surface_alt"], foreground=c["text"], bordercolor=c["border_strong"])
    style.map("KeySpecial.TButton", background=[("pressed", c["border"]), ("active", c["surface_hover"])])

    # ---- notebook ---------------------------------------------------------
    style.configure("TNotebook", background=c["bg"], borderwidth=0, tabmargins=(6, 6, 6, 0))
    style.configure(
        "TNotebook.Tab",
        background=c["bg"],
        foreground=c["text_muted"],
        font=ui_font(10, "bold"),
        padding=(14, 8),
        borderwidth=0,
        focuscolor=c["accent"],
    )
    style.map(
        "TNotebook.Tab",
        background=[("selected", c["surface"]), ("active", c["surface_hover"])],
        foreground=[("selected", c["accent"]), ("active", c["text"])],
        lightcolor=[("selected", c["surface"])],
        expand=[("selected", (0, 0, 0, 0))],
    )

    # ---- inputs -----------------------------------------------------------
    style.configure(
        "TEntry",
        fieldbackground=c["surface"],
        foreground=c["text"],
        insertcolor=c["text"],
        padding=6,
        bordercolor=c["border_strong"],
        lightcolor=c["border_strong"],
        darkcolor=c["border_strong"],
    )
    style.map("TEntry", bordercolor=[("focus", c["accent"])], lightcolor=[("focus", c["accent"])])
    style.configure(
        "TSpinbox",
        fieldbackground=c["surface"],
        foreground=c["text"],
        arrowcolor=c["text_muted"],
        bordercolor=c["border_strong"],
        padding=5,
    )
    style.map("TSpinbox", bordercolor=[("focus", c["accent"])])

    # ---- treeview ---------------------------------------------------------
    style.configure(
        "Treeview",
        background=c["surface"],
        fieldbackground=c["surface"],
        foreground=c["text"],
        font=ui_font(10),
        rowheight=27,
        bordercolor=c["border"],
        borderwidth=1,
    )
    style.map(
        "Treeview",
        background=[("selected", c["accent_soft"])],
        foreground=[("selected", c["text"])],
    )
    style.configure(
        "Treeview.Heading",
        background=c["surface_alt"],
        foreground=c["text"],
        font=ui_font(9, "bold"),
        padding=(6, 6),
        relief="flat",
        bordercolor=c["border"],
    )
    style.map("Treeview.Heading", background=[("active", c["surface_hover"])])

    # ---- progress & scrollbars -------------------------------------------
    style.configure(
        "Horizontal.TProgressbar",
        troughcolor=c["surface_alt"],
        background=c["accent"],
        bordercolor=c["border"],
        lightcolor=c["accent"],
        darkcolor=c["accent"],
        thickness=14,
    )
    style.configure(
        "TScrollbar",
        troughcolor=c["surface_alt"],
        background=c["border_strong"],
        bordercolor=c["surface_alt"],
        arrowcolor=c["text_muted"],
        lightcolor=c["border_strong"],
        darkcolor=c["border_strong"],
    )
    style.map("TScrollbar", background=[("active", c["text_muted"])])
    style.configure("TPanedwindow", background=c["bg"])
    return style


def style_text_widget(
    widget: tk.Text,
    *,
    mono: bool = False,
    size: int = 10,
    readonly: bool = False,
    bg: str | None = None,
    **extra: Any,
) -> None:
    """Apply consistent colors/spacing to a classic Tk Text widget."""
    c = COLORS
    widget.configure(
        background=bg or c["surface"],
        foreground=c["text"],
        insertbackground=c["text"],
        selectbackground=c["selection"],
        selectforeground=c["text"],
        relief="flat",
        borderwidth=0,
        highlightthickness=1,
        highlightbackground=c["border_strong"],
        highlightcolor=c["accent"],
        font=mono_font(size) if mono else ui_font(size),
        padx=8,
        pady=6,
        **extra,
    )
    if readonly:
        widget.configure(state="disabled")
