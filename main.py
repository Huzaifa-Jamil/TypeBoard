"""TypeBoard application entry point (source and PyInstaller)."""

from __future__ import annotations

import logging
import sys
import tkinter as tk
from tkinter import messagebox
from typing import Any

from app.logging_setup import configure_logging
from app.paths import AppPaths, ensure_user_directories, resolve_paths
from app.settings import Settings, load_settings


def _show_startup_error(title: str, message: str) -> None:
    """Best-effort friendly error dialog; never shows a traceback."""
    try:
        root = tk.Tk()
        root.withdraw()
        messagebox.showerror(title, message, parent=root)
        root.destroy()
    except Exception:  # pragma: no cover - no display available
        try:
            print(f"{title}\n{message}", file=sys.stderr)
        except Exception:
            pass


def main() -> int:
    """Resolve paths, configure logging/settings, and launch the GUI."""
    paths: AppPaths | None = None
    logger = logging.getLogger("typeboard")
    try:
        paths = resolve_paths()
        ensure_user_directories(paths)
        logger = configure_logging(paths.log_file)
        logger.info("TypeBoard starting (bundle=%s, user=%s)", paths.bundle, paths.user)
        settings: Settings = load_settings(paths)

        # Imported after logging is configured so import errors are also logged.
        from app.application import TypeBoardApp

        app = TypeBoardApp(paths=paths, settings=settings)
        logger.info("Main window created")
        app.mainloop()
        logger.info("TypeBoard closed normally")
        return 0
    except Exception as exc:  # noqa: BLE001 - startup guard for end users
        try:
            logger.exception("TypeBoard failed to start")
        except Exception:
            pass
        details = ""
        try:
            if paths is not None:
                details = f"\n\nTechnical details were written to:\n{paths.log_file}"
        except Exception:
            details = ""
        friendly = (
            "TypeBoard could not start.\n\n"
            f"Reason: {type(exc).__name__}: {exc}\n\n"
            "Check that the bundled data files are present and try again."
            f"{details}"
        )
        _show_startup_error("TypeBoard — Startup Error", friendly)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
