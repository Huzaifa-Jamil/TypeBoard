"""Centralised resource and user-data path resolution for source and frozen runs.

Read-only bundled defaults (data/, models/) live inside the project directory when
running from source or inside PyInstaller's ``sys._MEIPASS`` when frozen.
Mutable user files (settings, user knowledge base, imported corpus, retained
model, logs) live under ``%LOCALAPPDATA%\\TypeBoard`` on Windows.
"""

from __future__ import annotations

import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path


APP_NAME = "TypeBoard"
DEFAULT_VERSION = "1.0.0"


def bundle_dir() -> Path:
    """Return the directory that contains bundled read-only resources."""
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return Path(sys._MEIPASS)
    # app/paths.py -> project root is the parent of the app directory.
    return Path(__file__).resolve().parent.parent


def user_data_root() -> Path:
    """Return the writable per-user data directory.

    ``TYPEBOARD_USER_DIR`` overrides the location (used by tests and portable
    development runs). Otherwise Windows uses LOCALAPPDATA and other platforms
    use XDG_DATA_HOME or ~/.typeboard.
    """
    override = os.environ.get("TYPEBOARD_USER_DIR")
    if override:
        return Path(override).expanduser().resolve()
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(base) / APP_NAME
    xdg = os.environ.get("XDG_DATA_HOME")
    if xdg:
        return Path(xdg) / "typeboard"
    return Path.home() / ".typeboard"


@dataclass(frozen=True)
class AppPaths:
    """Concrete bundle and user paths used by the application."""

    bundle: Path
    user: Path

    # ---- bundled (read-only) ----
    @property
    def bundled_data_dir(self) -> Path:
        return self.bundle / "data"

    @property
    def bundled_models_dir(self) -> Path:
        return self.bundle / "models"

    @property
    def bundled_config(self) -> Path:
        return self.bundle / "config.json"

    # ---- user (writable) ----
    @property
    def user_data_dir(self) -> Path:
        return self.user / "data"

    @property
    def user_models_dir(self) -> Path:
        return self.user / "models"

    @property
    def user_corpus_dir(self) -> Path:
        return self.user / "corpus" / "imported"

    @property
    def logs_dir(self) -> Path:
        return self.user / "logs"

    @property
    def settings_file(self) -> Path:
        return self.user / "settings.json"

    @property
    def user_knowledge_base(self) -> Path:
        return self.user_data_dir / "knowledge_base.json"

    @property
    def user_corpus_file(self) -> Path:
        return self.user_data_dir / "corpus.txt"

    @property
    def user_dictionary_file(self) -> Path:
        return self.user_data_dir / "dictionary.txt"

    @property
    def log_file(self) -> Path:
        return self.logs_dir / "typeboard.log"

    # ---- model lookup ----
    def model_candidates(self) -> list[Path]:
        """Return possible directories containing a trained model, in priority order."""
        return [self.user_models_dir, self.bundled_models_dir]


def ensure_user_directories(paths: AppPaths) -> None:
    """Create all writable directories and copy bundled defaults on first launch."""
    paths.user.mkdir(parents=True, exist_ok=True)
    paths.user_data_dir.mkdir(parents=True, exist_ok=True)
    paths.user_models_dir.mkdir(parents=True, exist_ok=True)
    paths.user_corpus_dir.mkdir(parents=True, exist_ok=True)
    paths.logs_dir.mkdir(parents=True, exist_ok=True)

    default_files = [
        ("corpus.txt", paths.user_corpus_file),
        ("dictionary.txt", paths.user_dictionary_file),
        ("knowledge_base.json", paths.user_knowledge_base),
    ]
    for bundled_name, destination in default_files:
        source = paths.bundled_data_dir / bundled_name
        if not destination.exists() and source.exists():
            shutil.copyfile(source, destination)

    # Copy bundled models if not already present (for frozen/PyInstaller runs)
    _copy_bundled_models(paths)


def _copy_bundled_models(paths: AppPaths) -> None:
    """Copy bundled models from the read-only directory to the user models dir.

    For frozen (PyInstaller) runs, the bundled models live inside
    ``sys._MEIPASS`` (accessible via ``paths.bundled_models_dir``).  For source
    runs they live at ``project_root/models/``.  We copy any missing files so that
    online weight updates and imports can write to the user directory without
    permission errors.
    """
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        # Frozen: source is inside PyInstaller extraction directory
        src_dir = paths.bundled_models_dir
    else:
        # Source run: models/ relative to the project root
        src_dir = paths.bundle / "models"

    dst_dir = paths.user_models_dir
    if not src_dir.is_dir():
        return

    # Only copy if the destination is empty/new (first launch)
    if not dst_dir.is_dir() or not any(dst_dir.iterdir()):
        # Copy all files from bundled models to user models
        for item in src_dir.iterdir():
            if item.is_file():
                dst_item = dst_dir / item.name
                if not dst_item.exists():
                    shutil.copy2(item, dst_item)


def restore_bundled_file(paths: AppPaths, filename: str) -> bool:
    """Overwrite a user editable data file with its bundled default."""
    source = paths.bundled_data_dir / filename
    destinations = {
        "corpus.txt": paths.user_corpus_file,
        "dictionary.txt": paths.user_dictionary_file,
        "knowledge_base.json": paths.user_knowledge_base,
    }
    destination = destinations.get(filename)
    if destination is None or not source.exists():
        return False
    ensure_user_directories(paths)
    shutil.copyfile(source, destination)
    return True


def resolve_paths() -> AppPaths:
    return AppPaths(bundle=bundle_dir(), user=user_data_root())
