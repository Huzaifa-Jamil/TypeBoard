# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for the TypeBoard one-file windowed Windows executable.

Usage from the project root::

    python -m PyInstaller --noconfirm --clean TypeBoard.spec

Output: ``dist/TypeBoard.exe`` (a single windowed executable; no console
window).  ``tools/build_windows.py`` builds this spec and copies the result to
``release/TypeBoard.exe``.

Bundled read-only resources (resolved at runtime through ``app.paths.bundle_dir``
using PyInstaller's ``sys._MEIPASS`` extraction directory):

* ``data/``      -> ``<bundle>/data``   (corpus, dictionary, knowledge base)
* ``models/``    -> ``<bundle>/models`` (model_meta.json, model_weights.txt)
* ``config.json`` -> ``<bundle>/config.json``

Writable user data (settings, user-edited knowledge base, imported corpus,
retrained model, logs) is NOT bundled here; the app stores it under
``%LOCALAPPDATA%\\TypeBoard`` (overridable with ``TYPEBOARD_USER_DIR``).
"""

import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_submodules

# ``SPECPATH`` is injected by PyInstaller and points at the directory that
# contains this spec file.  Falling back to the current working directory keeps
# the spec usable if executed in an unusual context; both resolve to the
# project root when invoked as documented.
project_root = Path(globals().get("SPECPATH", ".")).resolve()
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

if not (project_root / "main.py").is_file():
    raise SystemExit(
        f"TypeBoard.spec: main.py was not found under the project root {project_root}. "
        "Run PyInstaller from the TypeBoard project root (`python -m PyInstaller TypeBoard.spec`)."
    )
if not (project_root / "data").is_dir():
    raise SystemExit(
        f"TypeBoard.spec: expected 'data/' directory under {project_root}."
    )
if not (project_root / "models" / "model_weights.txt").is_file() or not (
    project_root / "models" / "model_meta.json"
).is_file():
    raise SystemExit(
        f"TypeBoard.spec: expected 'models/model_weights.txt' and 'models/model_meta.json' under {project_root}."
    )
if not (project_root / "config.json").is_file():
    raise SystemExit(f"TypeBoard.spec: config.json was not found under {project_root}.")

# Bundle the real data and model files plus the default configuration.
# Destinations are relative to the runtime bundle directory (sys._MEIPASS for
# one-file builds, the application folder for one-folder builds).
datas = [
    (str(project_root / "data"), "data"),
    (str(project_root / "models"), "models"),
    (str(project_root / "config.json"), "."),
]

# The GUI package, ANN package, and expert-system package are local Python
# packages imported by main.py.  Collecting their submodules explicitly keeps
# lazily/dynamically imported UI modules (widgets, tabs) in the bundle even
# when an import sits inside a function.  Tkinter itself is detected through
# the imports in the GUI modules; the explicit entries below guarantee the
# standard Tk/Tcl hooks run as well.
hiddenimports = []
for _package in ("app", "ai", "expert_system"):
    hiddenimports.extend(collect_submodules(_package))
hiddenimports.extend(["tkinter", "tkinter.ttk"])

a = Analysis(
    [str(project_root / "main.py")],
    pathex=[str(project_root)],
    binaries=[],
    datas=datas,
    hiddenimports=sorted(set(hiddenimports)),
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["PyInstaller", "pytest", "tests", "tools"],
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="TypeBoard",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    # No icon is specified: PyInstaller uses its default application icon
    # rather than a missing/placeholder icon file.
)
