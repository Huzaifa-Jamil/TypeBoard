#!/usr/bin/env python3
"""Reproducible Windows build script for TypeBoard.

Run from the project root::

    python tools/build_windows.py

Default pipeline
----------------
1. Verify Windows, 64-bit Python, and required project files.
2. Ensure ``numpy`` and ``PyInstaller`` are importable (installs from
   ``requirements.txt`` if needed; use ``--no-install`` to disable that).
3. Train the bundled ANN if ``models/model_weights.txt`` or
   ``models/model_meta.json`` is missing (or when ``--force-train`` is given),
   using ``tools/train_model.py`` when present, otherwise ``python -m ai``.
4. Run ``tools/validate_data.py``.
5. Run the offline unittest suite: ``python -m unittest discover -s tests``.
6. Build the one-file windowed executable from ``TypeBoard.spec`` and the
   one-folder ("portable") windowed distribution with PyInstaller's CLI
   (kept under ``build/``).
7. Publish the results to::

       release/TypeBoard.exe
       release/TypeBoard_Portable/TypeBoard.exe
       release/TypeBoard_Portable/_internal/...   (PyInstaller 6 runtime files)

Options: ``--skip-tests``, ``--skip-validation``, ``--force-train``,
``--no-install``, ``--clean``.

The script never runs Git and never makes network requests itself; ``pip`` is
only invoked when dependencies are missing and ``--no-install`` was not given.
PyInstaller is invoked as ``sys.executable -m PyInstaller`` so the same Python
interpreter that runs this script builds the executable.
"""

from __future__ import annotations

import argparse
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RELEASE_DIR = ROOT / "release"
BUILD_DIR = ROOT / "build"

MODEL_WEIGHTS = ROOT / "models" / "model_weights.txt"
MODEL_META = ROOT / "models" / "model_meta.json"


class BuildError(RuntimeError):
    """Raised when a build step fails."""


def info(message: str) -> None:
    print(f"[TypeBoard] {message}", flush=True)


def banner(step: int, total: int, title: str) -> None:
    print(f"\n[TypeBoard] Step {step}/{total}: {title}", flush=True)


def run(command: list[str | Path], *, cwd: Path = ROOT) -> None:
    """Run a subprocess and raise :class:`BuildError` on a non-zero exit code."""
    args = [str(part) for part in command]
    display = subprocess.list2cmdline(args)
    info(f"> {display}")
    try:
        completed = subprocess.run(args, cwd=str(cwd))
    except OSError as exc:
        raise BuildError(f"Could not start command: {display} ({exc})") from exc
    if completed.returncode != 0:
        raise BuildError(
            f"Command failed with exit code {completed.returncode}: {display}"
        )


# ---------------------------------------------------------------------------
# Steps
# ---------------------------------------------------------------------------
def check_environment() -> None:
    if os.name != "nt" or sys.platform != "win32":
        raise BuildError(
            "This script builds the Windows executable and must run on Windows. "
            "On other platforms, run the app from source with `python main.py`."
        )
    if sys.maxsize <= 2**32:
        raise BuildError(
            "64-bit Python is required to build the 64-bit Windows executable."
        )
    version = sys.version_info
    info(
        f"Platform: {platform.platform()} | Python {platform.python_version()} "
        f"({platform.architecture()[0]}) | {sys.executable}"
    )
    if version < (3, 9):
        raise BuildError(
            f"Python 3.9+ is required (found {platform.python_version()}). "
            "Python 3.11 or 3.12 is recommended."
        )
    if not ((3, 10) <= version[:2] <= (3, 12)):
        info(
            f"WARNING: Python {platform.python_version()} is outside the tested "
            "3.10-3.12 range; the build may fail if NumPy or PyInstaller does not "
            "yet support this Python version."
        )


def check_project_files() -> None:
    required = [
        ROOT / "main.py",
        ROOT / "TypeBoard.spec",
        ROOT / "config.json",
        ROOT / "requirements.txt",
        ROOT / "data" / "corpus.txt",
        ROOT / "data" / "dictionary.txt",
        ROOT / "data" / "knowledge_base.json",
    ]
    missing = [str(path.relative_to(ROOT)) for path in required if not path.is_file()]
    if missing:
        raise BuildError(
            "Missing required project file(s): "
            + ", ".join(missing)
            + ". Make sure the application and data files are present before building."
        )
    info("Project files present (main.py, TypeBoard.spec, config.json, data/).")


def _module_importable(module_name: str) -> bool:
    completed = subprocess.run(
        [sys.executable, "-c", f"import {module_name}"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return completed.returncode == 0


def ensure_dependencies(*, no_install: bool) -> None:
    if not _module_importable("tkinter"):
        raise BuildError(
            "Tkinter is not available in this Python installation. "
            "Reinstall Python with the 'tcl/tk and IDLE' component enabled."
        )
    required_modules = ("numpy", "PyInstaller")
    missing = [name for name in required_modules if not _module_importable(name)]
    if not missing:
        info("Runtime and build dependencies are available (tkinter, numpy, PyInstaller).")
        return

    info("Missing Python package(s): " + ", ".join(missing))
    if no_install:
        raise BuildError(
            "Missing dependencies and --no-install was given. Install them with: "
            f"{sys.executable} -m pip install -r requirements.txt"
        )

    info("Installing requirements from requirements.txt ...")
    run([sys.executable, "-m", "pip", "install", "-r", ROOT / "requirements.txt"])
    missing = [name for name in required_modules if not _module_importable(name)]
    if missing:
        raise BuildError(
            "Packages still missing after pip install: "
            + ", ".join(missing)
            + f". Install them manually with: {sys.executable} -m pip install -r requirements.txt"
        )
    info("Dependencies installed successfully.")


def ensure_model(*, force_train: bool) -> None:
    have_model = MODEL_WEIGHTS.is_file() and MODEL_META.is_file()
    if have_model and not force_train:
        info("Bundled model files found (models/model_weights.txt + models/model_meta.json).")
        return

    reason = "retrain requested with --force-train" if force_train else "model files are missing"
    info(f"Training the next-word ANN locally ({reason}). This may take a few seconds...")
    trainer_tool = ROOT / "tools" / "train_model.py"
    if trainer_tool.is_file():
        run([sys.executable, trainer_tool])
    else:
        run([sys.executable, "-m", "ai"])

    missing = [str(p.relative_to(ROOT)) for p in (MODEL_WEIGHTS, MODEL_META) if not p.is_file()]
    if missing:
        raise BuildError(
            "Training completed but expected model file(s) were not created: "
            + ", ".join(missing)
        )
    info("Model training finished and saved models/model_weights.txt + models/model_meta.json.")


def run_validation() -> None:
    validator = ROOT / "tools" / "validate_data.py"
    if not validator.is_file():
        raise BuildError("tools/validate_data.py is missing; cannot validate data.")
    run([sys.executable, validator])


def run_tests() -> None:
    if not (ROOT / "tests").is_dir():
        raise BuildError("tests/ directory is missing; cannot run the unit test suite.")
    run([sys.executable, "-m", "unittest", "discover", "-s", "tests"])


def _fresh_directory(path: Path) -> Path:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def build_onefile() -> Path:
    """Build the one-file windowed executable from TypeBoard.spec."""
    dist_dir = _fresh_directory(BUILD_DIR / "dist-onefile")
    work_dir = _fresh_directory(BUILD_DIR / "work-onefile")
    run(
        [
            sys.executable,
            "-m",
            "PyInstaller",
            "--noconfirm",
            "--clean",
            "--distpath",
            dist_dir,
            "--workpath",
            work_dir,
            ROOT / "TypeBoard.spec",
        ]
    )
    exe_path = dist_dir / "TypeBoard.exe"
    if not exe_path.is_file():
        raise BuildError(f"One-file build did not produce the expected executable: {exe_path}")
    info(f"One-file executable built: {exe_path}")
    return exe_path


def build_portable() -> Path:
    """Build the one-folder portable distribution with PyInstaller's CLI."""
    dist_dir = _fresh_directory(BUILD_DIR / "dist-portable")
    work_dir = _fresh_directory(BUILD_DIR / "work-portable")
    spec_dir = _fresh_directory(BUILD_DIR / "spec-portable")

    sep = os.pathsep  # ';' on Windows
    add_data_args: list[str] = []
    for source, destination in (
        (ROOT / "data", "data"),
        (ROOT / "models", "models"),
        (ROOT / "config.json", "."),
    ):
        add_data_args.extend(["--add-data", f"{source}{sep}{destination}"])

    hidden_args: list[str] = []
    for package in ("app", "ai", "expert_system"):
        hidden_args.extend(["--collect-submodules", package])
    for hidden in ("tkinter", "tkinter.ttk"):
        hidden_args.extend(["--hidden-import", hidden])

    exclude_args: list[str] = []
    for module in ("PyInstaller", "pytest", "tests", "tools"):
        exclude_args.extend(["--exclude-module", module])

    run(
        [
            sys.executable,
            "-m",
            "PyInstaller",
            "--noconfirm",
            "--clean",
            "--onedir",
            "--windowed",
            "--name",
            "TypeBoard",
            "--distpath",
            dist_dir,
            "--workpath",
            work_dir,
            "--specpath",
            spec_dir,
            "--paths",
            ROOT,
            *add_data_args,
            *hidden_args,
            *exclude_args,
            ROOT / "main.py",
        ]
    )
    folder = dist_dir / "TypeBoard"
    exe_path = folder / "TypeBoard.exe"
    if not exe_path.is_file():
        raise BuildError(f"Portable build did not produce the expected executable: {exe_path}")
    info(f"Portable folder built: {folder}")
    return folder


def publish(onefile_exe: Path, portable_folder: Path) -> tuple[Path, Path]:
    """Copy build outputs into release/ and verify the expected layout."""
    RELEASE_DIR.mkdir(parents=True, exist_ok=True)

    release_exe = RELEASE_DIR / "TypeBoard.exe"
    if release_exe.exists():
        release_exe.unlink()
    shutil.copy2(onefile_exe, release_exe)

    release_portable = RELEASE_DIR / "TypeBoard_Portable"
    if release_portable.exists():
        shutil.rmtree(release_portable)
    shutil.copytree(portable_folder, release_portable)

    portable_exe = release_portable / "TypeBoard.exe"
    if not release_exe.is_file():
        raise BuildError(f"Publishing failed: {release_exe} was not created.")
    if not portable_exe.is_file():
        raise BuildError(f"Publishing failed: {portable_exe} was not created.")
    return release_exe, portable_exe


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build TypeBoard Windows executables (one-file and portable folder)."
    )
    parser.add_argument(
        "--skip-tests",
        action="store_true",
        help="Skip `python -m unittest discover -s tests` before building.",
    )
    parser.add_argument(
        "--skip-validation",
        action="store_true",
        help="Skip tools/validate_data.py before building.",
    )
    parser.add_argument(
        "--force-train",
        action="store_true",
        help="Retrain the ANN into models/ before building, even if model files exist.",
    )
    parser.add_argument(
        "--no-install",
        action="store_true",
        help="Do not try `pip install -r requirements.txt` when numpy/PyInstaller are missing.",
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Delete the build/ working directory before starting.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    total_steps = 7
    try:
        if args.clean and BUILD_DIR.exists():
            info(f"Removing build directory: {BUILD_DIR}")
            shutil.rmtree(BUILD_DIR)

        banner(1, total_steps, "Checking Windows and Python environment")
        check_environment()
        check_project_files()

        banner(2, total_steps, "Ensuring numpy and PyInstaller are available")
        ensure_dependencies(no_install=args.no_install)

        banner(3, total_steps, "Checking the bundled ANN model (train if missing)")
        ensure_model(force_train=args.force_train)

        banner(4, total_steps, "Validating configuration, data, knowledge base, and model")
        if args.skip_validation:
            info("Skipped data validation (--skip-validation).")
        else:
            run_validation()

        banner(5, total_steps, "Running the offline unit test suite")
        if args.skip_tests:
            info("Skipped unit tests (--skip-tests).")
        else:
            run_tests()

        banner(6, total_steps, "Building PyInstaller executables (one-file + portable folder)")
        onefile_exe = build_onefile()
        portable_folder = build_portable()
        release_exe, portable_exe = publish(onefile_exe, portable_folder)

        banner(7, total_steps, "Build complete")
        onefile_mb = release_exe.stat().st_size / (1024 * 1024)
        print("", flush=True)
        info("Release artifacts are ready:")
        info(f"  One-file executable : {release_exe} ({onefile_mb:.1f} MB)")
        info(f"  Portable executable : {portable_exe}")
        info(f"  Portable folder     : {release_exe.parent / 'TypeBoard_Portable'}")
        info("Run from source: python main.py")
        info("Next: launch both executables and complete the manual smoke checklist in docs/TEST_REPORT.md.")
        return 0
    except BuildError as exc:
        print(f"\n[TypeBoard] BUILD FAILED: {exc}", file=sys.stderr, flush=True)
        return 1
    except KeyboardInterrupt:
        print("\n[TypeBoard] Build interrupted by user.", file=sys.stderr, flush=True)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
