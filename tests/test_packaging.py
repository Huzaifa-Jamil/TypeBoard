"""Static packaging, requirements, and logging verification tests."""

from __future__ import annotations

import ast
import logging
import tempfile
import unittest
from pathlib import Path

from app.logging_setup import configure_logging

ROOT = Path(__file__).resolve().parent.parent


class PackagingAndLoggingTests(unittest.TestCase):
    def test_requirements_has_no_disallowed_ml_or_graph_libs(self) -> None:
        req = (ROOT / "requirements.txt").read_text(encoding="utf-8").lower()
        for banned in ("tensorflow", "keras", "torch", "scikit-learn", "sklearn", "spacy", "networkx", "graphviz"):
            # Allow comments mentioning them only if not listed as a package requirement line.
            pkg_lines = [
                line.strip()
                for line in req.splitlines()
                if line.strip() and not line.strip().startswith("#")
            ]
            self.assertFalse(
                any(banned in line for line in pkg_lines),
                f"Disallowed dependency {banned!r} found in requirements.txt",
            )
        self.assertIn("numpy", req)
        self.assertIn("pyinstaller", req)

    def test_pyinstaller_spec_is_valid_and_bundles_required_files(self) -> None:
        spec_path = ROOT / "TypeBoard.spec"
        self.assertTrue(spec_path.is_file())
        source = spec_path.read_text(encoding="utf-8")
        ast.parse(source, filename=str(spec_path))
        for expected in (
            "main.py",
            "model_weights.txt",
            "model_meta.json",
            "config.json",
            "console=False",
            "collect_submodules",
        ):
            self.assertIn(expected, source)

    def test_build_scripts_exist_and_include_hidden_imports(self) -> None:
        py_script = ROOT / "tools" / "build_windows.py"
        bat_script = ROOT / "tools" / "build_windows.bat"
        self.assertTrue(py_script.is_file())
        self.assertTrue(bat_script.is_file())

        py_src = py_script.read_text(encoding="utf-8")
        ast.parse(py_src, filename=str(py_script))
        self.assertIn("def build_onefile", py_src)
        self.assertIn("def build_portable", py_src)
        self.assertIn("--collect-submodules", py_src)
        self.assertIn("tkinter", py_src)

    def test_configure_logging_writes_utf8_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_file = Path(tmp) / "logs" / "typeboard.log"
            logger = configure_logging(log_file)
            try:
                logger.info("TypeBoard packaging test entry ✓")
                for handler in list(logger.handlers):
                    handler.flush()
                content = log_file.read_text(encoding="utf-8")
                self.assertIn("TypeBoard packaging test entry", content)
            finally:
                for handler in list(logger.handlers):
                    if isinstance(handler, logging.FileHandler):
                        logger.removeHandler(handler)
                        handler.close()


if __name__ == "__main__":
    unittest.main()
