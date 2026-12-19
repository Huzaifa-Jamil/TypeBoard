"""Automated Tkinter GUI smoke tests for TypeBoard (offline, isolated user dir)."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import tkinter as tk

from app.application import TypeBoardApp
from app.paths import ensure_user_directories, resolve_paths
from app.settings import load_settings
from app.widgets.prediction_panel import PredictionPanel


def _can_create_tk() -> bool:
    try:
        root = tk.Tk()
        root.withdraw()
        root.update_idletasks()
        root.destroy()
        return True
    except tk.TclError:
        return False


_TK_AVAILABLE = _can_create_tk()


@unittest.skipUnless(_TK_AVAILABLE, "Tkinter display is not available in this environment")
class PredictionPanelRegressionTests(unittest.TestCase):
    def test_repeated_updates_and_clear_destroy_old_buttons(self) -> None:
        root = tk.Tk()
        root.withdraw()
        try:
            panel = PredictionPanel(root, max_slots=5)
            panel.set_predictions([("hello", 0.5), ("world", 0.3), ("today", 0.2)], context="hi")
            first_buttons = list(panel.buttons)
            self.assertEqual(len(first_buttons), 3)

            panel.set_predictions([("only", 0.9)], context="test")
            self.assertEqual(len(panel.buttons), 1)
            for old_btn in first_buttons:
                self.assertFalse(old_btn.winfo_exists())

            current_btn = panel.buttons[0]
            panel.clear()
            self.assertEqual(len(panel.buttons), 0)
            self.assertFalse(current_btn.winfo_exists())
        finally:
            root.destroy()


@unittest.skipUnless(_TK_AVAILABLE, "Tkinter display is not available in this environment")
class TypeBoardGuiSmokeTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.user_dir = Path(self._tmp.name) / "TypeBoardUser"
        self._env_patch = patch.dict(os.environ, {"TYPEBOARD_USER_DIR": str(self.user_dir)})
        self._env_patch.start()

        paths = resolve_paths()
        ensure_user_directories(paths)
        settings = load_settings(paths)
        self.app = TypeBoardApp(paths=paths, settings=settings)
        self.app.withdraw()
        self.app.update_idletasks()

    def tearDown(self) -> None:
        try:
            self.app.destroy()
        except tk.TclError:
            pass
        self._env_patch.stop()
        self._tmp.cleanup()

    def test_tabs_loaded_and_model_ready(self) -> None:
        tabs = self.app.notebook.tabs()
        self.assertEqual(len(tabs), 4)
        self.assertTrue(self.app.model_service.is_loaded)
        self.assertIsNotNone(self.app.knowledge_service.graph)

    def test_onscreen_keyboard_and_suggestion_insertion(self) -> None:
        self.app.keyboard.press("h")
        self.app.keyboard.press("o")
        self.app.keyboard.press("w")
        self.app.keyboard.press("SPACE")
        self.app.keyboard.press("a")
        self.app.keyboard.press("r")
        self.app.keyboard.press("e")
        self.app.keyboard.press("SPACE")
        self.assertEqual(self.app.get_message(), "how are ")
        self.assertGreater(len(self.app.last_predictions), 0)

        inserted = self.app.insert_suggestion(self.app.last_predictions[0])
        self.assertTrue(bool(inserted))
        self.assertIn(inserted, self.app.get_message())

        self.app.keyboard.press("BACKSPACE")
        self.app.clear_message()
        self.assertEqual(self.app.get_message(), "")

    def test_kb_manager_populates_adds_and_deletes_terms(self) -> None:
        self.assertGreater(len(self.app.kb_tree.get_children()), 0)

        self.assertTrue(self.app._kb_add_term("zz_regression_word", "Profanity", 2, "WARN"))
        rows = [self.app.kb_tree.item(i, "values") for i in self.app.kb_tree.get_children()]
        self.assertIn("zz_regression_word", [row[0] for row in rows])

        item = [
            i
            for i in self.app.kb_tree.get_children()
            if self.app.kb_tree.item(i, "values")[0] == "zz_regression_word"
        ][0]
        self.app.kb_tree.selection_set(item)
        with patch("app.application.messagebox.askyesno", return_value=True):
            self.app._on_kb_delete_clicked()
        rows = [self.app.kb_tree.item(i, "values") for i in self.app.kb_tree.get_children()]
        self.assertNotIn("zz_regression_word", [row[0] for row in rows])

    def test_check_message_allow_and_block_and_graph_highlight(self) -> None:
        self.app.composition.insert("1.0", "Hello, how are you today?")
        allow_res = self.app.check_message()
        self.assertIsNotNone(allow_res)
        self.assertEqual(allow_res.decision, "ALLOW")

        self.app.clear_message()
        self.app.composition.insert("1.0", "I will kill you")
        block_res = self.app.check_message()
        self.assertIsNotNone(block_res)
        self.assertEqual(block_res.decision, "BLOCK")
        self.assertFalse(self.app.send_message())
        self.assertGreater(len(self.app.graph_canvas.highlight_nodes), 0)

    def test_graph_canvas_loads_real_json_nodes_and_kb_reload_recovers(self) -> None:
        self.assertEqual(self.app.graph_canvas.node_count, 67)
        self.assertEqual(self.app.graph_canvas.edge_count, 118)

        # Corrupt user KB JSON, reload -> must not crash and must preserve valid state
        user_kb = self.app.paths.user_knowledge_base
        original = user_kb.read_text(encoding="utf-8")
        try:
            user_kb.write_text("{bad json", encoding="utf-8")
            ok = self.app.reload_knowledge_base()
            self.assertFalse(ok)
            self.assertTrue(bool(self.app.kb_error_var.get()))
        finally:
            user_kb.write_text(original, encoding="utf-8")

        ok_restored = self.app.reload_knowledge_base()
        self.assertTrue(ok_restored)
        self.assertEqual(self.app.kb_error_var.get(), "")

    def test_missing_model_recovers_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as empty_dir:
            self.app.model_service.paths = type(self.app.paths)(
                bundle=Path(empty_dir),
                user=self.user_dir,
            )
            ok = self.app.refresh_model_view(force_load=True)
            self.assertFalse(ok)
            preds = self.app.refresh_predictions()
            self.assertEqual(preds, [])

    def test_runtime_typing_training_and_stop_exports_weights(self) -> None:
        self.assertTrue(self.app.online_training_enabled)
        self.assertEqual(str(self.app.stop_button.cget("state")), "normal")
        before_updates = self.app.model_service.online_updates

        for ch in "how are you ":
            self.app.keyboard.press("SPACE" if ch == " " else ch)

        self.assertGreater(self.app.model_service.online_updates, before_updates)

        # Redirect bundle path so tests never overwrite repo models/model_weights.txt
        with tempfile.TemporaryDirectory() as fake_bundle:
            self.app.model_service.paths = type(self.app.paths)(
                bundle=Path(fake_bundle),
                user=self.user_dir,
            )
            self.app.stop_training()
            self.assertFalse(self.app.online_training_enabled)
            self.assertEqual(str(self.app.stop_button.cget("state")), "disabled")
            self.assertTrue((self.user_dir / "models" / "model_weights.txt").is_file())
            self.assertTrue((Path(fake_bundle) / "models" / "model_weights.txt").is_file())


if __name__ == "__main__":
    unittest.main()
