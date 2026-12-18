"""Unit tests for ``app.paths`` and ``app.settings``.

All filesystem writes go to temporary directories; ``TYPEBOARD_USER_DIR`` is
patched per-test so the real user profile is never touched.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import paths as paths_module  # noqa: E402
from app.paths import (  # noqa: E402
    AppPaths,
    bundle_dir,
    ensure_user_directories,
    resolve_paths,
    restore_bundled_file,
    user_data_root,
)
from app.settings import (  # noqa: E402
    BUILTIN_DEFAULTS,
    Settings,
    load_default_config,
    load_settings,
    validate_settings,
)


class TempUserDirMixin(unittest.TestCase):
    """Create a temp directory and point TYPEBOARD_USER_DIR at it for each test."""

    def setUp(self) -> None:
        super().setUp()
        self._temp = tempfile.TemporaryDirectory(prefix="typeboard-test-")
        self.addCleanup(self._temp.cleanup)
        self.temp_root = Path(self._temp.name).resolve()
        patcher = mock.patch.dict(
            os.environ,
            {"TYPEBOARD_USER_DIR": str(self.temp_root / "user")},
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def make_fake_bundle(self, files: dict[str, str] | None = None) -> Path:
        bundle = self.temp_root / "bundle"
        data_dir = bundle / "data"
        data_dir.mkdir(parents=True, exist_ok=True)
        (bundle / "models").mkdir(parents=True, exist_ok=True)
        (bundle / "config.json").write_text(
            json.dumps(BUILTIN_DEFAULTS), encoding="utf-8"
        )
        payload = {
            "corpus.txt": "Hello world.\nThis is a tiny test corpus.\n",
            "dictionary.txt": "hello\nworld\nthis\nis\na\ntiny\ntest\ncorpus\n",
            "knowledge_base.json": '{"schema_version": 1, "categories": [], "rules": []}\n',
        }
        if files:
            payload.update(files)
        for name, content in payload.items():
            (data_dir / name).write_text(content, encoding="utf-8")
        return bundle


class UserDataRootTests(TempUserDirMixin):
    def test_env_override_wins_and_is_resolved(self) -> None:
        override = self.temp_root / "custom" / ".." / "custom-user"
        with mock.patch.dict(os.environ, {"TYPEBOARD_USER_DIR": str(override)}):
            self.assertEqual(user_data_root(), override.resolve())
            self.assertEqual(resolve_paths().user, override.resolve())

    def test_env_override_precedence_over_localappdata(self) -> None:
        with mock.patch.dict(
            os.environ,
            {
                "TYPEBOARD_USER_DIR": str(self.temp_root / "override"),
                "LOCALAPPDATA": str(self.temp_root / "localappdata"),
            },
        ):
            self.assertEqual(user_data_root(), (self.temp_root / "override").resolve())

    @unittest.skipUnless(os.name == "nt", "Windows LOCALAPPDATA layout test")
    def test_windows_default_uses_localappdata(self) -> None:
        local = self.temp_root / "localappdata"
        with mock.patch.dict(
            os.environ,
            {"TYPEBOARD_USER_DIR": "", "LOCALAPPDATA": str(local)},
        ):
            self.assertEqual(user_data_root(), local / "TypeBoard")
            self.assertEqual(resolve_paths().user, local / "TypeBoard")


class BundleDirTests(TempUserDirMixin):
    def test_bundle_dir_resolves_project_from_source(self) -> None:
        resolved = bundle_dir()
        self.assertEqual(resolved, ROOT)
        self.assertTrue((resolved / "config.json").is_file())
        self.assertTrue((resolved / "data").is_dir())
        self.assertTrue((resolved / "models").is_dir())

    def test_bundle_dir_uses_meipass_when_frozen(self) -> None:
        fake_meipass = self.temp_root / "meipass"
        with mock.patch.object(sys, "frozen", True, create=True), mock.patch.object(
            sys, "_MEIPASS", str(fake_meipass), create=True
        ):
            self.assertEqual(bundle_dir(), fake_meipass)
            self.assertEqual(resolve_paths().bundle, fake_meipass)
        # Patch removes the temporary attributes again.
        self.assertFalse(hasattr(sys, "_MEIPASS"))

    def test_resolve_paths_combines_bundle_and_user(self) -> None:
        resolved = resolve_paths()
        self.assertIsInstance(resolved, AppPaths)
        self.assertEqual(resolved.bundle, ROOT)
        self.assertEqual(resolved.user, user_data_root())
        self.assertEqual(resolved.bundled_data_dir, ROOT / "data")
        self.assertEqual(resolved.bundled_models_dir, ROOT / "models")
        self.assertEqual(resolved.bundled_config, ROOT / "config.json")
        self.assertEqual(resolved.user_data_dir, resolved.user / "data")
        self.assertEqual(resolved.user_models_dir, resolved.user / "models")
        self.assertEqual(resolved.user_corpus_dir, resolved.user / "corpus" / "imported")
        self.assertEqual(resolved.logs_dir, resolved.user / "logs")
        self.assertEqual(resolved.settings_file, resolved.user / "settings.json")
        self.assertEqual(resolved.log_file, resolved.user / "logs" / "typeboard.log")
        self.assertEqual(
            resolved.user_knowledge_base, resolved.user / "data" / "knowledge_base.json"
        )
        self.assertEqual(
            resolved.user_corpus_file, resolved.user / "data" / "corpus.txt"
        )
        self.assertEqual(
            resolved.user_dictionary_file, resolved.user / "data" / "dictionary.txt"
        )
        self.assertEqual(
            resolved.model_candidates(), [resolved.user_models_dir, resolved.bundled_models_dir]
        )


class EnsureUserDirectoriesTests(TempUserDirMixin):
    def test_creates_directories_and_copies_defaults(self) -> None:
        bundle = self.make_fake_bundle()
        paths = AppPaths(bundle=bundle, user=self.temp_root / "fresh-user")

        ensure_user_directories(paths)

        for directory in (
            paths.user,
            paths.user_data_dir,
            paths.user_models_dir,
            paths.user_corpus_dir,
            paths.logs_dir,
        ):
            self.assertTrue(directory.is_dir(), f"missing directory {directory}")
        for bundled_name, destination in (
            ("corpus.txt", paths.user_corpus_file),
            ("dictionary.txt", paths.user_dictionary_file),
            ("knowledge_base.json", paths.user_knowledge_base),
        ):
            self.assertTrue(destination.is_file(), f"missing copy {destination}")
            self.assertEqual(
                destination.read_text(encoding="utf-8"),
                (bundle / "data" / bundled_name).read_text(encoding="utf-8"),
            )
        # Nothing is copied into the model directory by default.
        self.assertEqual(list(paths.user_models_dir.iterdir()), [])

    def test_does_not_overwrite_existing_user_files(self) -> None:
        bundle = self.make_fake_bundle()
        paths = AppPaths(bundle=bundle, user=self.temp_root / "existing-user")
        ensure_user_directories(paths)
        custom = "My custom knowledge base content\n"
        paths.user_knowledge_base.write_text(custom, encoding="utf-8")

        ensure_user_directories(paths)

        self.assertEqual(paths.user_knowledge_base.read_text(encoding="utf-8"), custom)
        self.assertEqual(
            paths.user_dictionary_file.read_text(encoding="utf-8"),
            (bundle / "data" / "dictionary.txt").read_text(encoding="utf-8"),
        )

    def test_missing_bundled_defaults_are_skipped_gracefully(self) -> None:
        bundle = self.make_fake_bundle()
        (bundle / "data" / "corpus.txt").unlink()
        (bundle / "data" / "dictionary.txt").unlink()
        paths = AppPaths(bundle=bundle, user=self.temp_root / "partial-user")

        ensure_user_directories(paths)

        self.assertTrue(paths.user_data_dir.is_dir())
        self.assertFalse(paths.user_corpus_file.exists())
        self.assertFalse(paths.user_dictionary_file.exists())
        self.assertTrue(paths.user_knowledge_base.is_file())

    def test_ensure_user_directories_uses_real_bundled_defaults(self) -> None:
        paths = AppPaths(bundle=ROOT, user=user_data_root())
        ensure_user_directories(paths)
        self.assertTrue(paths.user_corpus_file.is_file())
        self.assertTrue(paths.user_dictionary_file.is_file())
        self.assertTrue(paths.user_knowledge_base.is_file())
        self.assertEqual(
            paths.user_knowledge_base.read_bytes(),
            (ROOT / "data" / "knowledge_base.json").read_bytes(),
        )


class RestoreBundledFileTests(TempUserDirMixin):
    def test_restore_repairs_modified_file(self) -> None:
        bundle = self.make_fake_bundle()
        paths = AppPaths(bundle=bundle, user=self.temp_root / "restore-user")
        ensure_user_directories(paths)
        paths.user_knowledge_base.write_text("{ broken json", encoding="utf-8")
        paths.user_corpus_file.write_text("user edits", encoding="utf-8")

        self.assertTrue(restore_bundled_file(paths, "knowledge_base.json"))
        self.assertEqual(
            paths.user_knowledge_base.read_text(encoding="utf-8"),
            (bundle / "data" / "knowledge_base.json").read_text(encoding="utf-8"),
        )
        # Only the requested file is restored.
        self.assertEqual(paths.user_corpus_file.read_text(encoding="utf-8"), "user edits")

        self.assertTrue(restore_bundled_file(paths, "corpus.txt"))
        self.assertEqual(
            paths.user_corpus_file.read_text(encoding="utf-8"),
            (bundle / "data" / "corpus.txt").read_text(encoding="utf-8"),
        )

    def test_restore_recreates_missing_user_directories(self) -> None:
        bundle = self.make_fake_bundle()
        paths = AppPaths(bundle=bundle, user=self.temp_root / "never-created")
        self.assertTrue(restore_bundled_file(paths, "dictionary.txt"))
        self.assertEqual(
            paths.user_dictionary_file.read_text(encoding="utf-8"),
            (bundle / "data" / "dictionary.txt").read_text(encoding="utf-8"),
        )

    def test_restore_returns_false_for_unknown_or_missing_source(self) -> None:
        bundle = self.make_fake_bundle()
        paths = AppPaths(bundle=bundle, user=self.temp_root / "restore-false")
        self.assertFalse(restore_bundled_file(paths, "settings.json"))
        self.assertFalse(restore_bundled_file(paths, "model_meta.json"))
        (bundle / "data" / "corpus.txt").unlink()
        self.assertFalse(restore_bundled_file(paths, "corpus.txt"))


class ValidateSettingsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.defaults = load_default_config(AppPaths(bundle=ROOT, user=Path("unused")))

    def test_defaults_and_cleaned_output_types(self) -> None:
        cleaned = validate_settings({}, self.defaults)
        self.assertEqual(
            cleaned,
            {
                "context_length": 3,
                "top_k": 3,
                "warn_min_severity": 1,
                "block_min_severity": 4,
            },
        )
        for value in cleaned.values():
            self.assertIsInstance(value, int)

    def test_context_length_range_is_one_to_eight(self) -> None:
        for value in (1, 8):
            with self.subTest(value=value):
                self.assertEqual(
                    validate_settings({"context_length": value}, self.defaults)["context_length"],
                    value,
                )
        for bad in (0, 9, -1, 100, True, 2.5, "abc", None):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    validate_settings({"context_length": bad}, self.defaults)

    def test_top_k_range_is_one_to_ten(self) -> None:
        for value in (1, 10, 3):
            with self.subTest(value=value):
                self.assertEqual(
                    validate_settings({"top_k": value}, self.defaults)["top_k"], value
                )
        for bad in (0, 11, -5, False, 1.5, "many"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    validate_settings({"top_k": bad}, self.defaults)

    def test_severity_thresholds_range_one_to_five(self) -> None:
        cleaned = validate_settings(
            {"warn_min_severity": 2, "block_min_severity": 5}, self.defaults
        )
        self.assertEqual(cleaned["warn_min_severity"], 2)
        self.assertEqual(cleaned["block_min_severity"], 5)
        for key in ("warn_min_severity", "block_min_severity"):
            for bad in (0, 6, -2, True, 2.5, "high"):
                with self.subTest(key=key, bad=bad):
                    payload = {"warn_min_severity": 1, "block_min_severity": 4, key: bad}
                    with self.assertRaises(ValueError):
                        validate_settings(payload, self.defaults)

    def test_warn_must_not_exceed_block(self) -> None:
        with self.assertRaisesRegex(ValueError, "warn_min_severity cannot be greater"):
            validate_settings(
                {"warn_min_severity": 4, "block_min_severity": 3}, self.defaults
            )
        # Equal thresholds are valid: severity >= block is checked first (BLOCK).
        equal = validate_settings(
            {"warn_min_severity": 3, "block_min_severity": 3}, self.defaults
        )
        self.assertEqual(equal["warn_min_severity"], 3)
        self.assertEqual(equal["block_min_severity"], 3)


class SettingsPersistenceTests(TempUserDirMixin):
    def _paths(self, bundle: Path | None = None) -> AppPaths:
        return AppPaths(bundle=bundle or ROOT, user=user_data_root())

    def test_default_config_loads_real_bundle(self) -> None:
        config = load_default_config(self._paths())
        self.assertEqual(config["app_name"], "TypeBoard")
        self.assertEqual(config["model"]["context_length"], 3)
        self.assertEqual(config["prediction"]["top_k"], 3)

    def test_default_config_falls_back_when_bundle_config_missing_or_corrupt(self) -> None:
        missing_bundle = self.temp_root / "no-config-bundle"
        missing_bundle.mkdir()
        defaults = load_default_config(self._paths(missing_bundle))
        self.assertEqual(defaults, BUILTIN_DEFAULTS)
        self.assertEqual(defaults["app_name"], "TypeBoard")

        corrupt_bundle = self.temp_root / "corrupt-config-bundle"
        corrupt_bundle.mkdir()
        (corrupt_bundle / "config.json").write_text("{not valid json", encoding="utf-8")
        self.assertEqual(load_default_config(self._paths(corrupt_bundle)), BUILTIN_DEFAULTS)

    def test_load_settings_without_file_uses_config_defaults(self) -> None:
        settings = load_settings(self._paths())
        self.assertEqual(settings.context_length, 3)
        self.assertEqual(settings.top_k, 3)
        self.assertEqual(settings.warn_min_severity, 1)
        self.assertEqual(settings.block_min_severity, 4)
        self.assertEqual(settings.defaults["app_name"], "TypeBoard")
        self.assertFalse(self._paths().settings_file.exists())

    def test_save_and_load_round_trip(self) -> None:
        paths = self._paths()
        settings = load_settings(paths)
        settings.update(
            context_length=5, top_k=6, warn_min_severity=2, block_min_severity=5
        )
        settings.save()

        self.assertTrue(paths.settings_file.is_file())
        saved = json.loads(paths.settings_file.read_text(encoding="utf-8"))
        self.assertEqual(
            saved,
            {
                "context_length": 5,
                "top_k": 6,
                "warn_min_severity": 2,
                "block_min_severity": 5,
            },
        )

        reloaded = load_settings(paths)
        self.assertEqual(reloaded.context_length, 5)
        self.assertEqual(reloaded.top_k, 6)
        self.assertEqual(reloaded.warn_min_severity, 2)
        self.assertEqual(reloaded.block_min_severity, 5)
        # Immutable hyperparameters still come from the bundled config.
        self.assertEqual(reloaded.model_config["embedding_dim"], 32)
        self.assertEqual(reloaded.defaults["model"]["context_length"], 3)

    def test_save_without_paths_is_noop(self) -> None:
        settings = Settings(defaults=dict(BUILTIN_DEFAULTS))
        settings.context_length = 4
        settings.save()  # Must not raise even though _paths is None.
        self.assertEqual(settings.context_length, 4)

    def test_update_rejects_invalid_values_and_keeps_previous_state(self) -> None:
        settings = load_settings(self._paths())
        with self.assertRaises(ValueError):
            settings.update(context_length=99)
        with self.assertRaises(ValueError):
            settings.update(warn_min_severity=5, block_min_severity=2)
        self.assertEqual(settings.context_length, 3)
        self.assertEqual(settings.warn_min_severity, 1)
        self.assertEqual(settings.block_min_severity, 4)

    def test_corrupted_settings_falls_back_to_defaults(self) -> None:
        paths = self._paths()
        paths.user.mkdir(parents=True, exist_ok=True)
        paths.settings_file.write_text("{ this is not json", encoding="utf-8")
        settings = load_settings(paths)
        self.assertEqual(
            (settings.context_length, settings.top_k, settings.warn_min_severity, settings.block_min_severity),
            (3, 3, 1, 4),
        )

    def test_out_of_range_settings_falls_back_to_defaults(self) -> None:
        paths = self._paths()
        paths.user.mkdir(parents=True, exist_ok=True)
        for payload in (
            {"context_length": 99, "top_k": 0},
            {"context_length": 3, "top_k": 3, "warn_min_severity": 5, "block_min_severity": 2},
            {"context_length": "abc", "top_k": 3, "warn_min_severity": 1, "block_min_severity": 4},
        ):
            with self.subTest(payload=payload):
                paths.settings_file.write_text(json.dumps(payload), encoding="utf-8")
                settings = load_settings(paths)
                self.assertEqual(settings.context_length, 3)
                self.assertEqual(settings.top_k, 3)
                self.assertEqual(settings.warn_min_severity, 1)
                self.assertEqual(settings.block_min_severity, 4)

    def test_non_dict_settings_json_falls_back_to_defaults(self) -> None:
        paths = self._paths()
        paths.user.mkdir(parents=True, exist_ok=True)
        paths.settings_file.write_text("[1, 2, 3]", encoding="utf-8")
        settings = load_settings(paths)
        self.assertEqual(settings.context_length, 3)
        self.assertEqual(settings.top_k, 3)

    def test_json_null_settings_file_falls_back_to_defaults(self) -> None:
        paths = self._paths()
        paths.user.mkdir(parents=True, exist_ok=True)
        paths.settings_file.write_text("null", encoding="utf-8")
        settings = load_settings(paths)
        self.assertEqual(settings.context_length, 3)
        self.assertEqual(settings.block_min_severity, 4)

    def test_model_config_reflects_context_length_without_mutating_defaults(self) -> None:
        paths = self._paths()
        settings = load_settings(paths)
        base_model = dict(settings.defaults["model"])

        settings.update(context_length=7)
        model_config = settings.model_config

        self.assertEqual(settings.context_length, 7)
        self.assertEqual(model_config["context_length"], 7)
        self.assertEqual(model_config["embedding_dim"], base_model["embedding_dim"])
        self.assertEqual(model_config["hidden_dim"], base_model["hidden_dim"])
        self.assertEqual(model_config["batch_size"], base_model["batch_size"])
        self.assertEqual(model_config["learning_rate"], base_model["learning_rate"])
        # Returned mapping is a copy: mutating it must not change defaults.
        model_config["epochs"] = 999
        self.assertEqual(settings.defaults["model"], base_model)
        self.assertEqual(settings.model_config["epochs"], base_model["epochs"])
        self.assertEqual(settings.defaults["model"]["context_length"], 3)

    def test_module_level_helpers_use_patched_environment(self) -> None:
        paths = resolve_paths()
        ensure_user_directories(paths)
        settings = load_settings(paths)
        settings.update(top_k=4)
        settings.save()
        reloaded = load_settings(resolve_paths())
        self.assertEqual(reloaded.top_k, 4)
        # Defaults copied on first launch are present in the overridden user dir.
        self.assertTrue((user_data_root() / "data" / "corpus.txt").is_file())


if __name__ == "__main__":
    unittest.main()
