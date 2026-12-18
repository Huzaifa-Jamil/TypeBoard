"""Unit tests for :mod:`app.knowledge_service` (GUI-facing KB service layer)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.knowledge_service import KnowledgeService  # noqa: E402
from app.paths import AppPaths  # noqa: E402
from app.settings import load_settings  # noqa: E402
from expert_system import (  # noqa: E402
    ModerationResult,
    validate_reasoning_path,
)

BUNDLED_KB = ROOT / "data" / "knowledge_base.json"


class KnowledgeServiceTestBase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp_path = Path(self._tmp.name)
        self.paths = AppPaths(bundle=ROOT, user=self.tmp_path / "user")
        self.settings = load_settings(self.paths)

    def _bundled_text(self) -> str:
        return BUNDLED_KB.read_text(encoding="utf-8")

    def _bundled_data(self) -> dict:
        return json.loads(self._bundled_text())

    def _write_user_kb(self, content: str) -> Path:
        self.paths.user_data_dir.mkdir(parents=True, exist_ok=True)
        self.paths.user_knowledge_base.write_text(content, encoding="utf-8")
        return self.paths.user_knowledge_base

    def _loaded_service(self) -> KnowledgeService:
        service = KnowledgeService(self.paths, self.settings)
        self.assertTrue(service.load())
        return service


class LoadAndStateTests(KnowledgeServiceTestBase):
    def test_first_load_copies_default_and_builds_aligned_state(self) -> None:
        self.assertFalse(self.paths.user_knowledge_base.exists())
        service = KnowledgeService(self.paths, self.settings)

        # Constructor performs no I/O and exposes an empty, safe view.
        self.assertIsNone(service.knowledge_base)
        self.assertIsNone(service.kb)
        self.assertIsNone(service.engine)
        self.assertIsNone(service.graph)
        self.assertIsNone(service.layout)
        self.assertIsNone(service.error)
        self.assertFalse(service.is_fallback)
        self.assertEqual(service.source_path, self.paths.user_knowledge_base)
        self.assertEqual(service.categories, [])
        self.assertEqual(service.rules, [])

        self.assertTrue(service.load())

        # First launch copied the bundled default into user data.
        self.assertTrue(self.paths.user_knowledge_base.exists())
        self.assertEqual(
            self.paths.user_knowledge_base.read_text(encoding="utf-8"),
            self._bundled_text(),
        )
        self.assertTrue(self.paths.user_corpus_file.exists())
        self.assertTrue(self.paths.user_dictionary_file.exists())

        self.assertFalse(service.is_fallback)
        self.assertIsNone(service.error)
        self.assertEqual(service.source_path, self.paths.user_knowledge_base)
        self.assertIsNotNone(service.knowledge_base)
        self.assertIs(service.kb, service.knowledge_base)
        self.assertEqual(service.knowledge_base.source_path, self.paths.user_knowledge_base)

        # Graph stats for the bundled seed knowledge base.
        stats = service.graph.stats()
        self.assertEqual(stats["node_count"], 67)
        self.assertEqual(stats["edge_count"], 118)
        self.assertEqual(service.graph.validate(), [])

        # Layout and engine are built from the same loaded KB/graph.
        self.assertEqual(set(service.layout.positions), set(service.graph.nodes))
        self.assertEqual(len(service.layout), service.graph.node_count)
        self.assertGreater(service.layout.width, 0)
        self.assertGreater(service.layout.height, 0)
        self.assertIs(service.engine.knowledge_base, service.knowledge_base)
        self.assertEqual(service.engine.warn_min_severity, 1)
        self.assertEqual(service.engine.block_min_severity, 4)
        self.assertEqual((service.warn_min_severity, service.block_min_severity), (1, 4))

        self.assertEqual(len(service.categories), 5)
        self.assertEqual(len(service.rules), 7)
        self.assertEqual(service.get_node("input").label, "Input Message")
        self.assertIsNone(service.get_node("does-not-exist"))

    def test_load_copies_default_when_user_dir_exists_but_file_missing(self) -> None:
        self.paths.user_data_dir.mkdir(parents=True, exist_ok=True)
        service = KnowledgeService(self.paths, self.settings)
        self.assertTrue(service.load())
        self.assertTrue(self.paths.user_knowledge_base.exists())
        self.assertEqual(service.graph.node_count, 67)

    def test_analysis_decisions_and_reasoning_path_labels(self) -> None:
        service = self._loaded_service()

        harmless = service.analyze("Hello, how are you doing today?")
        self.assertEqual(harmless.decision, "ALLOW")
        self.assertIsNone(harmless.category)
        self.assertEqual(harmless.severity, 0)
        self.assertEqual(harmless.matched_terms, [])
        self.assertIs(service.last_result, harmless)
        self.assertEqual(validate_reasoning_path(service.graph, harmless.reasoning_path), [])
        self.assertEqual(harmless.reasoning_path[0], "input")
        self.assertEqual(harmless.reasoning_path[-1], "decision:ALLOW")

        harmless_labels = service.reasoning_path_labels(harmless)
        self.assertEqual(len(harmless_labels), len(harmless.reasoning_path))
        self.assertEqual(harmless_labels[0], "Input Message")
        self.assertEqual(harmless_labels[-1], "ALLOW")
        self.assertTrue(all(label for label in harmless_labels))

        # Empty and unrelated messages are safely allowed.
        self.assertEqual(service.analyze("").decision, "ALLOW")
        self.assertEqual(service.analyze("pineapple wizard").decision, "ALLOW")

        insult = service.analyze("You are an idiot")
        self.assertEqual(insult.decision, "WARN")
        self.assertEqual(insult.category, "insult")
        self.assertEqual(insult.severity, 2)
        self.assertEqual(insult.rule_id, "R004")
        self.assertIn("idiot", insult.matched_terms)
        self.assertEqual(insult.reasoning_path[-1], "decision:WARN")
        self.assertEqual(validate_reasoning_path(service.graph, insult.reasoning_path), [])
        insult_labels = service.reasoning_path_labels(insult)
        self.assertEqual(insult_labels[0], "Input Message")
        self.assertEqual(insult_labels[1], "Normalization")
        self.assertEqual(insult_labels[-1], "WARN")
        self.assertIn("Personal Insult", insult_labels)
        self.assertTrue(any("R004" in label for label in insult_labels))
        self.assertIn("you are an idiot", insult_labels)

        threat = service.analyze("I will kill you")
        self.assertEqual(threat.decision, "BLOCK")
        self.assertEqual(threat.category, "threat")
        self.assertEqual(threat.severity, 5)
        self.assertEqual(threat.rule_id, "R001")
        self.assertEqual(threat.reasoning_path[-1], "decision:BLOCK")
        self.assertEqual(validate_reasoning_path(service.graph, threat.reasoning_path), [])
        threat_labels = service.reasoning_path_labels(threat)
        self.assertEqual(threat_labels[0], "Input Message")
        self.assertEqual(threat_labels[-1], "BLOCK")
        self.assertIn("Threat", threat_labels)
        self.assertTrue(any("R001" in label for label in threat_labels))

    def test_reasoning_path_labels_handles_unknown_ids_and_missing_graph(self) -> None:
        service = self._loaded_service()
        fake = ModerationResult(
            decision="WARN",
            reasoning_path=["input", "unknown-node", "decision:WARN"],
        )
        self.assertEqual(
            service.reasoning_path_labels(fake),
            ["Input Message", "unknown-node", "WARN"],
        )
        self.assertEqual(service.reasoning_path_labels(ModerationResult()), [])

        unloaded = KnowledgeService(
            AppPaths(bundle=ROOT, user=self.tmp_path / "other_user"),
            load_settings(AppPaths(bundle=ROOT, user=self.tmp_path / "other_user")),
        )
        self.assertEqual(
            unloaded.reasoning_path_labels(fake),
            ["input", "unknown-node", "decision:WARN"],
        )
        with self.assertRaises(RuntimeError) as ctx:
            unloaded.analyze("hello")
        self.assertIn("knowledge base", str(ctx.exception).lower())


class ThresholdPolicyTests(KnowledgeServiceTestBase):
    def test_set_thresholds_escalates_and_validates(self) -> None:
        service = self._loaded_service()
        self.assertEqual(service.analyze("You are an idiot").decision, "WARN")

        # Block at severity >= 2 escalates the insult warning to BLOCK.
        service.set_thresholds(1, 2)
        self.assertEqual((service.warn_min_severity, service.block_min_severity), (1, 2))
        self.assertEqual(
            (service.engine.warn_min_severity, service.engine.block_min_severity),
            (1, 2),
        )
        escalated = service.analyze("You are an idiot")
        self.assertEqual(escalated.decision, "BLOCK")
        self.assertEqual(escalated.rule_decision, "WARN")
        self.assertEqual(escalated.policy_decision, "BLOCK")
        self.assertEqual(escalated.reasoning_path[-1], "decision:BLOCK")
        self.assertEqual(validate_reasoning_path(service.graph, escalated.reasoning_path), [])
        self.assertEqual(service.reasoning_path_labels(escalated)[-1], "BLOCK")

        # set_thresholds does not save or mutate the settings object.
        self.assertEqual(self.settings.block_min_severity, 4)
        self.assertFalse(self.paths.settings_file.exists())

        # Invalid values raise ValueError and leave prior policy intact.
        for warn, block in [(4, 2), (0, 3), (1, 6), (True, 3), ("bad", 3)]:
            with self.subTest(warn=warn, block=block):
                with self.assertRaises(ValueError):
                    service.set_thresholds(warn, block)
                self.assertEqual(
                    (service.warn_min_severity, service.block_min_severity), (1, 2)
                )
                self.assertEqual(
                    (service.engine.warn_min_severity, service.engine.block_min_severity),
                    (1, 2),
                )

        service.set_thresholds(1, 4)
        self.assertEqual(service.analyze("You are an idiot").decision, "WARN")

    def test_settings_threshold_changes_apply_without_set_thresholds(self) -> None:
        service = self._loaded_service()
        self.assertEqual(service.analyze("You are an idiot").decision, "WARN")

        self.settings.update(block_min_severity=2)
        blocked = service.analyze("You are an idiot")
        self.assertEqual(blocked.decision, "BLOCK")
        self.assertEqual(service.engine.block_min_severity, 2)
        self.assertEqual(service.block_min_severity, 2)

        self.settings.update(warn_min_severity=1, block_min_severity=4)
        self.assertEqual(service.analyze("You are an idiot").decision, "WARN")
        self.assertEqual(service.block_min_severity, 4)

        # An explicit set_thresholds call is not immediately overwritten by
        # unchanged settings, but a later settings edit is observed again.
        self.settings.update(block_min_severity=5)
        service.set_thresholds(1, 2)
        self.assertEqual(service.analyze("You are an idiot").decision, "BLOCK")
        self.assertEqual(self.settings.block_min_severity, 5)
        self.settings.update(block_min_severity=4)
        self.assertEqual(service.analyze("You are an idiot").decision, "WARN")


class FailureHandlingTests(KnowledgeServiceTestBase):
    def test_malformed_json_load_uses_fallback_and_reports_helpful_error(self) -> None:
        broken = '{"schema_version": 1, "categories": ['
        self._write_user_kb(broken)
        service = KnowledgeService(self.paths, self.settings)

        with self.assertLogs("typeboard.kb", level="WARNING") as captured:
            ok = service.load()

        self.assertFalse(ok)
        self.assertTrue(service.is_fallback)
        self.assertIsNotNone(service.error)
        self.assertIn(str(self.paths.user_knowledge_base), service.error)
        self.assertIn("Invalid JSON", service.error)
        self.assertIn("line", service.error.lower())
        self.assertIn("bundled", service.error.lower())
        self.assertTrue(
            any("Invalid JSON" in line for line in captured.output), captured.output
        )

        # Fallback is read-only: the user file is untouched.
        self.assertEqual(
            self.paths.user_knowledge_base.read_text(encoding="utf-8"), broken
        )
        self.assertEqual(
            service.source_path, self.paths.bundled_data_dir / "knowledge_base.json"
        )
        self.assertIsNotNone(service.knowledge_base)
        self.assertIsNotNone(service.engine)
        self.assertIsNotNone(service.graph)
        self.assertIsNotNone(service.layout)
        self.assertEqual(service.graph.stats()["node_count"], 67)
        self.assertEqual(service.graph.stats()["edge_count"], 118)
        self.assertEqual(set(service.layout.positions), set(service.graph.nodes))

        # Fallback keeps the expert system usable.
        self.assertEqual(service.analyze("I will kill you").decision, "BLOCK")
        self.assertEqual(service.analyze("Hello there").decision, "ALLOW")

        # Repairing the user file and reloading leaves fallback mode.
        self._write_user_kb(self._bundled_text())
        self.assertTrue(service.reload())
        self.assertFalse(service.is_fallback)
        self.assertIsNone(service.error)
        self.assertEqual(service.source_path, self.paths.user_knowledge_base)

    def test_invalid_schema_load_falls_back_and_restore_defaults_repairs(self) -> None:
        data = self._bundled_data()
        data["categories"][0]["severity"] = 9
        self._write_user_kb(json.dumps(data, indent=2))
        service = KnowledgeService(self.paths, self.settings)

        with self.assertLogs("typeboard.kb", level="WARNING") as captured:
            ok = service.load()

        self.assertFalse(ok)
        self.assertTrue(service.is_fallback)
        self.assertIn("severity", service.error)
        self.assertIn(str(self.paths.user_knowledge_base), service.error)
        self.assertTrue(
            any("severity" in line for line in captured.output), captured.output
        )
        self.assertEqual(service.graph.stats()["node_count"], 67)
        self.assertEqual(service.analyze("damn").decision, "WARN")

        self.assertTrue(service.restore_defaults())
        self.assertFalse(service.is_fallback)
        self.assertIsNone(service.error)
        self.assertEqual(
            self.paths.user_knowledge_base.read_text(encoding="utf-8"),
            self._bundled_text(),
        )
        self.assertEqual(service.source_path, self.paths.user_knowledge_base)
        self.assertEqual(service.graph.stats()["node_count"], 67)
        self.assertEqual(service.analyze("I will kill you").decision, "BLOCK")

    def test_reload_malformed_preserves_previous_working_state(self) -> None:
        service = self._loaded_service()
        old_kb = service.knowledge_base
        old_engine = service.engine
        old_graph = service.graph
        old_layout = service.layout

        self._write_user_kb("{ this is not valid json")
        with self.assertLogs("typeboard.kb", level="WARNING") as captured:
            ok = service.reload()

        self.assertFalse(ok)
        self.assertIsNotNone(service.error)
        self.assertIn(str(self.paths.user_knowledge_base), service.error)
        self.assertIn("line", service.error.lower())
        self.assertTrue(
            any("line" in line.lower() for line in captured.output), captured.output
        )
        self.assertIs(service.knowledge_base, old_kb)
        self.assertIs(service.engine, old_engine)
        self.assertIs(service.graph, old_graph)
        self.assertIs(service.layout, old_layout)
        self.assertFalse(service.is_fallback)
        self.assertEqual(service.source_path, self.paths.user_knowledge_base)
        self.assertEqual(service.graph.stats()["node_count"], 67)
        self.assertEqual(service.graph.stats()["edge_count"], 118)

        # The previous knowledge base still analyzes messages.
        self.assertEqual(service.analyze("I will kill you").decision, "BLOCK")
        self.assertEqual(service.analyze("hello friend").decision, "ALLOW")
        self.assertEqual(service.analyze("You are an idiot").decision, "WARN")

        # Valid JSON with invalid schema is also rejected without losing state.
        bad_schema = self._bundled_data()
        bad_schema.pop("rules")
        self._write_user_kb(json.dumps(bad_schema))
        with self.assertLogs("typeboard.kb", level="WARNING") as captured:
            self.assertFalse(service.reload())
        self.assertIn("rules", service.error)
        self.assertTrue(
            any("rules" in line for line in captured.output), captured.output
        )
        self.assertIs(service.knowledge_base, old_kb)
        self.assertIs(service.engine, old_engine)
        self.assertIs(service.graph, old_graph)
        self.assertIs(service.layout, old_layout)
        self.assertEqual(service.analyze("damn").decision, "WARN")

        # A valid repair replaces every component and clears the error.
        self._write_user_kb(self._bundled_text())
        self.assertTrue(service.reload())
        self.assertIsNone(service.error)
        self.assertFalse(service.is_fallback)
        self.assertIsNot(service.knowledge_base, old_kb)
        self.assertIsNot(service.engine, old_engine)
        self.assertIsNot(service.graph, old_graph)
        self.assertIsNot(service.layout, old_layout)
        self.assertEqual(service.graph.stats()["node_count"], 67)
        self.assertEqual(service.analyze("I will kill you").decision, "BLOCK")

    def test_reload_without_previous_state_behaves_like_load(self) -> None:
        service = KnowledgeService(self.paths, self.settings)
        self.assertTrue(service.reload())
        self.assertTrue(self.paths.user_knowledge_base.exists())
        self.assertEqual(service.graph.stats()["node_count"], 67)

    def test_bundled_fallback_also_missing_never_crashes(self) -> None:
        missing_bundle = self.tmp_path / "missing_bundle"
        paths = AppPaths(bundle=missing_bundle, user=self.tmp_path / "user_fail")
        settings = load_settings(paths)
        service = KnowledgeService(paths, settings)

        with self.assertLogs("typeboard.kb", level="WARNING"):
            ok = service.load()

        self.assertFalse(ok)
        self.assertFalse(service.is_fallback)
        self.assertIsNone(service.knowledge_base)
        self.assertIsNone(service.kb)
        self.assertIsNone(service.engine)
        self.assertIsNone(service.graph)
        self.assertIsNone(service.layout)
        self.assertEqual(service.categories, [])
        self.assertEqual(service.rules, [])
        self.assertIsNotNone(service.error)
        self.assertIn(str(paths.user_knowledge_base), service.error)
        self.assertIn("bundled", service.error.lower())

        with self.assertRaises(RuntimeError):
            service.analyze("hello")
        self.assertEqual(
            service.reasoning_path_labels(
                ModerationResult(reasoning_path=["input", "decision:ALLOW"])
            ),
            ["input", "decision:ALLOW"],
        )

        # restore_defaults reports failure instead of raising.
        with self.assertLogs("typeboard.kb", level="WARNING") as captured:
            self.assertFalse(service.restore_defaults())
        self.assertIsNotNone(service.error)
        self.assertIn("bundled", service.error.lower())
        self.assertTrue(
            any("missing" in line.lower() for line in captured.output), captured.output
        )

        # Thresholds can still be validated and stored without an engine.
        service.set_thresholds(2, 5)
        self.assertEqual((service.warn_min_severity, service.block_min_severity), (2, 5))
        with self.assertRaises(ValueError):
            service.set_thresholds(5, 2)


class UserEditReloadTests(KnowledgeServiceTestBase):
    def test_user_kb_edit_reload_updates_rules_categories_and_graph(self) -> None:
        service = self._loaded_service()
        old_kb = service.knowledge_base
        old_engine = service.engine
        old_graph = service.graph
        old_layout = service.layout
        self.assertEqual(old_graph.stats()["node_count"], 67)
        self.assertEqual(old_graph.stats()["edge_count"], 118)

        data = self._bundled_data()
        marker = "CUSTOM EXPLANATION MARKER: locally edited insult explanation."
        for rule in data["rules"]:
            if rule["id"] == "R004":
                rule["explanation"] = marker
        data["categories"].append(
            {
                "id": "custom_fruit",
                "label": "Custom Fruit",
                "description": "Category added by a local edit in the test.",
                "severity": 2,
                "default_action": "WARN",
                "terms": ["pineapple"],
            }
        )
        data["rules"].append(
            {
                "id": "R100",
                "name": "Custom fruit warning",
                "priority": 65,
                "conditions": [
                    {
                        "fact": "category_detected",
                        "operator": "contains",
                        "value": "custom_fruit",
                    }
                ],
                "action": "WARN",
                "explanation": "The message matched the locally added custom fruit category.",
            }
        )
        self._write_user_kb(json.dumps(data, indent=2))

        self.assertTrue(service.reload())

        self.assertIsNone(service.error)
        self.assertFalse(service.is_fallback)
        self.assertEqual(service.source_path, self.paths.user_knowledge_base)
        self.assertIsNot(service.knowledge_base, old_kb)
        self.assertIsNot(service.engine, old_engine)
        self.assertIsNot(service.graph, old_graph)
        self.assertIsNot(service.layout, old_layout)
        self.assertIs(service.engine.knowledge_base, service.knowledge_base)

        # Categories/rules properties reflect the edited JSON.
        self.assertEqual(len(service.categories), 6)
        self.assertIn("custom_fruit", [category.id for category in service.categories])
        self.assertEqual(len(service.rules), 8)
        self.assertIn("R100", [rule.id for rule in service.rules])
        r004 = next(rule for rule in service.rules if rule.id == "R004")
        self.assertEqual(r004.explanation, marker)

        # Graph and layout were rebuilt from the edited KB (no stale graph).
        self.assertEqual(service.graph.stats()["node_count"], 70)
        self.assertEqual(service.graph.stats()["edge_count"], 122)
        for node_id in ["category:custom_fruit", "term:pineapple", "rule:R100"]:
            self.assertTrue(service.graph.has_node(node_id), node_id)
        self.assertTrue(service.graph.has_edge("normalization", "term:pineapple"))
        self.assertTrue(service.graph.has_edge("term:pineapple", "category:custom_fruit"))
        self.assertTrue(service.graph.has_edge("category:custom_fruit", "rule:R100"))
        self.assertTrue(service.graph.has_edge("rule:R100", "inference"))
        self.assertEqual(set(service.layout.positions), set(service.graph.nodes))
        self.assertEqual(len(service.layout), 70)

        # The previous graph object was not mutated by the reload.
        self.assertEqual(old_graph.stats()["node_count"], 67)
        self.assertEqual(old_graph.stats()["edge_count"], 118)
        self.assertFalse(old_graph.has_node("category:custom_fruit"))
        self.assertFalse(old_graph.has_node("term:pineapple"))
        self.assertFalse(old_graph.has_node("rule:R100"))

        # The new KB is active in the engine.
        custom = service.analyze("I love pineapple")
        self.assertEqual(custom.decision, "WARN")
        self.assertEqual(custom.category, "custom_fruit")
        self.assertEqual(custom.rule_id, "R100")
        self.assertEqual(validate_reasoning_path(service.graph, custom.reasoning_path), [])
        custom_labels = service.reasoning_path_labels(custom)
        self.assertIn("Custom Fruit", custom_labels)
        self.assertEqual(custom_labels[-1], "WARN")

        insult = service.analyze("You are an idiot")
        self.assertEqual(insult.decision, "WARN")
        self.assertIn(marker, insult.explanation)
        self.assertEqual(validate_reasoning_path(service.graph, insult.reasoning_path), [])

        # Unknown/new terms still behave as allow for unaffected messages.
        self.assertEqual(service.analyze("Have a nice day").decision, "ALLOW")


if __name__ == "__main__":
    unittest.main()
