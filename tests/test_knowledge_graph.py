"""Unit tests for the TypeBoard knowledge graph, BFS, and layered layout."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from expert_system import (  # noqa: E402
    DuplicateEdgeError,
    DuplicateNodeError,
    InferenceEngine,
    KnowledgeBase,
    KnowledgeGraph,
    MissingNodeError,
    build_knowledge_graph,
    category_node_id,
    compute_layout,
    decision_node_id,
    layout_graph,
    rule_node_id,
    term_node_id,
    validate_reasoning_path,
)
from expert_system.knowledge_graph import Edge  # noqa: E402

KB_PATH = ROOT / "data" / "knowledge_base.json"


class KnowledgeGraphBuildTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.kb = KnowledgeBase.load(KB_PATH)
        cls.graph = build_knowledge_graph(cls.kb)

    def test_graph_is_generated_from_json_with_expected_counts(self) -> None:
        stats = self.graph.stats()
        # 1 input + 1 normalization + 1 inference + 3 decisions + 5 categories
        # + 49 terms + 7 rules = 67 nodes.
        self.assertEqual(stats["node_count"], 67)
        self.assertEqual(stats["node_types"]["term"], 49)
        self.assertEqual(stats["node_types"]["category"], 5)
        self.assertEqual(stats["node_types"]["rule"], 7)
        self.assertEqual(stats["node_types"]["decision"], 3)
        self.assertEqual(stats["node_types"]["input"], 1)
        self.assertEqual(stats["node_types"]["normalization"], 1)
        self.assertEqual(stats["node_types"]["inference"], 1)
        self.assertEqual(stats["edge_count"], 118)
        self.assertTrue(self.graph.is_valid)
        self.assertEqual(self.graph.validate(), [])
        self.graph.assert_valid()

    def test_required_nodes_and_relationships_exist(self) -> None:
        g = self.graph
        for node_id in [
            "input",
            "normalization",
            "inference",
            "decision:ALLOW",
            "decision:WARN",
            "decision:BLOCK",
            category_node_id("threat"),
            term_node_id("i will kill you"),
            rule_node_id("R001"),
        ]:
            self.assertTrue(g.has_node(node_id), node_id)

        self.assertTrue(g.has_edge("input", "normalization"))
        self.assertTrue(g.has_edge("normalization", "term:i_will_kill_you"))
        self.assertTrue(g.has_edge("term:i_will_kill_you", "category:threat"))
        self.assertTrue(g.has_edge("category:threat", "rule:R001"))
        self.assertTrue(g.has_edge("rule:R001", "inference"))
        self.assertTrue(g.has_edge("inference", "decision:BLOCK"))
        self.assertTrue(g.has_edge("normalization", "rule:R900"))

        # Combined rule R006 is linked from both insult and profanity categories.
        self.assertTrue(g.has_edge("category:insult", "rule:R006"))
        self.assertTrue(g.has_edge("category:profanity", "rule:R006"))

        # Edges are directed: term -> category exists, category -> term does not.
        self.assertFalse(g.has_edge("category:threat", "term:i_will_kill_you"))

    def test_node_details_metadata(self) -> None:
        rule_node = self.graph.require_node("rule:R001")
        self.assertEqual(rule_node.type, "rule")
        self.assertEqual(rule_node.metadata["priority"], 100)
        self.assertEqual(rule_node.metadata["action"], "BLOCK")
        self.assertIn("IF", rule_node.metadata["rule_text"])

        term_node = self.graph.require_node("term:you_are_pathetic")
        self.assertEqual(term_node.metadata["category_id"], "harassment")
        self.assertTrue(term_node.metadata["is_phrase"])

        category_node = self.graph.require_node("category:threat")
        self.assertEqual(category_node.metadata["severity"], 5)
        self.assertEqual(category_node.metadata["default_action"], "BLOCK")

    def test_knowledge_base_build_graph_helper_matches(self) -> None:
        other = self.kb.build_graph()
        self.assertEqual(other.stats(), self.graph.stats())
        self.assertEqual(other.to_dict(), self.graph.to_dict())

    def test_to_dict_is_json_serializable(self) -> None:
        payload = self.graph.to_dict()
        encoded = json.dumps(payload)
        self.assertGreater(len(encoded), 1000)
        self.assertIn("adjacency", payload)
        self.assertEqual(payload["adjacency"]["input"], ["normalization"])

    def test_graph_rebuilt_after_knowledge_base_edit(self) -> None:
        data = json.loads(KB_PATH.read_text(encoding="utf-8"))
        data["categories"].append(
            {
                "id": "spam",
                "label": "Spam",
                "description": "Test category added by a local edit.",
                "severity": 2,
                "default_action": "WARN",
                "terms": ["buy now", "free money"],
            }
        )
        data["rules"].append(
            {
                "id": "R010",
                "name": "Spam warning",
                "priority": 55,
                "conditions": [
                    {"fact": "category_detected", "operator": "contains", "value": "spam"}
                ],
                "action": "WARN",
                "explanation": "The message matched the locally added spam category.",
            }
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "kb.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            kb = KnowledgeBase.load(path)
            graph = build_knowledge_graph(kb)
            self.assertEqual(graph.validate(), [])
            self.assertEqual(graph.stats()["node_count"], 67 + 1 + 2 + 1)
            self.assertEqual(graph.stats()["edge_count"], 118 + 2 * 2 + 1 + 1)
            self.assertTrue(graph.has_node("category:spam"))
            self.assertTrue(graph.has_node("term:buy_now"))
            self.assertTrue(graph.has_node("rule:R010"))
            self.assertTrue(graph.has_edge("category:spam", "rule:R010"))

            engine = InferenceEngine(kb)
            result = engine.analyze_message("buy now")
            self.assertEqual(result.decision, "WARN")
            self.assertEqual(result.rule_id, "R010")
            self.assertEqual(validate_reasoning_path(graph, result.reasoning_path), [])


class KnowledgeGraphStructureTests(unittest.TestCase):
    def setUp(self) -> None:
        self.graph = KnowledgeGraph("Test")
        for node_id, node_type in [
            ("a", "input"),
            ("b", "normalization"),
            ("c", "term"),
            ("d", "category"),
        ]:
            self.graph.add_node(node_id, node_type, node_id.upper())
        self.graph.add_edge("a", "b", "to b")
        self.graph.add_edge("b", "c", "to c")
        self.graph.add_edge("c", "d", "to d")

    def test_add_node_accepts_node_object_and_keywords(self) -> None:
        from expert_system import Node

        g = KnowledgeGraph()
        g.add_node(Node("n1", "input", "Node 1", {"k": 1}))
        g.add_node(node_id="n2", node_type="term", label="Node 2")
        g.add_node("n3", "term", "Node 3", {"x": 2})
        self.assertEqual(len(g), 3)
        self.assertEqual(g.require_node("n1").metadata, {"k": 1})
        self.assertEqual(g.require_node("n3").metadata, {"x": 2})
        self.assertTrue(g.is_valid)

    def test_duplicate_node_raises(self) -> None:
        with self.assertRaises(DuplicateNodeError):
            self.graph.add_node("a", "input", "Again")
        self.assertEqual(len(self.graph), 4)

    def test_add_edge_validates_endpoints(self) -> None:
        with self.assertRaises(MissingNodeError):
            self.graph.add_edge("a", "missing", "bad")
        with self.assertRaises(MissingNodeError):
            self.graph.add_edge("missing", "a", "bad")
        with self.assertRaises(DuplicateEdgeError):
            self.graph.add_edge("a", "b", "to b")
        self.assertEqual(len(self.graph.all_edges()), 3)
        self.assertTrue(self.graph.is_valid)

    def test_neighbors_directions(self) -> None:
        self.assertEqual(self.graph.neighbors("a"), ["b"])
        self.assertEqual(self.graph.neighbors("b", "out"), ["c"])
        self.assertEqual(self.graph.neighbors("b", "in"), ["a"])
        self.assertEqual(self.graph.neighbors("b", "both"), ["c", "a"])
        self.assertEqual(self.graph.neighbors("d", "out"), [])
        with self.assertRaises(MissingNodeError):
            self.graph.neighbors("missing")
        with self.assertRaises(ValueError):
            self.graph.neighbors("a", "sideways")
        self.assertEqual(self.graph.adjacency["a"], ["b"])

    def test_validate_reports_tampered_missing_target_and_duplicate(self) -> None:
        g = KnowledgeGraph()
        g.add_node("a", "input", "A")
        g.add_node("b", "term", "B")
        g.add_edge("a", "b", "rel")
        self.assertEqual(g.validate(), [])
        # Tamper: edge pointing to a missing node.
        g._out_edges["a"].append(Edge("a", "ghost", "broken"))
        issues = g.validate()
        self.assertTrue(any("missing target" in issue for issue in issues), issues)
        g._out_edges["a"].pop()
        # Tamper: duplicate edge in adjacency list.
        g._out_edges["a"].append(Edge("a", "b", "rel"))
        issues = g.validate()
        self.assertTrue(any("duplicate edge" in issue for issue in issues), issues)
        g._out_edges["a"].pop()
        # Tamper: node in adjacency but removed from node table.
        del g.nodes["b"]
        issues = g.validate()
        self.assertTrue(issues)


class BreadthFirstSearchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.kb = KnowledgeBase.load(KB_PATH)
        cls.graph = build_knowledge_graph(cls.kb)

    def test_bfs_visits_all_nodes_from_input(self) -> None:
        order = self.graph.bfs("input")
        self.assertEqual(order[0], "input")
        self.assertEqual(len(order), len(self.graph))
        self.assertEqual(len(set(order)), len(order))

    def test_bfs_returns_valid_directed_path_for_known_match(self) -> None:
        target = term_node_id("you are an idiot")
        path = self.graph.bfs("input", target)
        self.assertEqual(path, ["input", "normalization", target])
        self.assertEqual(validate_reasoning_path(self.graph, path), [])

        rule_path = self.graph.bfs("input", "rule:R004")
        self.assertTrue(rule_path)
        self.assertEqual(rule_path[0], "input")
        self.assertEqual(rule_path[-1], "rule:R004")
        self.assertEqual(validate_reasoning_path(self.graph, rule_path), [])
        self.assertIn("category:insult", rule_path)

        decision_path = self.graph.bfs("input", "decision:BLOCK")
        self.assertTrue(decision_path)
        self.assertEqual(decision_path[-1], "decision:BLOCK")
        self.assertEqual(validate_reasoning_path(self.graph, decision_path), [])

    def test_bfs_unreachable_unknown_and_missing_start(self) -> None:
        self.graph.add_node("isolated", "extra", "Isolated node")
        try:
            self.assertEqual(self.graph.bfs("input", "isolated"), [])
            self.assertIsNone(self.graph.shortest_path("input", "isolated"))
            self.assertEqual(self.graph.bfs("input", "does-not-exist"), [])
        finally:
            # Leave the class-level graph unchanged for other tests.
            self.graph.nodes.pop("isolated")
            self.graph._out_edges.pop("isolated")
            self.graph._in_edges.pop("isolated")
        with self.assertRaises(MissingNodeError):
            self.graph.bfs("does-not-exist")

    def test_bfs_start_equals_target(self) -> None:
        self.assertEqual(self.graph.bfs("input", "input"), ["input"])
        self.assertEqual(self.graph.shortest_path("input", "input"), ["input"])

    def test_bfs_shortest_path_simple_chain(self) -> None:
        g = KnowledgeGraph()
        for name in ["a", "b", "c", "d"]:
            g.add_node(name, "term", name)
        g.add_edge("a", "b", "1")
        g.add_edge("a", "c", "1")
        g.add_edge("b", "d", "1")
        g.add_edge("c", "d", "1")
        self.assertEqual(g.bfs("a", "d"), ["a", "b", "d"])
        self.assertEqual(g.bfs("d", "a"), [])
        self.assertEqual(g.bfs("a"), ["a", "b", "c", "d"])
        self.assertEqual(g.shortest_path("a", "d"), ["a", "b", "d"])
        self.assertIsNone(g.shortest_path("d", "a"))


class ReasoningPathHighlightTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.kb = KnowledgeBase.load(KB_PATH)
        cls.engine = InferenceEngine(cls.kb)
        cls.graph = build_knowledge_graph(cls.kb)

    def test_engine_paths_exist_in_graph_for_all_decisions(self) -> None:
        expected = {
            "Hello, how are you?": "ALLOW",
            "damn": "WARN",
            "I will kill you": "BLOCK",
        }
        for message, decision in expected.items():
            with self.subTest(message=message):
                result = self.engine.analyze_message(message)
                self.assertEqual(result.decision, decision)
                self.assertEqual(validate_reasoning_path(self.graph, result.reasoning_path), [])
                self.assertEqual(result.reasoning_path[-1], decision_node_id(decision))
                for node_id in result.reasoning_path:
                    self.assertTrue(self.graph.has_node(node_id))

    def test_explanation_path_contains_expected_chain(self) -> None:
        result = self.engine.analyze_message("You are an idiot")
        path = result.reasoning_path
        self.assertEqual(
            path,
            [
                "input",
                "normalization",
                "term:you_are_an_idiot",
                "category:insult",
                "rule:R004",
                "inference",
                "decision:WARN",
            ],
        )
        # Human-readable trace mirrors the graph path in the expected order.
        self.assertEqual(result.reasoning_trace[0], "Input Message")
        self.assertEqual(result.reasoning_trace[1], "Normalization")
        self.assertEqual(result.reasoning_trace[2], "Matched 'you are an idiot'")
        self.assertEqual(result.reasoning_trace[3], "Personal Insult")
        self.assertIn("R004", result.reasoning_trace[4])
        self.assertEqual(result.reasoning_trace[-1], "WARN")


class LayoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.kb = KnowledgeBase.load(KB_PATH)
        cls.graph = build_knowledge_graph(cls.kb)
        cls.layout = compute_layout(cls.graph)

    def test_every_node_has_a_position(self) -> None:
        self.assertEqual(set(self.layout.positions), set(self.graph.nodes))
        self.assertEqual(len(self.layout), len(self.graph))
        self.assertIn("input", self.layout)
        self.assertEqual(self.layout["input"], self.layout.positions["input"])
        self.assertEqual(self.layout.bounds, (self.layout.width, self.layout.height))
        self.assertGreater(self.layout.width, 0)
        self.assertGreater(self.layout.height, 0)

    def test_layer_order_matches_node_types(self) -> None:
        self.assertEqual(
            self.layout.layer_types,
            ["input", "normalization", "term", "category", "rule", "inference", "decision"],
        )
        for layer_index, members in enumerate(self.layout.layers):
            for node_id in members:
                self.assertEqual(self.layout.layer_of(node_id), layer_index)

    def test_layers_have_distinct_x_and_ordered_columns(self) -> None:
        xs = []
        for members in self.layout.layers:
            layer_xs = {self.layout[node_id][0] for node_id in members}
            self.assertEqual(len(layer_xs), 1)
            xs.append(next(iter(layer_xs)))
        self.assertEqual(xs, sorted(xs))
        self.assertEqual(len(set(xs)), len(xs))
        # Columns do not overlap horizontally.
        for left, right in zip(xs, xs[1:]):
            self.assertGreaterEqual(right - left, self.layout.node_width)

    def test_nodes_within_a_layer_do_not_overlap(self) -> None:
        min_gap = self.layout.node_height + 1e-6
        for layer_index, members in enumerate(self.layout.layers):
            ys = sorted(self.layout[node_id][1] for node_id in members)
            for top, bottom in zip(ys, ys[1:]):
                self.assertGreaterEqual(bottom - top, min_gap, msg=f"layer {layer_index}")

    def test_all_positions_inside_bounds_with_margin(self) -> None:
        half_w = self.layout.node_width / 2.0
        half_h = self.layout.node_height / 2.0
        for node_id, (x, y) in self.layout.positions.items():
            self.assertGreaterEqual(x - half_w, 0, node_id)
            self.assertGreaterEqual(y - half_h, 0, node_id)
            self.assertLessEqual(x + half_w, self.layout.width, node_id)
            self.assertLessEqual(y + half_h, self.layout.height, node_id)

    def test_layout_is_deterministic(self) -> None:
        again = compute_layout(self.graph)
        self.assertEqual(again.positions, self.layout.positions)
        self.assertEqual(layout_graph(self.graph).positions, self.layout.positions)

    def test_layout_handles_empty_graph(self) -> None:
        layout = compute_layout(KnowledgeGraph("empty"))
        self.assertEqual(len(layout), 0)
        self.assertGreater(layout.width, 0)
        self.assertGreater(layout.height, 0)


if __name__ == "__main__":
    unittest.main()
