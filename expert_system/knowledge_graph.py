"""Knowledge graph data structure, generation, traversal, and layout.

The graph is a real, in-memory directed graph generated from the loaded
knowledge-base JSON, not a decorative image.  It uses an adjacency-list
representation built by hand (no NetworkX or Graphviz).  The module provides:

* :class:`KnowledgeGraph` with ``add_node``, ``add_edge``, ``neighbors``,
  breadth-first search (``bfs``), and graph validation.
* :func:`build_knowledge_graph` which converts a validated knowledge base into
  input, normalization, term, category, rule, inference, and decision nodes
  connected by directed, labelled edges.
* :func:`compute_layout` / :func:`layout_graph`, a deterministic layered
  hierarchical layout with barycenter alignment (no graph-layout library).

Positions returned by the layout are node centre coordinates in pixels; the
Tkinter canvas renderer draws nodes centred at those coordinates.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Iterable, Sequence

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .knowledge_base import KnowledgeBase

__all__ = [
    "NODE_INPUT",
    "NODE_NORMALIZATION",
    "NODE_INFERENCE",
    "NODE_TYPES",
    "DECISION_ACTIONS",
    "decision_node_id",
    "category_node_id",
    "term_node_id",
    "rule_node_id",
    "GraphError",
    "DuplicateNodeError",
    "DuplicateEdgeError",
    "MissingNodeError",
    "GraphValidationError",
    "Node",
    "Edge",
    "KnowledgeGraph",
    "build_knowledge_graph",
    "build_graph_from_knowledge_base",
    "build_graph_from_kb",
    "build_graph",
    "validate_reasoning_path",
    "GraphLayout",
    "compute_layout",
    "layout_graph",
    "layout_knowledge_graph",
    "DEFAULT_LAYER_ORDER",
]

NODE_INPUT = "input"
NODE_NORMALIZATION = "normalization"
NODE_INFERENCE = "inference"

NODE_TYPES: tuple[str, ...] = (
    "input",
    "normalization",
    "term",
    "category",
    "rule",
    "inference",
    "decision",
)

DECISION_ACTIONS: tuple[str, ...] = ("ALLOW", "WARN", "BLOCK")

DEFAULT_LAYER_ORDER: tuple[str, ...] = NODE_TYPES


# ---------------------------------------------------------------------------
# Stable node-ID helpers (shared with the inference engine)
# ---------------------------------------------------------------------------
def decision_node_id(action: str) -> str:
    return f"decision:{action}"


def category_node_id(category_id: str) -> str:
    return f"category:{category_id}"


def rule_node_id(rule_id: str) -> str:
    return f"rule:{rule_id}"


def term_node_id(term_or_tokens: str | Sequence[str]) -> str:
    if isinstance(term_or_tokens, str):
        text = term_or_tokens
    else:
        text = " ".join(term_or_tokens)
    slug = "_".join(text.strip().split())
    return f"term:{slug}"


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------
class GraphError(Exception):
    """Base class for knowledge-graph errors."""


class DuplicateNodeError(GraphError):
    """Raised when adding a node whose ID already exists."""


class DuplicateEdgeError(GraphError):
    """Raised when adding an identical directed edge twice."""


class MissingNodeError(GraphError):
    """Raised when an operation references a node ID that does not exist."""


class GraphValidationError(GraphError):
    """Raised by :meth:`KnowledgeGraph.assert_valid` when issues exist."""

    def __init__(self, issues: Sequence[str]) -> None:
        self.issues = list(issues)
        super().__init__("Invalid knowledge graph: " + "; ".join(self.issues))


# ---------------------------------------------------------------------------
# Graph elements
# ---------------------------------------------------------------------------
@dataclass
class Node:
    """A graph node with a stable ID, type, display label, and metadata."""

    id: str
    type: str
    label: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "type": self.type,
            "label": self.label,
            "metadata": dict(self.metadata),
        }


@dataclass
class Edge:
    """A directed, labelled relationship between two nodes."""

    source: str
    target: str
    label: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def relationship(self) -> str:
        return self.label

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "target": self.target,
            "label": self.label,
            "metadata": dict(self.metadata),
        }


# ---------------------------------------------------------------------------
# Graph structure
# ---------------------------------------------------------------------------
class KnowledgeGraph:
    """Directed graph stored as adjacency lists (``out`` and ``in``)."""

    def __init__(self, name: str = "Knowledge Graph") -> None:
        self.name = name
        self.nodes: dict[str, Node] = {}
        self._out_edges: dict[str, list[Edge]] = {}
        self._in_edges: dict[str, list[Edge]] = {}
        self._edge_keys: set[tuple[str, str, str]] = set()

    # ------------------------------------------------------------------ nodes
    def add_node(
        self,
        node: "Node | str | None" = None,
        node_type: str | None = None,
        label: str | None = None,
        metadata: dict[str, Any] | None = None,
        *,
        node_id: str | None = None,
    ) -> Node:
        """Add a node.

        Accepts either a :class:`Node` instance, or an ID/type/label triple::

            graph.add_node(Node("input", "input", "Input Message"))
            graph.add_node("input", "input", "Input Message", {"note": ...})
            graph.add_node(node_id="input", node_type="input", label="Input")
        """
        if isinstance(node, Node):
            if node_id is not None:
                raise GraphError("Provide either a Node object or node_id, not both")
            new_node = node
        else:
            resolved_id = node if isinstance(node, str) else node_id
            if not isinstance(resolved_id, str) or not resolved_id.strip():
                raise GraphError("Node id must be a non-empty string")
            if not isinstance(node_type, str) or not node_type.strip():
                raise GraphError(f"Node {resolved_id!r} requires a non-empty type")
            resolved_label = label if isinstance(label, str) and label.strip() else resolved_id
            new_node = Node(
                id=resolved_id,
                type=node_type,
                label=resolved_label,
                metadata=dict(metadata or {}),
            )

        if not isinstance(new_node.id, str) or not new_node.id.strip():
            raise GraphError("Node id must be a non-empty string")
        if not isinstance(new_node.type, str) or not new_node.type.strip():
            raise GraphError(f"Node {new_node.id!r} requires a non-empty type")
        if not isinstance(new_node.label, str) or not new_node.label.strip():
            raise GraphError(f"Node {new_node.id!r} requires a non-empty label")
        if new_node.id in self.nodes:
            raise DuplicateNodeError(f"Duplicate node id: {new_node.id!r}")

        if not isinstance(new_node.metadata, dict):
            new_node.metadata = dict(new_node.metadata or {})
        self.nodes[new_node.id] = new_node
        self._out_edges[new_node.id] = []
        self._in_edges[new_node.id] = []
        return new_node

    def has_node(self, node_id: str) -> bool:
        return node_id in self.nodes

    def get_node(self, node_id: str) -> Node | None:
        return self.nodes.get(node_id)

    def require_node(self, node_id: str) -> Node:
        node = self.nodes.get(node_id)
        if node is None:
            raise MissingNodeError(f"Node not found: {node_id!r}")
        return node

    # ------------------------------------------------------------------ edges
    def add_edge(
        self,
        source: "str | Edge",
        target: str | None = None,
        label: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> Edge:
        """Add a directed edge, validating that both endpoint nodes exist."""
        if isinstance(source, Edge):
            if target is not None:
                raise GraphError("Provide either an Edge object or source/target, not both")
            edge = source
        else:
            if not isinstance(source, str) or not isinstance(target, str):
                raise GraphError("Edge source and target must be node ID strings")
            edge = Edge(
                source=source,
                target=target,
                label=label or "",
                metadata=dict(metadata or {}),
            )

        if edge.source not in self.nodes:
            raise MissingNodeError(
                f"Cannot add edge {edge.source!r} -> {edge.target!r}: "
                f"source node {edge.source!r} does not exist"
            )
        if edge.target not in self.nodes:
            raise MissingNodeError(
                f"Cannot add edge {edge.source!r} -> {edge.target!r}: "
                f"target node {edge.target!r} does not exist"
            )
        key = (edge.source, edge.target, edge.label)
        if key in self._edge_keys:
            raise DuplicateEdgeError(
                f"Duplicate edge {edge.source!r} -> {edge.target!r} (label {edge.label!r})"
            )
        self._edge_keys.add(key)
        self._out_edges[edge.source].append(edge)
        self._in_edges[edge.target].append(edge)
        return edge

    def has_edge(self, source: str, target: str, label: str | None = None) -> bool:
        if source not in self._out_edges:
            return False
        for edge in self._out_edges[source]:
            if edge.target == target and (label is None or edge.label == label):
                return True
        return False

    def outgoing_edges(self, node_id: str) -> list[Edge]:
        self.require_node(node_id)
        return list(self._out_edges[node_id])

    def incoming_edges(self, node_id: str) -> list[Edge]:
        self.require_node(node_id)
        return list(self._in_edges[node_id])

    def neighbors(self, node_id: str, direction: str = "out") -> list[str]:
        """Return neighbouring node IDs in insertion order.

        ``direction`` may be ``"out"`` (successors, default), ``"in"``
        (predecessors), or ``"both"``.
        """
        self.require_node(node_id)
        if direction not in ("out", "in", "both"):
            raise ValueError("direction must be 'out', 'in', or 'both'")
        result: list[str] = []
        seen: set[str] = set()
        if direction in ("out", "both"):
            for edge in self._out_edges[node_id]:
                if edge.target not in seen:
                    seen.add(edge.target)
                    result.append(edge.target)
        if direction in ("in", "both"):
            for edge in self._in_edges[node_id]:
                if edge.source not in seen:
                    seen.add(edge.source)
                    result.append(edge.source)
        return result

    @property
    def adjacency(self) -> dict[str, list[str]]:
        """Adjacency-list view: node ID -> list of outgoing neighbour IDs."""
        return {
            node_id: [edge.target for edge in self._out_edges[node_id]]
            for node_id in self.nodes
        }

    # -------------------------------------------------------------- traversal
    def bfs(self, start: str, target: str | None = None) -> list[str]:
        """Breadth-first search using a queue.

        * If ``target`` is given, return the shortest directed path from
          ``start`` to ``target`` as a list of node IDs, or ``[]`` when the
          target is unreachable/unknown.
        * If ``target`` is ``None``, return the BFS visitation order from
          ``start``.
        * An unknown ``start`` node raises :class:`MissingNodeError`.
        """
        self.require_node(start)
        if target is not None and target not in self.nodes:
            return []
        if target is not None and start == target:
            return [start]

        visited: set[str] = {start}
        order: list[str] = [start]
        parent: dict[str, str | None] = {start: None}
        queue: deque[str] = deque([start])

        while queue:
            current = queue.popleft()
            for edge in self._out_edges[current]:
                neighbour = edge.target
                if neighbour in visited:
                    continue
                visited.add(neighbour)
                parent[neighbour] = current
                order.append(neighbour)
                if target is not None and neighbour == target:
                    return self._reconstruct(parent, target)
                queue.append(neighbour)

        if target is not None:
            return []
        return order

    @staticmethod
    def _reconstruct(parent: dict[str, str | None], target: str) -> list[str]:
        path: list[str] = []
        current: str | None = target
        while current is not None:
            path.append(current)
            current = parent[current]
        path.reverse()
        return path

    def shortest_path(self, start: str, target: str) -> list[str] | None:
        """Like :meth:`bfs`, but returns ``None`` when unreachable."""
        path = self.bfs(start, target)
        return path or None

    def reachable_from(self, start: str) -> list[str]:
        """Return nodes reachable from ``start`` in BFS order."""
        return self.bfs(start, None)

    @property
    def node_count(self) -> int:
        return len(self.nodes)

    @property
    def edge_count(self) -> int:
        return sum(len(edges) for edges in self._out_edges.values())

    def layout(self, **kwargs: Any) -> "GraphLayout":
        """Compute and return the layered layout for this graph."""
        return compute_layout(self, **kwargs)

    # ------------------------------------------------------------- validation
    def validate(self) -> list[str]:
        """Return a list of structural problems (empty when the graph is valid)."""
        issues: list[str] = []
        if not isinstance(self.nodes, dict):
            return ["nodes container is not a dictionary"]

        for key, node in self.nodes.items():
            if not isinstance(node, Node):
                issues.append(f"node entry {key!r} is not a Node")
                continue
            if node.id != key:
                issues.append(f"node key {key!r} does not match node.id {node.id!r}")
            if not isinstance(node.id, str) or not node.id.strip():
                issues.append(f"node {key!r} has an empty id")
            if not isinstance(node.type, str) or not node.type.strip():
                issues.append(f"node {key!r} has an empty type")
            if not isinstance(node.label, str) or not node.label.strip():
                issues.append(f"node {key!r} has an empty label")
            if not isinstance(node.metadata, dict):
                issues.append(f"node {key!r} metadata is not a dictionary")

        if set(self._out_edges.keys()) != set(self.nodes.keys()):
            issues.append("outgoing adjacency keys do not match node IDs")
        if set(self._in_edges.keys()) != set(self.nodes.keys()):
            issues.append("incoming adjacency keys do not match node IDs")

        seen_keys: set[tuple[str, str, str]] = set()
        for source, edges in self._out_edges.items():
            for edge in edges:
                if not isinstance(edge, Edge):
                    issues.append(f"non-Edge entry in adjacency list of {source!r}")
                    continue
                if edge.source != source:
                    issues.append(
                        f"edge source mismatch: listed under {source!r} but edge.source is {edge.source!r}"
                    )
                if edge.source not in self.nodes:
                    issues.append(f"edge references missing source node {edge.source!r}")
                if edge.target not in self.nodes:
                    issues.append(
                        f"edge {edge.source!r} -> {edge.target!r} references missing target node"
                    )
                key = (edge.source, edge.target, edge.label)
                if key in seen_keys:
                    issues.append(
                        f"duplicate edge {edge.source!r} -> {edge.target!r} "
                        f"(label {edge.label!r})"
                    )
                seen_keys.add(key)
        if seen_keys != self._edge_keys:
            issues.append("edge key index is out of sync with adjacency lists")

        for target, edges in self._in_edges.items():
            for edge in edges:
                if not isinstance(edge, Edge):
                    issues.append(f"non-Edge entry in incoming adjacency list of {target!r}")
                    continue
                if edge.target != target:
                    issues.append(
                        f"incoming edge target mismatch: listed under {target!r} but edge.target is {edge.target!r}"
                    )
                if edge.source not in self.nodes:
                    issues.append(
                        f"incoming edge {edge.source!r} -> {edge.target!r} references missing source node"
                    )
                if edge.source in self._out_edges and edge not in self._out_edges[edge.source]:
                    issues.append(
                        f"incoming edge {edge.source!r} -> {edge.target!r} missing from outgoing adjacency"
                    )

        for node_id in self._out_edges:
            for edge in self._out_edges[node_id]:
                if edge.target in self._in_edges and edge not in self._in_edges[edge.target]:
                    issues.append(
                        f"outgoing edge {edge.source!r} -> {edge.target!r} missing from incoming adjacency"
                    )

        return issues

    @property
    def is_valid(self) -> bool:
        return not self.validate()

    def assert_valid(self) -> None:
        issues = self.validate()
        if issues:
            raise GraphValidationError(issues)

    # ------------------------------------------------------------------ export
    def all_nodes(self) -> list[Node]:
        return list(self.nodes.values())

    def all_edges(self) -> list[Edge]:
        return [edge for edges in self._out_edges.values() for edge in edges]

    def node_types(self) -> list[str]:
        seen: list[str] = []
        for node in self.nodes.values():
            if node.type not in seen:
                seen.append(node.type)
        return seen

    def stats(self) -> dict[str, Any]:
        type_counts: dict[str, int] = {}
        for node in self.nodes.values():
            type_counts[node.type] = type_counts.get(node.type, 0) + 1
        return {
            "node_count": len(self.nodes),
            "edge_count": len(self.all_edges()),
            "node_types": type_counts,
        }

    def to_dict(self, include_adjacency: bool = True) -> dict[str, Any]:
        data: dict[str, Any] = {
            "name": self.name,
            "nodes": [node.to_dict() for node in self.nodes.values()],
            "edges": [edge.to_dict() for edge in self.all_edges()],
        }
        if include_adjacency:
            data["adjacency"] = self.adjacency
        return data

    def __len__(self) -> int:
        return len(self.nodes)

    def __iter__(self) -> Iterator[str]:
        return iter(self.nodes)

    @classmethod
    def from_knowledge_base(cls, knowledge_base: "KnowledgeBase") -> "KnowledgeGraph":
        return build_knowledge_graph(knowledge_base)


# ---------------------------------------------------------------------------
# Construction from the knowledge base JSON
# ---------------------------------------------------------------------------
def build_knowledge_graph(knowledge_base: "KnowledgeBase") -> KnowledgeGraph:
    """Build the real directed knowledge graph from a validated knowledge base."""
    graph = KnowledgeGraph(name=f"{knowledge_base.name} \u2013 Knowledge Graph")
    normalizer = knowledge_base.build_normalizer()

    # Input and normalization stages.
    graph.add_node(
        NODE_INPUT,
        "input",
        "Input Message",
        {"description": "Original user message (preserved for display)."},
    )
    graph.add_node(
        NODE_NORMALIZATION,
        "normalization",
        "Normalization",
        {
            "description": (
                "Unicode NFKC, case folding, whitespace normalization, "
                "configured obfuscation handling, and tokenization."
            )
        },
    )
    graph.add_node(
        NODE_INFERENCE,
        "inference",
        "Inference Engine",
        {
            "description": (
                "Evaluates IF-THEN rules against extracted facts, resolves "
                "conflicts by priority, and applies severity thresholds."
            )
        },
    )
    graph.add_edge(NODE_INPUT, NODE_NORMALIZATION, "normalizes message")
    graph.add_edge(
        NODE_NORMALIZATION,
        NODE_INFERENCE,
        "extracts facts",
        {"layout_ignore": True},
    )

    # Decision outcomes are always present, even if no rule currently uses one.
    decision_descriptions = {
        "ALLOW": "Message accepted as safe under the configured policy.",
        "WARN": "Message contains lower-severity configured abuse and is warned.",
        "BLOCK": "Message contains high-severity configured abuse and is blocked.",
    }
    for action in DECISION_ACTIONS:
        graph.add_node(
            decision_node_id(action),
            "decision",
            action,
            {"action": action, "description": decision_descriptions[action]},
        )

    # Categories and lexicon terms.
    for category in knowledge_base.categories:
        cat_node_id = category_node_id(category.id)
        graph.add_node(
            cat_node_id,
            "category",
            category.label,
            {
                "category_id": category.id,
                "label": category.label,
                "description": category.description,
                "severity": category.severity,
                "default_action": category.default_action,
                "term_count": len(category.terms),
            },
        )
        for term in category.terms:
            tokens = normalizer.normalize_term(term)
            normalized_term = " ".join(tokens)
            t_node_id = term_node_id(normalized_term)
            if not graph.has_node(t_node_id):
                graph.add_node(
                    t_node_id,
                    "term",
                    term,
                    {
                        "term": term,
                        "normalized_term": normalized_term,
                        "category_id": category.id,
                        "token_length": len(tokens),
                        "is_phrase": len(tokens) > 1,
                    },
                )
            graph.add_edge(
                NODE_NORMALIZATION,
                t_node_id,
                "may match",
                {"layout_ignore": True},
            )
            graph.add_edge(
                t_node_id,
                cat_node_id,
                "belongs to",
                {"category_id": category.id},
            )

    # Rules.
    category_ids = set(knowledge_base.category_ids)
    for rule in knowledge_base.rules:
        r_node_id = rule_node_id(rule.id)
        graph.add_node(
            r_node_id,
            "rule",
            f"{rule.id}: {rule.name}",
            {
                "rule_id": rule.id,
                "name": rule.name,
                "priority": rule.priority,
                "action": rule.action,
                "explanation": rule.explanation,
                "conditions": [condition.to_dict() for condition in rule.conditions],
                "condition_text": rule.condition_text(),
                "rule_text": rule.rule_text(),
            },
        )

        category_refs: list[str] = []
        for condition in rule.conditions:
            if (
                condition.fact in ("category_detected", "categories_detected")
                and condition.operator == "contains"
                and isinstance(condition.value, str)
                and condition.value in category_ids
            ):
                if condition.value not in category_refs:
                    category_refs.append(condition.value)

        for category_ref in category_refs:
            graph.add_edge(
                category_node_id(category_ref),
                r_node_id,
                f"triggers when '{category_ref}' detected",
                {"category_id": category_ref, "rule_id": rule.id},
            )
        if not category_refs:
            graph.add_edge(
                NODE_NORMALIZATION,
                r_node_id,
                "evaluated against extracted facts",
                {"layout_ignore": True},
            )

        graph.add_edge(
            r_node_id,
            NODE_INFERENCE,
            f"fires with priority {rule.priority}",
            {"rule_id": rule.id, "priority": rule.priority},
        )

    # Inference stage derives outcomes.
    for action in DECISION_ACTIONS:
        graph.add_edge(
            NODE_INFERENCE,
            decision_node_id(action),
            f"derives {action}",
            {"action": action},
        )

    graph.assert_valid()
    return graph


build_graph_from_knowledge_base = build_knowledge_graph
build_graph_from_kb = build_knowledge_graph
build_graph = build_knowledge_graph


def validate_reasoning_path(graph: KnowledgeGraph, path: Sequence[str]) -> list[str]:
    """Return a list of problems with an ordered reasoning path (empty if valid)."""
    issues: list[str] = []
    if not path:
        return ["reasoning path is empty"]
    for node_id in path:
        if not graph.has_node(node_id):
            issues.append(f"reasoning path references missing node {node_id!r}")
    for source, target in zip(path, path[1:]):
        if graph.has_node(source) and graph.has_node(target):
            if not graph.has_edge(source, target):
                issues.append(f"reasoning path has no directed edge {source!r} -> {target!r}")
    return issues


# ---------------------------------------------------------------------------
# Layered hierarchical layout (implemented from scratch)
# ---------------------------------------------------------------------------
@dataclass
class GraphLayout(Mapping[str, tuple[float, float]]):
    """Result of :func:`compute_layout`.

    Behaves as a read-only mapping ``node_id -> (x, y)`` of node centre
    coordinates so callers can use either ``layout.positions`` or
    ``layout[node_id]``.
    """

    positions: dict[str, tuple[float, float]]
    width: float
    height: float
    layers: list[list[str]]
    layer_types: list[str]
    node_width: float
    node_height: float

    def __getitem__(self, key: str) -> tuple[float, float]:
        return self.positions[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self.positions)

    def __len__(self) -> int:
        return len(self.positions)

    @property
    def bounds(self) -> tuple[float, float]:
        return (self.width, self.height)

    def layer_of(self, node_id: str) -> int | None:
        for index, members in enumerate(self.layers):
            if node_id in members:
                return index
        return None


def compute_layout(
    graph: KnowledgeGraph,
    *,
    node_width: float = 190.0,
    node_height: float = 40.0,
    horizontal_gap: float = 72.0,
    vertical_gap: float = 18.0,
    margin: float = 44.0,
    layer_order: Sequence[str] | None = None,
    barycenter_sweeps: int = 3,
) -> GraphLayout:
    """Compute a deterministic layered layout for ``graph``.

    Algorithm (our own implementation):

    1. Group nodes into horizontal layers by node type (``layer_order``,
       followed by any unknown types in insertion order).
    2. Place each layer initially as a centred vertical column, with a fixed
       vertical pitch that guarantees no overlap inside a layer.
    3. Run alternating barycenter sweeps: a node's desired vertical position is
       the average ``y`` of its connected neighbours in adjacent layers.  Nodes
       are sorted by desired position and separated by at least one vertical
       pitch, then the layer is re-centred around the mean desired position.
    4. Horizontal positions are fixed per layer.

    Returns a :class:`GraphLayout` in pixel coordinates.  The caller (Tkinter
    Canvas) can scroll and zoom to fit the reported bounds.
    """
    order = list(layer_order or DEFAULT_LAYER_ORDER)

    nodes_by_type: dict[str, list[str]] = {}
    for node in graph.nodes.values():
        nodes_by_type.setdefault(node.type, []).append(node.id)

    if not nodes_by_type:
        return GraphLayout(
            positions={},
            width=2 * margin,
            height=2 * margin,
            layers=[],
            layer_types=[],
            node_width=node_width,
            node_height=node_height,
        )

    layer_types: list[str] = [t for t in order if nodes_by_type.get(t)]
    for node_type in nodes_by_type:
        if node_type not in layer_types:
            layer_types.append(node_type)

    layers: list[list[str]] = [list(nodes_by_type[t]) for t in layer_types]
    node_layer: dict[str, int] = {}
    for layer_index, members in enumerate(layers):
        for node_id in members:
            node_layer[node_id] = layer_index

    pitch_y = node_height + vertical_gap
    pitch_x = node_width + horizontal_gap
    top_center = margin + node_height / 2.0

    max_count = max(len(members) for members in layers)
    ys: dict[str, float] = {}
    original_index: dict[str, int] = {}
    for members in layers:
        count = len(members)
        offset = (max_count - count) * pitch_y / 2.0
        for index, node_id in enumerate(members):
            original_index[node_id] = index
            ys[node_id] = top_center + offset + index * pitch_y

    def _alignment_neighbors(node_id: str, layer_index: int, forward: bool) -> list[str]:
        neighbours: list[str] = []
        if forward:
            for edge in graph.incoming_edges(node_id):
                if edge.metadata.get("layout_ignore"):
                    continue
                other = edge.source
                other_layer = node_layer.get(other)
                if other_layer is not None and other_layer < layer_index:
                    neighbours.append(other)
        else:
            for edge in graph.outgoing_edges(node_id):
                if edge.metadata.get("layout_ignore"):
                    continue
                other = edge.target
                other_layer = node_layer.get(other)
                if other_layer is not None and other_layer > layer_index:
                    neighbours.append(other)
        return neighbours

    def _reposition_layer(layer_index: int, forward: bool) -> None:
        members = layers[layer_index]
        desired: dict[str, float] = {}
        changed = False
        for node_id in members:
            neighbours = _alignment_neighbors(node_id, layer_index, forward)
            if neighbours:
                desired[node_id] = sum(ys[n] for n in neighbours) / len(neighbours)
                changed = True
            else:
                desired[node_id] = ys[node_id]
        if not changed:
            return

        ordered = sorted(
            members,
            key=lambda node_id: (desired[node_id], original_index.get(node_id, 0)),
        )
        placed: dict[str, float] = {}
        previous: float | None = None
        for node_id in ordered:
            y = desired[node_id]
            if previous is not None and y < previous + pitch_y:
                y = previous + pitch_y
            placed[node_id] = y
            previous = y

        # Re-centre the layer around the mean desired position while respecting
        # the top margin and the minimum separation enforced above.
        mean_desired = sum(desired[node_id] for node_id in ordered) / len(ordered)
        mean_placed = sum(placed[node_id] for node_id in ordered) / len(ordered)
        shift = mean_desired - mean_placed
        min_placed = min(placed.values())
        if min_placed + shift < top_center:
            shift = top_center - min_placed
        for node_id in ordered:
            ys[node_id] = placed[node_id] + shift

    total_sweeps = max(1, int(barycenter_sweeps))
    for sweep in range(total_sweeps):
        forward = sweep % 2 == 0
        if forward:
            for layer_index in range(1, len(layers)):
                _reposition_layer(layer_index, True)
        else:
            for layer_index in range(len(layers) - 2, -1, -1):
                _reposition_layer(layer_index, False)

    positions: dict[str, tuple[float, float]] = {}
    for layer_index, members in enumerate(layers):
        x = margin + node_width / 2.0 + layer_index * pitch_x
        for node_id in members:
            positions[node_id] = (x, ys[node_id])

    width = (
        max((pos[0] for pos in positions.values()), default=margin)
        + node_width / 2.0
        + margin
    )
    height = (
        max((pos[1] for pos in positions.values()), default=margin)
        + node_height / 2.0
        + margin
    )

    return GraphLayout(
        positions=positions,
        width=max(width, 2 * margin),
        height=max(height, 2 * margin),
        layers=layers,
        layer_types=layer_types,
        node_width=node_width,
        node_height=node_height,
    )


def layout_graph(graph: KnowledgeGraph, **kwargs: Any) -> GraphLayout:
    """Alias of :func:`compute_layout` returning a :class:`GraphLayout`."""
    return compute_layout(graph, **kwargs)


layout_knowledge_graph = compute_layout
