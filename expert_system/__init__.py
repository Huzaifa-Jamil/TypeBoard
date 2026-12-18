"""TypeBoard knowledge-based expert system for abusive-language detection.

Public API
----------
High-level use::

    from expert_system import KnowledgeBase, InferenceEngine, analyze_message

    kb = KnowledgeBase.load("data/knowledge_base.json")
    engine = InferenceEngine(kb, warn_min_severity=1, block_min_severity=4)
    result = engine.analyze_message("You are an idiot")
    print(result.decision, result.category, result.rule_id)

The knowledge graph is generated from the same loaded JSON::

    from expert_system import build_knowledge_graph, compute_layout

    graph = build_knowledge_graph(kb)
    layout = compute_layout(graph)
"""

from __future__ import annotations

from .facts import (
    ACTIONS,
    ACTION_RANK,
    FACT_DESCRIPTIONS,
    SUPPORTED_FACTS,
    SUPPORTED_OPERATORS,
    Fact,
    FactStore,
    describe_condition,
    evaluate_condition,
    evaluate_conditions,
    extract_facts,
)
from .inference_engine import (
    InferenceEngine,
    ModerationEngine,
    analyze,
    analyze_message,
    default_knowledge_base_path,
    load_default_knowledge_base,
)
from .knowledge_base import (
    Category,
    Condition,
    KnowledgeBase,
    KnowledgeBaseError,
    Rule,
    load_knowledge_base,
)
from .knowledge_graph import (
    DECISION_ACTIONS,
    DEFAULT_LAYER_ORDER,
    NODE_INFERENCE,
    NODE_INPUT,
    NODE_NORMALIZATION,
    NODE_TYPES,
    DuplicateEdgeError,
    DuplicateNodeError,
    Edge,
    GraphError,
    GraphLayout,
    GraphValidationError,
    KnowledgeGraph,
    MissingNodeError,
    Node,
    build_graph,
    build_graph_from_kb,
    build_graph_from_knowledge_base,
    build_knowledge_graph,
    category_node_id,
    compute_layout,
    decision_node_id,
    layout_graph,
    layout_knowledge_graph,
    rule_node_id,
    term_node_id,
    validate_reasoning_path,
)
from .matcher import Match, Matcher, TermEntry, TrieNode
from .normalizer import (
    NormalizationConfig,
    NormalizedText,
    Normalizer,
    normalize,
    normalize_term,
    normalize_text,
    tokenize,
)
from .result import ModerationResult, redact_term

__version__ = "1.0.0"

__all__ = [
    "__version__",
    # knowledge base
    "KnowledgeBase",
    "KnowledgeBaseError",
    "Category",
    "Condition",
    "Rule",
    "load_knowledge_base",
    # normalizer
    "Normalizer",
    "NormalizationConfig",
    "NormalizedText",
    "normalize",
    "normalize_text",
    "normalize_term",
    "tokenize",
    # matcher
    "Matcher",
    "Match",
    "TermEntry",
    "TrieNode",
    # facts
    "ACTIONS",
    "ACTION_RANK",
    "SUPPORTED_FACTS",
    "SUPPORTED_OPERATORS",
    "FACT_DESCRIPTIONS",
    "Fact",
    "FactStore",
    "extract_facts",
    "evaluate_condition",
    "evaluate_conditions",
    "describe_condition",
    # result / engine
    "ModerationResult",
    "redact_term",
    "InferenceEngine",
    "ModerationEngine",
    "analyze_message",
    "analyze",
    "default_knowledge_base_path",
    "load_default_knowledge_base",
    # graph
    "NODE_INPUT",
    "NODE_NORMALIZATION",
    "NODE_INFERENCE",
    "NODE_TYPES",
    "DECISION_ACTIONS",
    "DEFAULT_LAYER_ORDER",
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
]
