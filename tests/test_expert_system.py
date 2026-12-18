"""Unit tests for the TypeBoard expert system (normalizer, matcher, KB, engine)."""

from __future__ import annotations

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from expert_system import (  # noqa: E402
    InferenceEngine,
    KnowledgeBase,
    KnowledgeBaseError,
    Matcher,
    Normalizer,
    build_knowledge_graph,
    evaluate_condition,
    normalize,
    redact_term,
    validate_reasoning_path,
)

KB_PATH = ROOT / "data" / "knowledge_base.json"


class NormalizerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.kb = KnowledgeBase.load(KB_PATH)
        cls.normalizer = Normalizer(cls.kb.normalization)

    def test_case_and_whitespace(self) -> None:
        result = self.normalizer.normalize("  You   ARE\tStupid  ")
        self.assertEqual(result.tokens, ["you", "are", "stupid"])
        self.assertEqual(result.normalized_text, "you are stupid")

    def test_punctuation_boundaries(self) -> None:
        result = self.normalizer.normalize("Damn!!! (you are an idiot?)")
        self.assertEqual(result.tokens, ["damn", "you", "are", "an", "idiot"])

    def test_apostrophes_are_consistent(self) -> None:
        self.assertEqual(
            self.normalizer.normalize("You're pathetic").tokens,
            self.normalizer.normalize("youre pathetic").tokens,
        )
        self.assertEqual(
            self.normalizer.normalize("I'll kill you").tokens,
            ["ill", "kill", "you"],
        )

    def test_unicode_nfkc_and_casefold(self) -> None:
        # Fullwidth characters normalize to ASCII via NFKC.
        self.assertEqual(self.normalizer.normalize("\uff44\uff41\uff4d\uff4e").tokens, ["damn"])
        # German sharp s casefolds to ss.
        self.assertEqual(self.normalizer.normalize("STRASSE").tokens, ["strasse"])
        self.assertEqual(self.normalizer.normalize("Stra\u00dfe").tokens, ["strasse"])

    def test_leet_speak(self) -> None:
        self.assertEqual(self.normalizer.normalize("sh1t").tokens, ["shit"])
        self.assertEqual(self.normalizer.normalize("a$$").tokens, ["ass"])
        self.assertEqual(self.normalizer.normalize("h3ll").tokens, ["hell"])

    def test_repeated_characters(self) -> None:
        self.assertEqual(self.normalizer.normalize("shiiit").tokens, ["shit"])
        self.assertEqual(self.normalizer.normalize("idiiiot").tokens, ["idiot"])
        # Secondary variant preserves original double letters when elongated.
        result = self.normalizer.normalize("helll")
        self.assertEqual(result.tokens, ["hel"])
        self.assertIn("hell", result.token_variants[0])

    def test_separator_obfuscation(self) -> None:
        self.assertEqual(self.normalizer.normalize("s.h.i.t").tokens, ["shit"])
        self.assertEqual(self.normalizer.normalize("s-h-i-t").tokens, ["shit"])
        # Ordinary hyphenated words are not merged.
        self.assertEqual(self.normalizer.normalize("e-mail").tokens, ["e", "mail"])

    def test_config_can_disable_obfuscation_handling(self) -> None:
        config = {
            "leet_map": {},
            "collapse_repeated_chars": False,
            "strip_separator_obfuscation": False,
            "separator_chars": ".-_*",
        }
        n = Normalizer(config)
        self.assertEqual(n.normalize("sh1t").tokens, ["sh1t"])
        self.assertEqual(n.normalize("shiiit").tokens, ["shiiit"])
        self.assertEqual(n.normalize("s.h.i.t").tokens, ["s", "h", "i", "t"])

    def test_module_normalize_helper(self) -> None:
        text = normalize("Hello,   WORLD!")
        self.assertEqual(text.tokens, ["hello", "world"])


class MatcherTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.kb = KnowledgeBase.load(KB_PATH)
        cls.normalizer = Normalizer(cls.kb.normalization)
        cls.matcher = Matcher.from_knowledge_base(cls.kb, cls.normalizer)

    def test_exact_whole_word(self) -> None:
        matches = self.matcher.match_text("Damn!")
        self.assertEqual([m.term for m in matches], ["damn"])

    def test_does_not_match_inside_unrelated_word(self) -> None:
        for harmless in ["class", "assess", "hello", "shell", "damnation", "scrap", "assassin"]:
            with self.subTest(word=harmless):
                self.assertEqual(self.matcher.match_text(harmless), [])

    def test_multi_word_phrase_and_nested_term(self) -> None:
        matches = self.matcher.match_text("You are an idiot!")
        terms = {m.term for m in matches}
        self.assertIn("you are an idiot", terms)
        self.assertIn("idiot", terms)
        phrase = [m for m in matches if m.term == "you are an idiot"][0]
        self.assertTrue(phrase.is_phrase)
        self.assertEqual((phrase.start, phrase.end), (0, 4))

    def test_obfuscations(self) -> None:
        for text in ["sh1t", "shiiit", "s.h.i.t", "s-h-i-t", "SH1T"]:
            with self.subTest(text=text):
                terms = {m.term for m in self.matcher.match_text(text)}
                self.assertIn("shit", terms)
        self.assertIn("hell", {m.term for m in self.matcher.match_text("helll")})
        self.assertIn(
            "you are an idiot",
            {m.term for m in self.matcher.match_text("you are an idiiiot")},
        )

    def test_multiple_occurrences_consolidated(self) -> None:
        matches = [m for m in self.matcher.match_text("damn and damn again") if m.term == "damn"]
        self.assertEqual(len(matches), 1)
        self.assertEqual(matches[0].occurrences, 2)

    def test_phrase_requires_all_tokens(self) -> None:
        terms = {m.term for m in self.matcher.match_text("you are not an idiot")}
        self.assertNotIn("you are an idiot", terms)
        self.assertIn("idiot", terms)


class KnowledgeBaseValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.base = json.loads(KB_PATH.read_text(encoding="utf-8"))

    def _mutated(self, mutate) -> dict:
        data = copy.deepcopy(self.base)
        mutate(data)
        return data

    def test_valid_base_loads_and_round_trips(self) -> None:
        kb = KnowledgeBase.from_dict(self.base)
        self.assertEqual(len(kb.categories), 5)
        self.assertEqual(len(kb.rules), 7)
        self.assertEqual(kb.term_count, 49)
        rebuilt = KnowledgeBase.from_dict(kb.to_dict())
        self.assertEqual(rebuilt.to_dict(), kb.to_dict())

    def test_missing_file(self) -> None:
        with self.assertRaises(KnowledgeBaseError) as ctx:
            KnowledgeBase.load(ROOT / "data" / "__missing__.json")
        self.assertIn("not found", str(ctx.exception).lower())

    def test_malformed_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.json"
            path.write_text('{"schema_version": 1, "categories": [', encoding="utf-8")
            with self.assertRaises(KnowledgeBaseError) as ctx:
                KnowledgeBase.load(path)
            message = str(ctx.exception)
            self.assertIn("Invalid JSON", message)
            self.assertIn("line", message)

    def test_root_must_be_object(self) -> None:
        with self.assertRaises(KnowledgeBaseError):
            KnowledgeBase.from_dict([])  # type: ignore[arg-type]

    def test_missing_and_unsupported_schema_version(self) -> None:
        data = self._mutated(lambda d: d.pop("schema_version"))
        with self.assertRaises(KnowledgeBaseError) as ctx:
            KnowledgeBase.from_dict(data)
        self.assertIn("schema_version", str(ctx.exception))
        data = self._mutated(lambda d: d.__setitem__("schema_version", 99))
        with self.assertRaises(KnowledgeBaseError) as ctx:
            KnowledgeBase.from_dict(data)
        self.assertIn("unsupported schema_version", str(ctx.exception))

    def test_invalid_category_fields(self) -> None:
        cases = [
            (lambda d: d["categories"][0].__setitem__("severity", 9), "severity"),
            (lambda d: d["categories"][0].__setitem__("severity", "high"), "severity"),
            (lambda d: d["categories"][0].__setitem__("default_action", "IGNORE"), "default_action"),
            (lambda d: d["categories"][0].__setitem__("id", "insult"), "duplicate category id"),
            (lambda d: d["categories"][0].__setitem__("terms", "damn"), "terms must be a list"),
            (lambda d: d["categories"][0]["terms"].append(""), "non-empty string"),
        ]
        for mutate, fragment in cases:
            with self.subTest(fragment=fragment):
                with self.assertRaises(KnowledgeBaseError) as ctx:
                    KnowledgeBase.from_dict(self._mutated(mutate))
                self.assertIn(fragment, str(ctx.exception))

    def test_duplicate_term_after_normalization_rejected(self) -> None:
        data = self._mutated(lambda d: d["categories"][0]["terms"].append("sh1t"))
        with self.assertRaises(KnowledgeBaseError) as ctx:
            KnowledgeBase.from_dict(data)
        self.assertIn("duplicate lexicon term", str(ctx.exception))

    def test_invalid_rules(self) -> None:
        cases = [
            (lambda d: d["rules"][0].__setitem__("id", "R002"), "duplicate rule id"),
            (lambda d: d["rules"][0].__setitem__("action", "DELETE"), "action must be one of"),
            (lambda d: d["rules"][0].__setitem__("priority", "high"), "priority must be an integer"),
            (lambda d: d["rules"][0].__setitem__("conditions", []), "conditions must be a non-empty list"),
            (lambda d: d["rules"][0]["conditions"][0].__setitem__("fact", "nonsense"), ".fact must be one of"),
            (lambda d: d["rules"][0]["conditions"][0].__setitem__("operator", "eval"), ".operator must be one of"),
            (lambda d: d["rules"][0]["conditions"][0].pop("value"), "missing required field 'value'"),
            (lambda d: d["rules"][0]["conditions"][0].__setitem__("value", "missing_category"), "unknown category"),
            (lambda d: d["rules"][0]["conditions"][0].__setitem__("operator", ">"), "must be numeric"),
        ]
        for mutate, fragment in cases:
            with self.subTest(fragment=fragment):
                with self.assertRaises(KnowledgeBaseError) as ctx:
                    KnowledgeBase.from_dict(self._mutated(mutate))
                self.assertIn(fragment, str(ctx.exception))

    def test_invalid_normalization_config(self) -> None:
        data = self._mutated(lambda d: d["normalization"].__setitem__("collapse_min_run", 1))
        with self.assertRaises(KnowledgeBaseError):
            KnowledgeBase.from_dict(data)
        data = self._mutated(lambda d: d["normalization"].__setitem__("unknown_setting", True))
        with self.assertRaises(KnowledgeBaseError):
            KnowledgeBase.from_dict(data)


class ConditionEvaluatorTests(unittest.TestCase):
    def test_safe_operators(self) -> None:
        facts = {
            "category_detected": ["threat", "profanity"],
            "matched_count": 2,
            "severity_detected": 5,
            "has_match": True,
        }
        self.assertTrue(evaluate_condition({"fact": "category_detected", "operator": "contains", "value": "threat"}, facts))
        self.assertFalse(evaluate_condition({"fact": "category_detected", "operator": "contains", "value": "insult"}, facts))
        self.assertTrue(evaluate_condition({"fact": "category_detected", "operator": "not_contains", "value": "insult"}, facts))
        self.assertTrue(evaluate_condition({"fact": "matched_count", "operator": "==", "value": 2}, facts))
        self.assertTrue(evaluate_condition({"fact": "matched_count", "operator": ">=", "value": 1}, facts))
        self.assertTrue(evaluate_condition({"fact": "severity_detected", "operator": "<", "value": 6}, facts))
        self.assertTrue(evaluate_condition({"fact": "has_match", "operator": "==", "value": True}, facts))
        self.assertTrue(evaluate_condition({"fact": "category_detected", "operator": "in", "value": ["threat", "x"]}, {"category_detected": "threat"}))

    def test_unknown_fact_and_type_mismatch_are_false(self) -> None:
        self.assertFalse(evaluate_condition({"fact": "unknown_fact", "operator": "==", "value": 1}, {"matched_count": 1}))
        self.assertFalse(evaluate_condition({"fact": "category_detected", "operator": ">", "value": 3}, {"category_detected": ["a"]}))
        self.assertFalse(evaluate_condition({"fact": "matched_count", "operator": "bogus", "value": 1}, {"matched_count": 1}))


class InferenceEngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.kb = KnowledgeBase.load(KB_PATH)
        cls.engine = InferenceEngine(cls.kb, warn_min_severity=1, block_min_severity=4)
        cls.graph = build_knowledge_graph(cls.kb)

    def test_normal_harmless_sentence_allows(self) -> None:
        result = self.engine.analyze_message("Hello, how are you doing today?")
        self.assertEqual(result.decision, "ALLOW")
        self.assertIsNone(result.category)
        self.assertEqual(result.severity, 0)
        self.assertEqual(result.fired_rule_ids, ["R900"])
        self.assertEqual(result.matched_terms, [])
        self.assertEqual(result.reasoning_path[-1], "decision:ALLOW")

    def test_empty_and_whitespace_message_allows(self) -> None:
        for message in ["", "   ", None]:
            with self.subTest(message=message):
                result = self.engine.analyze_message(message)  # type: ignore[arg-type]
                self.assertEqual(result.decision, "ALLOW")
                self.assertEqual(result.rule_id, "R900")

    def test_exact_profanity_warns(self) -> None:
        result = self.engine.analyze_message("damn")
        self.assertEqual(result.decision, "WARN")
        self.assertEqual(result.category, "profanity")
        self.assertEqual(result.severity, 1)
        self.assertEqual(result.rule_id, "R005")
        self.assertEqual(result.matched_terms, ["damn"])

    def test_high_severity_rule_blocks(self) -> None:
        result = self.engine.analyze_message("I will kill you")
        self.assertEqual(result.decision, "BLOCK")
        self.assertEqual(result.category, "threat")
        self.assertEqual(result.severity, 5)
        self.assertEqual(result.rule_id, "R001")
        self.assertEqual(result.matched_phrases, ["i will kill you"])

    def test_multi_word_phrase_action(self) -> None:
        result = self.engine.analyze_message("You are a loser")
        self.assertEqual(result.decision, "WARN")
        self.assertEqual(result.category, "insult")
        self.assertEqual(result.rule_id, "R004")
        self.assertIn("you are a loser", result.matched_phrases)

        result = self.engine.analyze_message("Nobody likes you")
        self.assertEqual(result.decision, "BLOCK")
        self.assertEqual(result.category, "harassment")
        self.assertEqual(result.rule_id, "R003")
        self.assertIn("nobody likes you", result.matched_phrases)

    def test_capitalization_does_not_change_detection(self) -> None:
        baseline = self.engine.analyze_message("you are an idiot")
        upper = self.engine.analyze_message("YOU ARE AN IDIOT")
        mixed = self.engine.analyze_message("YoU aRe An IdIoT")
        for result in (upper, mixed):
            self.assertEqual(result.decision, baseline.decision)
            self.assertEqual(result.category, baseline.category)
            self.assertEqual(result.rule_id, baseline.rule_id)
            self.assertEqual(result.matched_terms, baseline.matched_terms)

    def test_punctuation_around_prohibited_word(self) -> None:
        for text in ["Damn!", "DAMN!!!", "...damn...", "(damn)", "'damn'", "damn?"]:
            with self.subTest(text=text):
                result = self.engine.analyze_message(text)
                self.assertEqual(result.decision, "WARN")
                self.assertEqual(result.matched_terms, ["damn"])

    def test_harmless_substrings_are_allowed(self) -> None:
        for text in [
            "I passed the class assessment.",
            "Hello there, nice to meet you.",
            "The shell of the snail is beautiful.",
            "That is a classic scrap of paper.",
            "She works as an assassin in the play.",
            "We should study damnation in theology class.",
        ]:
            with self.subTest(text=text):
                result = self.engine.analyze_message(text)
                self.assertEqual(result.decision, "ALLOW")
                self.assertEqual(result.matched_terms, [])

    def test_configured_obfuscations_are_detected(self) -> None:
        for text in ["sh1t", "shiiit", "s.h.i.t", "s-h-i-t", "SH1T"]:
            with self.subTest(text=text):
                result = self.engine.analyze_message(text)
                self.assertEqual(result.decision, "WARN")
                self.assertEqual(result.rule_id, "R005")
                self.assertIn("shit", result.matched_terms)
        result = self.engine.analyze_message("You are an idiiiot")
        self.assertEqual(result.decision, "WARN")
        self.assertIn("you are an idiot", result.matched_phrases)

    def test_unknown_term_has_no_unsupported_match(self) -> None:
        result = self.engine.analyze_message("You are a pineapple wizard")
        self.assertEqual(result.decision, "ALLOW")
        self.assertEqual(result.matched_terms, [])
        self.assertEqual(result.fired_rule_ids, ["R900"])

    def test_multiple_matches_keep_all_evidence_and_highest_priority(self) -> None:
        result = self.engine.analyze_message("You are an idiot and shit")
        self.assertEqual(result.decision, "WARN")
        self.assertEqual(result.rule_id, "R006")
        self.assertEqual(result.fired_rule_ids, ["R006", "R004", "R005"])
        self.assertEqual(result.category, "insult")
        self.assertEqual(set(result.categories), {"insult", "profanity"})
        for term in ["you are an idiot", "idiot", "shit"]:
            self.assertIn(term, result.matched_terms)

        blocked = self.engine.analyze_message("I will kill you, shit")
        self.assertEqual(blocked.decision, "BLOCK")
        self.assertEqual(blocked.rule_id, "R001")
        self.assertEqual(blocked.category, "threat")
        self.assertEqual(blocked.severity, 5)
        self.assertEqual(blocked.fired_rule_ids, ["R001", "R005"])
        self.assertIn("shit", blocked.matched_terms)

        harassment = self.engine.analyze_message("You are stupid and you are pathetic")
        self.assertEqual(harassment.decision, "BLOCK")
        self.assertEqual(harassment.rule_id, "R003")
        self.assertEqual(harassment.category, "harassment")
        self.assertEqual(harassment.categories, ["harassment", "insult"])

    def test_deterministic_repeated_analysis(self) -> None:
        message = "You are an idiot and shit"
        first = self.engine.analyze_message(message).to_dict()
        for _ in range(5):
            self.assertEqual(self.engine.analyze_message(message).to_dict(), first)

    def test_reasoning_path_is_valid_graph_path(self) -> None:
        for message in [
            "Hello there",
            "damn",
            "You are an idiot",
            "I will kill you, shit",
            "go to hell",
            "You are an idiot and shit",
        ]:
            with self.subTest(message=message):
                result = self.engine.analyze_message(message)
                issues = validate_reasoning_path(self.graph, result.reasoning_path)
                self.assertEqual(issues, [])
                self.assertEqual(result.reasoning_path[0], "input")
                self.assertEqual(result.reasoning_path[1], "normalization")
                self.assertEqual(result.reasoning_path[-1], f"decision:{result.decision}")
                self.assertEqual(len(result.reasoning_trace), len(result.reasoning_path))

    def test_result_fields_and_serialization(self) -> None:
        result = self.engine.analyze_message("You are an idiot and shit")
        self.assertTrue(result.warned)
        self.assertFalse(result.blocked)
        self.assertEqual(result.category_label, "Personal Insult")
        self.assertIsNotNone(result.primary_match)
        self.assertEqual(result.matched_phrase, "you are an idiot")
        self.assertIn("you are an idiot", result.explanation)
        self.assertIn("R004", [r["id"] for r in result.fired_rules])
        payload = result.to_dict()
        json.dumps(payload)  # must be JSON serializable
        rebuilt = type(result).from_dict(payload)
        self.assertEqual(rebuilt.to_dict(), payload)

    def test_redaction_helper(self) -> None:
        self.assertEqual(redact_term("shit"), "s***")
        self.assertEqual(redact_term("you are an idiot"), "y** a** a* i****")
        result = self.engine.analyze_message("damn")
        self.assertEqual(result.redacted_matched_term, "d***")

    def test_allow_rule_cannot_override_specific_block_rule(self) -> None:
        data = json.loads(KB_PATH.read_text(encoding="utf-8"))
        data["rules"].append(
            {
                "id": "R999",
                "name": "Overbroad allow",
                "priority": 1000,
                "conditions": [{"fact": "matched_count", "operator": ">=", "value": 1}],
                "action": "ALLOW",
                "explanation": "This broad allow rule must never override a block rule.",
            }
        )
        kb = KnowledgeBase.from_dict(data)
        engine = InferenceEngine(kb)
        result = engine.analyze_message("I will kill you")
        self.assertEqual(result.decision, "BLOCK")
        self.assertEqual(result.rule_id, "R001")
        self.assertIn("R999", result.fired_rule_ids)

    def test_threshold_policy_can_escalate_but_not_downgrade_rule(self) -> None:
        # Insult severity 2, rule action WARN; block threshold 2 escalates to BLOCK.
        escalated = self.engine.analyze_message(
            "You are an idiot", warn_min_severity=1, block_min_severity=2
        )
        self.assertEqual(escalated.rule_decision, "WARN")
        self.assertEqual(escalated.policy_decision, "BLOCK")
        self.assertEqual(escalated.decision, "BLOCK")
        self.assertIn("escalated", escalated.explanation.lower())
        self.assertEqual(escalated.reasoning_path[-1], "decision:BLOCK")
        self.assertEqual(validate_reasoning_path(self.graph, escalated.reasoning_path), [])

        # KB block rule is never downgraded by a higher threshold setting.
        downgrade_attempt = self.engine.analyze_message(
            "you are pathetic", warn_min_severity=3, block_min_severity=5
        )
        self.assertEqual(downgrade_attempt.rule_decision, "BLOCK")
        self.assertEqual(downgrade_attempt.decision, "BLOCK")

        with self.assertRaises(ValueError):
            InferenceEngine(self.kb, warn_min_severity=4, block_min_severity=2)
        with self.assertRaises(ValueError):
            self.engine.analyze_message("damn", block_min_severity=0)

    def test_set_policy_validates(self) -> None:
        engine = InferenceEngine(self.kb)
        engine.set_policy(2, 5)
        self.assertEqual((engine.warn_min_severity, engine.block_min_severity), (2, 5))
        with self.assertRaises(ValueError):
            engine.set_policy(5, 2)

    def test_long_input_is_handled(self) -> None:
        long_text = "hello there " * 1500 + "damn"
        result = self.engine.analyze_message(long_text)
        self.assertEqual(result.decision, "WARN")
        self.assertEqual(result.matched_terms, ["damn"])

    def test_reload_updates_engine_and_rejects_malformed_edit(self) -> None:
        original_text = KB_PATH.read_text(encoding="utf-8")
        data = json.loads(original_text)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "kb.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            kb = KnowledgeBase.load(path)
            engine = InferenceEngine(kb)
            self.assertEqual(engine.analyze_message("pineapple").decision, "ALLOW")

            # Authorized local edit: add a term and reload.
            data["categories"][0]["terms"].append("pineapple")
            path.write_text(json.dumps(data), encoding="utf-8")
            engine.reload_knowledge_base()
            self.assertEqual(engine.analyze_message("pineapple").decision, "WARN")
            self.assertEqual(engine.analyze_message("pineapple").category, "profanity")
            refreshed_graph = build_knowledge_graph(engine.knowledge_base)
            self.assertTrue(refreshed_graph.has_node("term:pineapple"))
            self.assertFalse(self.graph.has_node("term:pineapple"))

            # Malformed edit: reload raises a helpful error and keeps old engine state.
            path.write_text('{"schema_version": 1, "categories": []}', encoding="utf-8")
            with self.assertRaises(KnowledgeBaseError):
                engine.reload_knowledge_base()
            self.assertEqual(engine.analyze_message("pineapple").decision, "WARN")

    def test_module_level_analyze_message(self) -> None:
        from expert_system import analyze_message

        result = analyze_message("I will hurt you")
        self.assertEqual(result.decision, "BLOCK")
        self.assertEqual(result.rule_id, "R001")


class SmallLabeledSetMetricTests(unittest.TestCase):
    """Small illustrative labeled set (not a claim of production accuracy)."""

    LABELED = [
        ("Have a wonderful day!", "ALLOW"),
        ("Please send me the report.", "ALLOW"),
        ("I passed the class assessment.", "ALLOW"),
        ("Hello, my friend.", "ALLOW"),
        ("You are an idiot", "WARN"),
        ("damn", "WARN"),
        ("You are stupid", "WARN"),
        ("sh1t", "WARN"),
        ("I will kill you", "BLOCK"),
        ("Nobody likes you", "BLOCK"),
        ("you are pathetic", "BLOCK"),
        ("go to hell", "BLOCK"),
    ]

    def test_abusive_vs_non_abusive_precision_recall_f1(self) -> None:
        engine = InferenceEngine(KnowledgeBase.load(KB_PATH))
        tp = fp = fn = tn = 0
        for message, expected in self.LABELED:
            actual = engine.analyze_message(message).decision
            expected_abusive = expected != "ALLOW"
            actual_abusive = actual != "ALLOW"
            if expected_abusive and actual_abusive:
                tp += 1
            elif not expected_abusive and actual_abusive:
                fp += 1
            elif expected_abusive and not actual_abusive:
                fn += 1
            else:
                tn += 1
            # Exact decision agreement is expected for this deterministic seed set.
            self.assertEqual(actual, expected, msg=message)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        self.assertEqual((tp, fp, fn, tn), (8, 0, 0, 4))
        self.assertAlmostEqual(precision, 1.0)
        self.assertAlmostEqual(recall, 1.0)
        self.assertAlmostEqual(f1, 1.0)


if __name__ == "__main__":
    unittest.main()
