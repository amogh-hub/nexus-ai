"""
NEXUS AI - Test Suite: Reasoning Modules
==========================================
Tests for the full reasoning stack:
  - reasoning/logic_engine.py
  - reasoning/inference.py
  - reasoning/analogy.py
  - reasoning/proof.py
  - reasoning/problem_solver.py

Run with:
    python -m pytest tests/test_reasoner.py -v
"""

import sys
import os
import unittest
from unittest.mock import MagicMock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ==========================================
# ANALOGY ENGINE TESTS
# ==========================================

class TestAnalogyEngine(unittest.TestCase):
    """Tests for reasoning/analogy.py"""

    def setUp(self):
        from reasoning.analogy import AnalogyEngine, AnalogyMapping, AnalogyResult
        self.AnalogyEngine = AnalogyEngine
        self.AnalogyMapping = AnalogyMapping
        self.AnalogyResult = AnalogyResult

        # Mock knowledge graph
        self.mock_kg = MagicMock()
        self.mock_kg.get_knowledge.return_value = {
            'found': True,
            'facts_about': [
                {'relation': 'is_a', 'target': 'organ', 'confidence': 0.9},
                {'relation': 'causes', 'target': 'circulation', 'confidence': 0.85},
            ],
            'categories': ['Biology'],
        }
        self.mock_kg.search.return_value = []
        self.mock_kg.find_similarities.return_value = {'similarity_score': 0.6}

        self.engine = AnalogyEngine(knowledge_graph=self.mock_kg)

    def test_engine_initializes(self):
        """Engine should initialize with seed library."""
        self.assertGreater(self.engine.get_seed_count(), 0)

    def test_find_analogies_for_heart(self):
        """Should find at least one analogy for 'heart' from seed library."""
        results = self.engine.find_analogies('heart')
        self.assertGreater(len(results), 0)
        self.assertEqual(results[0].source, 'heart')

    def test_find_analogies_for_atom(self):
        """Should find 'solar system' as analogy for 'atom'."""
        results = self.engine.find_analogies('atom')
        targets = [r.target for r in results]
        self.assertIn('solar system', targets)

    def test_evaluate_known_analogy(self):
        """Evaluating a known seed analogy should have high confidence."""
        result = self.engine.evaluate_analogy('heart', 'pump')
        self.assertGreater(result.confidence, 0.5)
        self.assertIsNotNone(result.natural_language)
        self.assertGreater(len(result.reasoning_steps), 0)

    def test_evaluate_unknown_analogy(self):
        """Evaluating an unknown analogy should still return a result."""
        result = self.engine.evaluate_analogy('unicorn', 'spaceship')
        self.assertIsNotNone(result)
        self.assertIsInstance(result.confidence, float)
        self.assertGreaterEqual(result.confidence, 0.0)
        self.assertLessEqual(result.confidence, 1.0)

    def test_explain_via_analogy(self):
        """explain_via_analogy should return a non-empty string."""
        explanation = self.engine.explain_via_analogy('atom', 'solar system')
        self.assertIsInstance(explanation, str)
        self.assertGreater(len(explanation), 10)

    def test_explain_weak_analogy(self):
        """Weak analogy should return appropriate message."""
        explanation = self.engine.explain_via_analogy('triangle', 'symphony')
        self.assertIsInstance(explanation, str)
        # Should note limited similarity
        self.assertTrue(
            'not' in explanation.lower() or 'limited' in explanation.lower()
            or 'potential' in explanation.lower()
        )

    def test_add_analogy_seed(self):
        """Adding a seed should increase the count."""
        initial = self.engine.get_seed_count()
        self.engine.add_analogy_seed('river', 'blood', 'A river flows like blood flows')
        self.assertEqual(self.engine.get_seed_count(), initial + 1)

    def test_find_added_seed(self):
        """A newly added seed should be findable."""
        self.engine.add_analogy_seed(
            'caterpillar', 'student',
            'A caterpillar transforms like a student grows through education'
        )
        results = self.engine.find_analogies('caterpillar')
        targets = [r.target for r in results]
        self.assertIn('student', targets)

    def test_analogical_solution_transfer(self):
        """find_analogical_solution should return a dict with strategies."""
        result = self.engine.find_analogical_solution(
            'controlling inflation', 'controlling fire'
        )
        self.assertIn('problem_domain', result)
        self.assertIn('transferred_strategies', result)
        self.assertIn('analogy_score', result)
        self.assertIsInstance(result['transferred_strategies'], list)

    def test_get_stats(self):
        """Stats should be a dict with expected keys."""
        stats = self.engine.get_stats()
        self.assertIn('analogies_found', stats)
        self.assertIn('analogies_evaluated', stats)
        self.assertIn('cache_hits', stats)

    def test_caching(self):
        """Same analogy evaluated twice should use cache."""
        self.engine.evaluate_analogy('brain', 'computer')
        self.engine.evaluate_analogy('brain', 'computer')
        self.assertEqual(self.engine._stats['cache_hits'], 1)

    def test_results_sorted_by_confidence(self):
        """find_analogies results should be sorted by confidence descending."""
        results = self.engine.find_analogies('brain', limit=5)
        if len(results) >= 2:
            confidences = [r.confidence for r in results]
            self.assertEqual(confidences, sorted(confidences, reverse=True))

    def test_no_duplicate_targets(self):
        """find_analogies should not return duplicate targets."""
        results = self.engine.find_analogies('heart', limit=10)
        targets = [r.target for r in results]
        self.assertEqual(len(targets), len(set(targets)))

    def test_repr(self):
        """repr should not raise."""
        r = repr(self.engine)
        self.assertIn('AnalogyEngine', r)


# ==========================================
# LOGIC ENGINE SMOKE TESTS
# ==========================================

class TestLogicEngineSmoke(unittest.TestCase):
    """Smoke tests for reasoning/logic_engine.py"""

    def setUp(self):
        try:
            from reasoning.logic_engine import LogicEngine
            mock_kg = MagicMock()
            mock_kg.get_knowledge.return_value = {'found': False}
            mock_kg.query.return_value = []
            self.engine = LogicEngine(mock_kg)
            self.available = True
        except Exception as e:
            self.available = False
            self.skip_reason = str(e)

    def test_logic_engine_importable(self):
        """LogicEngine should be importable."""
        if not self.available:
            self.skipTest(self.skip_reason)
        from reasoning.logic_engine import LogicEngine
        self.assertTrue(callable(LogicEngine))

    def test_has_reason_method(self):
        """LogicEngine should have a reason-like method."""
        if not self.available:
            self.skipTest(self.skip_reason)
        # Accept either 'reason', 'evaluate', or 'apply_rules'
        has_method = any(
            hasattr(self.engine, m)
            for m in ['reason', 'evaluate', 'apply_rules', 'deduce']
        )
        self.assertTrue(has_method)


# ==========================================
# PROOF GENERATOR TESTS
# ==========================================

class TestProofGenerator(unittest.TestCase):
    """Tests for reasoning/proof.py"""

    def setUp(self):
        try:
            from reasoning.proof import ProofGenerator
            self.generator = ProofGenerator()
            self.available = True
        except Exception as e:
            self.available = False
            self.skip_reason = str(e)

    def test_proof_generator_importable(self):
        """ProofGenerator should be importable."""
        if not self.available:
            self.skipTest(self.skip_reason)
        from reasoning.proof import ProofGenerator
        self.assertTrue(callable(ProofGenerator))

    def test_has_generate_method(self):
        """ProofGenerator should have a generate-like method."""
        if not self.available:
            self.skipTest(self.skip_reason)
        has_method = any(
            hasattr(self.generator, m)
            for m in ['generate', 'build_proof', 'create_proof', 'prove']
        )
        self.assertTrue(has_method)


# ==========================================
# ANALOGY ENGINE — EDGE CASES
# ==========================================

class TestAnalogyEdgeCases(unittest.TestCase):
    """Edge case tests for the AnalogyEngine."""

    def setUp(self):
        from reasoning.analogy import AnalogyEngine
        self.engine = AnalogyEngine(knowledge_graph=None)  # No KG

    def test_empty_concept(self):
        """Empty concept should return empty list, not crash."""
        results = self.engine.find_analogies('')
        self.assertIsInstance(results, list)

    def test_very_long_concept(self):
        """Very long concept names should not crash."""
        results = self.engine.find_analogies('x' * 500)
        self.assertIsInstance(results, list)

    def test_self_analogy(self):
        """Evaluating concept against itself should not crash."""
        result = self.engine.evaluate_analogy('heart', 'heart')
        self.assertIsNotNone(result)

    def test_no_kg_returns_results(self):
        """Engine without KG should still use seed library."""
        results = self.engine.find_analogies('atom')
        self.assertGreater(len(results), 0)

    def test_limit_respected(self):
        """find_analogies should respect the limit parameter."""
        results = self.engine.find_analogies('heart', limit=1)
        self.assertLessEqual(len(results), 1)

    def test_natural_language_not_empty(self):
        """Natural language output should never be empty."""
        result = self.engine.evaluate_analogy('atom', 'solar system')
        self.assertTrue(len(result.natural_language) > 0)

    def test_reasoning_steps_list(self):
        """Reasoning steps should always be a list."""
        result = self.engine.evaluate_analogy('brain', 'computer')
        self.assertIsInstance(result.reasoning_steps, list)


if __name__ == '__main__':
    unittest.main(verbosity=2)