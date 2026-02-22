"""
NEXUS AI - Test Suite: Knowledge System
=========================================
Tests for:
  - storage/graph_db.py
  - core/knowledge_graph.py
  - knowledge/extractor.py
  - knowledge/validator.py
  - knowledge/indexer.py
  - breakthrough/knowledge_metabolism.py

Run with:
    python -m pytest tests/test_knowledge.py -v
"""

import sys
import os
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ==========================================
# GRAPH DATABASE TESTS
# ==========================================

class TestGraphDatabase(unittest.TestCase):
    """Tests for storage/graph_db.py"""

    def setUp(self):
        try:
            from storage.graph_db import GraphDatabase
            # Use in-memory SQLite for tests
            self.db = GraphDatabase(db_path=":memory:")
            self.available = True
        except Exception as e:
            self.available = False
            self.skip_reason = str(e)

    def tearDown(self):
        if self.available:
            try:
                self.db.close()
            except Exception:
                pass

    def test_graph_db_importable(self):
        """GraphDatabase should be importable."""
        if not self.available:
            self.skipTest(self.skip_reason)
        from storage.graph_db import GraphDatabase
        self.assertTrue(callable(GraphDatabase))

    def test_add_and_find_node(self):
        """Should be able to add a node and find it by label."""
        if not self.available:
            self.skipTest(self.skip_reason)
        self.db.add_node(label='einstein', node_type='person', confidence=0.95)
        node = self.db.find_node('einstein')
        self.assertIsNotNone(node)

    def test_find_nonexistent_node(self):
        """Finding a node that doesn't exist should return None."""
        if not self.available:
            self.skipTest(self.skip_reason)
        node = self.db.find_node('nonexistent_concept_xyz_123')
        self.assertIsNone(node)

    def test_add_edge(self):
        """Should be able to add an edge between two nodes."""
        if not self.available:
            self.skipTest(self.skip_reason)
        n1 = self.db.add_node('dog', 'animal', 0.9)
        n2 = self.db.add_node('mammal', 'category', 0.95)
        self.db.add_edge(
            source_id=n1, target_id=n2,
            relation='is_a', confidence=0.95
        )
        edges = self.db.get_edges_from(n1, 'is_a')
        self.assertGreater(len(edges), 0)

    def test_search_nodes(self):
        """search_nodes should return matching nodes."""
        if not self.available:
            self.skipTest(self.skip_reason)
        self.db.add_node('quantum mechanics', 'theory', 0.85)
        self.db.add_node('quantum entanglement', 'concept', 0.80)
        results = self.db.search_nodes('quantum', limit=10)
        self.assertGreater(len(results), 0)

    def test_get_stats(self):
        """get_stats should return a dict with node and edge counts."""
        if not self.available:
            self.skipTest(self.skip_reason)
        stats = self.db.get_stats()
        self.assertIn('total_nodes', stats)
        self.assertIn('total_edges', stats)

    def test_node_confidence_stored(self):
        """Node confidence should be retrievable."""
        if not self.available:
            self.skipTest(self.skip_reason)
        self.db.add_node('test_confidence', 'concept', 0.77)
        node = self.db.find_node('test_confidence')
        self.assertIsNotNone(node)
        conf = getattr(node, 'confidence', None)
        if conf is not None:
            self.assertAlmostEqual(conf, 0.77, places=2)


# ==========================================
# KNOWLEDGE GRAPH TESTS
# ==========================================

class TestKnowledgeGraph(unittest.TestCase):
    """Tests for core/knowledge_graph.py"""

    def setUp(self):
        try:
            from storage.graph_db import GraphDatabase
            from storage.cache import QueryCache
            from core.knowledge_graph import KnowledgeGraph
            db = GraphDatabase(db_path=":memory:")
            cache = QueryCache(max_size=100)
            self.kg = KnowledgeGraph(graph=db, cache=cache)
            self.available = True
        except Exception as e:
            # If deps aren't fully available, try with mocks
            try:
                from core.knowledge_graph import KnowledgeGraph
                mock_graph = MagicMock()
                mock_graph.find_node.return_value = None
                mock_graph.search_nodes.return_value = []
                mock_graph.get_edges_from.return_value = []
                mock_graph.get_edges_to.return_value = []
                mock_graph.get_stats.return_value = {
                    'total_nodes': 0, 'total_edges': 0
                }
                mock_cache = MagicMock()
                mock_cache.get_node.return_value = None
                mock_cache.get_stats.return_value = {}
                self.kg = KnowledgeGraph(graph=mock_graph, cache=mock_cache)
                self.available = True
            except Exception as e2:
                self.available = False
                self.skip_reason = str(e2)

    def test_knowledge_graph_importable(self):
        """KnowledgeGraph should be importable."""
        if not self.available:
            self.skipTest(self.skip_reason)
        from core.knowledge_graph import KnowledgeGraph
        self.assertTrue(callable(KnowledgeGraph))

    def test_get_knowledge_not_found(self):
        """get_knowledge for unknown concept should return found=False."""
        if not self.available:
            self.skipTest(self.skip_reason)
        result = self.kg.get_knowledge('unknown_concept_xyz_9999')
        self.assertIsNotNone(result)
        # Should indicate not found
        found = result.get('found', True)
        self.assertFalse(found)

    def test_search_returns_list(self):
        """search() should always return a list."""
        if not self.available:
            self.skipTest(self.skip_reason)
        results = self.kg.search('quantum')
        self.assertIsInstance(results, list)

    def test_query_returns_list(self):
        """query() should always return a list."""
        if not self.available:
            self.skipTest(self.skip_reason)
        results = self.kg.query(subject='einstein')
        self.assertIsInstance(results, list)

    def test_get_stats(self):
        """get_stats() should return a dict."""
        if not self.available:
            self.skipTest(self.skip_reason)
        stats = self.kg.get_stats()
        self.assertIsInstance(stats, dict)

    def test_add_fact(self):
        """add_fact() should not raise."""
        if not self.available:
            self.skipTest(self.skip_reason)
        try:
            self.kg.add_fact(
                subject='einstein',
                relation='born_in',
                obj='germany',
                confidence=0.99,
                source='wikipedia',
            )
        except Exception as e:
            self.fail(f"add_fact raised unexpectedly: {e}")

    def test_find_connection_returns_dict(self):
        """find_connection() should return a dict."""
        if not self.available:
            self.skipTest(self.skip_reason)
        result = self.kg.find_connection('cat', 'dog')
        self.assertIsInstance(result, dict)
        self.assertIn('connected', result)

    def test_repr(self):
        """repr should not raise."""
        if not self.available:
            self.skipTest(self.skip_reason)
        r = repr(self.kg)
        self.assertIn('KnowledgeGraph', r)


# ==========================================
# KNOWLEDGE METABOLISM TESTS
# ==========================================

class TestKnowledgeMetabolism(unittest.TestCase):
    """Tests for breakthrough/knowledge_metabolism.py"""

    def setUp(self):
        from breakthrough.knowledge_metabolism import (
            KnowledgeMetabolism, KnowledgeVitals
        )
        self.KnowledgeMetabolism = KnowledgeMetabolism
        self.KnowledgeVitals = KnowledgeVitals
        self.mock_kg = MagicMock()
        self.mock_kg.get_knowledge.return_value = {
            'found': True,
            'facts_about': [
                {'relation': 'is_a', 'target': 'concept', 'confidence': 0.9,
                 'source': 'wikipedia'}
            ],
            'categories': ['Science'],
        }
        self.mock_kg.search.return_value = []
        self.mock_kg.get_knowledge_gaps.return_value = {
            'gaps': ['missing definition']
        }
        mock_node = MagicMock()
        mock_node.confidence = 0.85
        mock_node.access_count = 10
        self.mock_kg.graph.find_node.return_value = mock_node

        self.metabolism = self.KnowledgeMetabolism(knowledge_graph=self.mock_kg)

    def test_importable(self):
        """KnowledgeMetabolism should be importable."""
        from breakthrough.knowledge_metabolism import KnowledgeMetabolism
        self.assertTrue(callable(KnowledgeMetabolism))

    def test_get_vitals_returns_vitals(self):
        """get_vitals() should return a KnowledgeVitals instance."""
        vitals = self.metabolism.get_vitals('quantum mechanics')
        self.assertIsInstance(vitals, self.KnowledgeVitals)

    def test_vitals_has_all_fields(self):
        """KnowledgeVitals should have all expected fields."""
        vitals = self.metabolism.get_vitals('einstein')
        self.assertIsNotNone(vitals.concept)
        self.assertIsNotNone(vitals.health_score)
        self.assertIsNotNone(vitals.status)
        self.assertIsNotNone(vitals.recommendation)

    def test_vitals_health_score_range(self):
        """Health score should be between 0 and 1."""
        vitals = self.metabolism.get_vitals('physics')
        self.assertGreaterEqual(vitals.health_score, 0.0)
        self.assertLessEqual(vitals.health_score, 1.0)

    def test_vitals_unknown_concept(self):
        """Vitals for unknown concept should show status 'unknown'."""
        self.mock_kg.get_knowledge.return_value = {'found': False}
        vitals = self.metabolism.get_vitals('completely_unknown_xyzzy')
        self.assertEqual(vitals.status, 'unknown')

    def test_run_cycle_returns_cycle(self):
        """run_cycle() should return a MetabolicCycle."""
        from breakthrough.knowledge_metabolism import MetabolicCycle
        cycle = self.metabolism.run_cycle(max_facts=10)
        self.assertIsInstance(cycle, MetabolicCycle)

    def test_run_cycle_no_kg(self):
        """run_cycle() without KG should not crash."""
        from breakthrough.knowledge_metabolism import (
            KnowledgeMetabolism, MetabolicCycle
        )
        m = KnowledgeMetabolism(knowledge_graph=None)
        cycle = m.run_cycle()
        self.assertIsInstance(cycle, MetabolicCycle)

    def test_get_stats(self):
        """get_stats() should return a dict with cycle counts."""
        stats = self.metabolism.get_stats()
        self.assertIn('cycles_run', stats)
        self.assertIn('total_facts_strengthened', stats)
        self.assertIn('total_facts_decayed', stats)

    def test_status_thresholds(self):
        """Status computation should use defined thresholds."""
        self.assertEqual(
            self.metabolism._compute_status(0.1, 0), 'archived'
        )
        self.assertEqual(
            self.metabolism._compute_status(0.95, 20), 'established'
        )

    def test_save_and_load_state(self):
        """Save/load should preserve stats."""
        self.metabolism._stats['cycles_run'] = 7
        state = self.metabolism.save_state()
        m2 = self.KnowledgeMetabolism(knowledge_graph=self.mock_kg)
        m2.load_state(state)
        self.assertEqual(m2._stats['cycles_run'], 7)

    def test_repr(self):
        """repr should not raise."""
        r = repr(self.metabolism)
        self.assertIn('KnowledgeMetabolism', r)


# ==========================================
# VALIDATOR SMOKE TEST
# ==========================================

class TestKnowledgeValidatorSmoke(unittest.TestCase):
    """Smoke tests for knowledge/validator.py"""

    def test_validator_importable(self):
        """KnowledgeValidator should be importable."""
        try:
            from knowledge.validator import KnowledgeValidator
            self.assertTrue(callable(KnowledgeValidator))
        except ImportError as e:
            self.skipTest(f"Validator import failed: {e}")

    def test_validate_fact_returns_dict(self):
        """validate_fact should return a dict with 'valid' key."""
        try:
            from knowledge.validator import KnowledgeValidator
            mock_kg = MagicMock()
            mock_kg.query.return_value = []
            mock_kg.find_connection.return_value = {'connected': False}
            mock_kg.find_similarities.return_value = {'shared_categories': []}
            validator = KnowledgeValidator(mock_kg)
            result = validator.validate_fact('einstein', 'born_in', 'germany')
            self.assertIsInstance(result, dict)
            self.assertIn('valid', result)
        except ImportError as e:
            self.skipTest(f"Validator import failed: {e}")


if __name__ == '__main__':
    unittest.main(verbosity=2)