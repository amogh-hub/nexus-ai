"""
NEXUS AI - Test Suite: Core Engine
=====================================
End-to-end tests for the NexusEngine and Reasoner.

Run with:
    python -m pytest tests/test_engine.py -v
"""

import sys
import os
import unittest
from unittest.mock import MagicMock, patch

# Make sure the project root is on the path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ==========================================
# REASONER TESTS
# ==========================================

class TestReasoner(unittest.TestCase):
    """Tests for core/reasoner.py"""

    def setUp(self):
        """Create a Reasoner with a mocked knowledge graph."""
        from core.reasoner import Reasoner, ReasoningRequest
        self.ReasoningRequest = ReasoningRequest
        self.mock_kg = MagicMock()
        self.mock_kg.get_knowledge.return_value = {
            'found': True,
            'definition': 'A test concept',
            'facts_about': [
                {'relation': 'is_a', 'target': 'thing', 'confidence': 0.9}
            ],
            'categories': ['Test'],
            'type': 'concept',
        }
        self.mock_kg.find_connection.return_value = {
            'connected': True,
            'path': [{'label': 'A'}, {'label': 'B', 'relation': 'is_a'}],
            'path_length': 2,
            'explanation': 'A → is_a → B',
        }
        self.mock_kg.query.return_value = []
        self.mock_kg.find_similarities.return_value = {'similarity_score': 0.5}

        self.reasoner = Reasoner(knowledge_graph=self.mock_kg)

    def test_initialize(self):
        """Reasoner should initialize successfully."""
        result = self.reasoner.initialize(self.mock_kg)
        self.assertTrue(result)

    def test_detect_reasoning_type_analogical(self):
        """Should detect analogical reasoning from 'like' keyword."""
        r_type = self.reasoner._detect_reasoning_type(
            "How is the heart like a pump?", "heart", "pump"
        )
        self.assertEqual(r_type, 'analogical')

    def test_detect_reasoning_type_causal(self):
        """Should detect causal reasoning from 'cause' keyword."""
        r_type = self.reasoner._detect_reasoning_type(
            "What causes inflation?", "inflation", ""
        )
        self.assertEqual(r_type, 'causal')

    def test_detect_reasoning_type_classification(self):
        """Should detect classification from 'is a' keyword."""
        r_type = self.reasoner._detect_reasoning_type(
            "Is a whale a mammal?", "whale", "mammal"
        )
        self.assertEqual(r_type, 'classification')

    def test_detect_reasoning_type_hypothetical(self):
        """Should detect hypothetical from 'what if' keyword."""
        r_type = self.reasoner._detect_reasoning_type(
            "What if gravity disappeared?", "gravity", ""
        )
        self.assertEqual(r_type, 'hypothetical')

    def test_quick_reason_returns_response(self):
        """quick_reason should always return a ReasoningResponse."""
        from core.reasoner import ReasoningResponse
        response = self.reasoner.quick_reason("What is a planet?", "planet")
        self.assertIsInstance(response, ReasoningResponse)
        self.assertIsNotNone(response.conclusion)

    def test_reason_deductive(self):
        """Deductive reasoning should return connected path."""
        request = self.ReasoningRequest(
            query="How are humans and mammals related?",
            reasoning_type='deductive',
            subject='human',
            target='mammal',
        )
        response = self.reasoner.reason(request)
        self.assertIsNotNone(response)
        self.assertGreater(response.confidence, 0.0)

    def test_reason_causal(self):
        """Causal reasoning should query cause/effect relations."""
        self.mock_kg.query.return_value = [
            {'subject': 'fire', 'relation': 'causes', 'object': 'smoke',
             'confidence': 0.95}
        ]
        request = self.ReasoningRequest(
            query="What does fire cause?",
            reasoning_type='causal',
            subject='fire',
        )
        response = self.reasoner.reason(request)
        self.assertIsNotNone(response)

    def test_reason_handles_exception(self):
        """Reasoning should gracefully handle internal errors."""
        self.mock_kg.find_connection.side_effect = RuntimeError("DB error")
        request = self.ReasoningRequest(
            query="Connect X to Y",
            reasoning_type='deductive',
            subject='X',
            target='Y',
        )
        response = self.reasoner.reason(request)
        self.assertIsNotNone(response)

    def test_get_available_types(self):
        """Should return all supported reasoning types."""
        types = self.reasoner.get_available_types()
        self.assertIn('deductive', types)
        self.assertIn('analogical', types)
        self.assertIn('causal', types)
        self.assertIn('problem_solving', types)

    def test_get_stats(self):
        """Stats dict should have expected keys."""
        stats = self.reasoner.get_stats()
        self.assertIn('requests_processed', stats)
        self.assertIn('successful', stats)
        self.assertIn('avg_confidence', stats)

    def test_stats_increment(self):
        """Stats should increment with each request."""
        initial = self.reasoner.get_stats()['requests_processed']
        self.reasoner.quick_reason("test query")
        updated = self.reasoner.get_stats()['requests_processed']
        self.assertEqual(updated, initial + 1)


# ==========================================
# NEXUS ENGINE SMOKE TESTS
# ==========================================

class TestNexusEngineSmoke(unittest.TestCase):
    """
    Smoke tests for core/engine.py.
    These test that the engine initializes and routes queries
    without crashing — not correctness of results.
    """

    @patch('core.engine.KnowledgeGraph')
    @patch('core.engine.Memory')
    @patch('core.engine.NexusTokenizer')
    @patch('core.engine.QueryParser')
    @patch('core.engine.IntentClassifier')
    @patch('core.engine.WordEmbeddings')
    @patch('core.engine.ResponseGenerator')
    @patch('core.engine.LogicEngine')
    @patch('core.engine.InferenceEngine')
    @patch('core.engine.ProblemSolver')
    @patch('core.engine.ProofGenerator')
    @patch('core.engine.ContinuousTrainer')
    @patch('core.engine.PatternLearner')
    @patch('core.engine.FeedbackLoop')
    @patch('core.engine.LearningScheduler')
    @patch('core.engine.QueryCache')
    @patch('core.engine.PersistenceManager')
    @patch('core.engine.PerformanceMonitor')
    def test_engine_initializes(self, *mocks):
        """Engine initialize() should return True with all mocks."""
        from core.engine import NexusEngine
        engine = NexusEngine()

        # Mock the persistence manager's restore method
        engine_mock = MagicMock()
        engine_mock.initialize.return_value = True

        result = engine.initialize()
        self.assertTrue(result)

    def test_engine_class_exists(self):
        """NexusEngine class should be importable."""
        try:
            from core.engine import NexusEngine
            self.assertTrue(hasattr(NexusEngine, 'initialize'))
            self.assertTrue(hasattr(NexusEngine, 'process_query'))
        except ImportError as e:
            self.skipTest(f"Engine import failed (deps missing): {e}")


# ==========================================
# LEARNER TESTS
# ==========================================

class TestLearner(unittest.TestCase):
    """Tests for core/learner.py"""

    def setUp(self):
        from core.learner import Learner
        self.mock_kg = MagicMock()
        self.mock_kg.get_knowledge.return_value = {
            'found': True, 'facts_about': []
        }
        self.mock_kg.get_knowledge_gaps.return_value = {
            'gaps': ['missing definition']
        }

        # Patch the sub-systems
        self.patcher_trainer = patch('core.learner.ContinuousTrainer')
        self.patcher_pattern = patch('core.learner.PatternLearner')
        self.patcher_feedback = patch('core.learner.FeedbackLoop')
        self.patcher_scheduler = patch('core.learner.LearningScheduler')

        self.mock_trainer_cls = self.patcher_trainer.start()
        self.mock_pattern_cls = self.patcher_pattern.start()
        self.mock_feedback_cls = self.patcher_feedback.start()
        self.mock_scheduler_cls = self.patcher_scheduler.start()

        # Configure trainer mock
        self.mock_trainer = MagicMock()
        self.mock_trainer._running = False
        self.mock_trainer.get_stats.return_value = {'articles_processed': 0}
        self.mock_trainer.save_state.return_value = {}
        self.mock_trainer.learn_topic.return_value = {
            'status': 'learned', 'facts_added': 12, 'topic': 'test topic'
        }
        self.mock_trainer_cls.return_value = self.mock_trainer

        from core.learner import Learner
        self.learner = Learner(knowledge_graph=self.mock_kg)
        self.learner.initialize()

    def tearDown(self):
        self.patcher_trainer.stop()
        self.patcher_pattern.stop()
        self.patcher_feedback.stop()
        self.patcher_scheduler.stop()

    def test_initialize_returns_true(self):
        """Learner.initialize() should return True."""
        from core.learner import Learner
        l2 = Learner(knowledge_graph=self.mock_kg)
        result = l2.initialize()
        self.assertTrue(result)

    def test_is_learning_false_when_stopped(self):
        """is_learning() should be False when trainer._running is False."""
        self.assertFalse(self.learner.is_learning())

    def test_learn_topic_returns_dict(self):
        """learn_topic() should return a result dict with expected keys."""
        result = self.learner.learn_topic("quantum mechanics")
        self.assertIn('success', result)
        self.assertIn('facts_learned', result)
        self.assertIn('topic', result)
        self.assertEqual(result['topic'], 'quantum mechanics')
        self.assertEqual(result['facts_learned'], 12)
        self.assertTrue(result['success'])

    def test_get_status_returns_status(self):
        """get_status() should return a LearningStatus."""
        from core.learner import LearningStatus
        status = self.learner.get_status()
        self.assertIsInstance(status, LearningStatus)

    def test_get_stats_has_keys(self):
        """Stats should contain all expected keys."""
        stats = self.learner.get_stats()
        self.assertIn('articles_processed', stats)
        self.assertIn('total_facts_learned', stats)
        self.assertIn('feedback_events', stats)

    def test_get_recent_events_empty(self):
        """Should return empty list when no events recorded."""
        events = self.learner.get_recent_events()
        self.assertIsInstance(events, list)

    def test_save_and_load_state(self):
        """Save/load cycle should preserve stats."""
        self.learner._stats['total_facts_learned'] = 42
        state = self.learner.save_state()

        new_learner = type(self.learner)(knowledge_graph=self.mock_kg)
        new_learner.initialize()
        new_learner.load_state(state)
        self.assertEqual(
            new_learner._stats['total_facts_learned'], 42
        )

    def test_repr(self):
        """repr should not raise."""
        r = repr(self.learner)
        self.assertIn('Learner', r)


if __name__ == '__main__':
    unittest.main(verbosity=2)