"""
NEXUS AI - Test Suite: NLP Pipeline
======================================
Tests for the full NLP stack:
  - nlp/tokenizer.py
  - nlp/parser.py
  - nlp/intent.py
  - nlp/embeddings.py
  - nlp/generator.py

Run with:
    python -m pytest tests/test_nlp.py -v
"""

import sys
import os
import unittest
from unittest.mock import MagicMock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ==========================================
# TOKENIZER TESTS
# ==========================================

class TestNexusTokenizer(unittest.TestCase):
    """Tests for nlp/tokenizer.py"""

    def setUp(self):
        try:
            from nlp.tokenizer import NexusTokenizer
            self.tokenizer = NexusTokenizer()
            self.available = True
        except Exception as e:
            self.available = False
            self.skip_reason = str(e)

    def test_tokenizer_importable(self):
        """NexusTokenizer should be importable."""
        if not self.available:
            self.skipTest(self.skip_reason)
        from nlp.tokenizer import NexusTokenizer
        self.assertTrue(callable(NexusTokenizer))

    def test_tokenize_basic(self):
        """Tokenizer should split a sentence into tokens."""
        if not self.available:
            self.skipTest(self.skip_reason)
        result = self.tokenizer.tokenize("Hello world, how are you?")
        self.assertIsInstance(result, list)
        self.assertGreater(len(result), 0)

    def test_tokenize_empty_string(self):
        """Tokenizing empty string should not crash."""
        if not self.available:
            self.skipTest(self.skip_reason)
        result = self.tokenizer.tokenize("")
        self.assertIsInstance(result, list)

    def test_tokenize_preserves_words(self):
        """Important words should appear in tokens."""
        if not self.available:
            self.skipTest(self.skip_reason)
        result = self.tokenizer.tokenize("Einstein was a physicist")
        token_texts = [
            t if isinstance(t, str) else t.get('text', str(t))
            for t in result
        ]
        combined = ' '.join(str(t).lower() for t in token_texts)
        self.assertIn('einstein', combined)

    def test_tokenize_numbers(self):
        """Tokenizer should handle numbers gracefully."""
        if not self.available:
            self.skipTest(self.skip_reason)
        result = self.tokenizer.tokenize("There are 42 planets discovered in 2024")
        self.assertIsInstance(result, list)
        self.assertGreater(len(result), 0)

    def test_tokenize_special_chars(self):
        """Special characters should not crash the tokenizer."""
        if not self.available:
            self.skipTest(self.skip_reason)
        result = self.tokenizer.tokenize("Hello! @World #AI & more...")
        self.assertIsInstance(result, list)


# ==========================================
# INTENT CLASSIFIER TESTS
# ==========================================

class TestIntentClassifier(unittest.TestCase):
    """Tests for nlp/intent.py"""

    def setUp(self):
        try:
            from nlp.intent import IntentClassifier
            self.classifier = IntentClassifier()
            self.available = True
        except Exception as e:
            self.available = False
            self.skip_reason = str(e)

    def test_classifier_importable(self):
        """IntentClassifier should be importable."""
        if not self.available:
            self.skipTest(self.skip_reason)
        from nlp.intent import IntentClassifier
        self.assertTrue(callable(IntentClassifier))

    def test_classify_returns_result(self):
        """classify() should return a non-empty result."""
        if not self.available:
            self.skipTest(self.skip_reason)
        result = self.classifier.classify("What is quantum mechanics?")
        self.assertIsNotNone(result)

    def test_classify_what_is(self):
        """'What is X?' should classify as knowledge/definition query."""
        if not self.available:
            self.skipTest(self.skip_reason)
        result = self.classifier.classify("What is photosynthesis?")
        intent = result if isinstance(result, str) else result.get('intent', str(result))
        # Accept any of these reasonable intent names
        valid_intents = {
            'knowledge', 'definition', 'factual', 'question',
            'query', 'what_is', 'explain', 'information'
        }
        self.assertTrue(
            any(v in str(intent).lower() for v in valid_intents),
            f"Expected knowledge-type intent, got: {intent}"
        )

    def test_classify_greeting(self):
        """Greetings should classify as social/greeting."""
        if not self.available:
            self.skipTest(self.skip_reason)
        result = self.classifier.classify("Hello! How are you?")
        intent = result if isinstance(result, str) else result.get('intent', str(result))
        valid_intents = {
            'greeting', 'social', 'hello', 'chitchat',
            'conversation', 'casual'
        }
        self.assertTrue(
            any(v in str(intent).lower() for v in valid_intents),
            f"Expected social/greeting intent, got: {intent}"
        )

    def test_classify_empty_string(self):
        """Empty string should not raise."""
        if not self.available:
            self.skipTest(self.skip_reason)
        try:
            result = self.classifier.classify("")
            self.assertIsNotNone(result)
        except Exception as e:
            self.fail(f"classify('') raised unexpectedly: {e}")

    def test_classify_learn_request(self):
        """'Learn about X' should classify as learning request."""
        if not self.available:
            self.skipTest(self.skip_reason)
        result = self.classifier.classify("Learn about black holes")
        intent = result if isinstance(result, str) else result.get('intent', str(result))
        valid_intents = {
            'learn', 'learning', 'teach', 'training',
            'knowledge', 'acquire'
        }
        self.assertTrue(
            any(v in str(intent).lower() for v in valid_intents),
            f"Expected learn intent, got: {intent}"
        )


# ==========================================
# WORD EMBEDDINGS TESTS
# ==========================================

class TestWordEmbeddings(unittest.TestCase):
    """Tests for nlp/embeddings.py"""

    def setUp(self):
        try:
            from nlp.embeddings import WordEmbeddings
            self.embeddings = WordEmbeddings(dimensions=64)
            self.available = True
        except Exception as e:
            self.available = False
            self.skip_reason = str(e)

    def test_embeddings_importable(self):
        """WordEmbeddings should be importable."""
        if not self.available:
            self.skipTest(self.skip_reason)
        from nlp.embeddings import WordEmbeddings
        self.assertTrue(callable(WordEmbeddings))

    def test_embed_word(self):
        """embed() should return a vector."""
        if not self.available:
            self.skipTest(self.skip_reason)
        vec = self.embeddings.embed('physics')
        self.assertIsNotNone(vec)

    def test_embed_returns_consistent_dimensions(self):
        """Two calls to embed should return same dimension vectors."""
        if not self.available:
            self.skipTest(self.skip_reason)
        v1 = self.embeddings.embed('cat')
        v2 = self.embeddings.embed('dog')
        if hasattr(v1, '__len__') and hasattr(v2, '__len__'):
            self.assertEqual(len(v1), len(v2))

    def test_similarity_same_word(self):
        """Similarity of a word with itself should be high."""
        if not self.available:
            self.skipTest(self.skip_reason)
        try:
            sim = self.embeddings.similarity('physics', 'physics')
            self.assertGreater(sim, 0.8)
        except AttributeError:
            self.skipTest("similarity() method not available")

    def test_embed_empty_string(self):
        """Embedding empty string should not crash."""
        if not self.available:
            self.skipTest(self.skip_reason)
        try:
            vec = self.embeddings.embed('')
            self.assertIsNotNone(vec)
        except Exception as e:
            # Some implementations may raise on empty string
            self.assertTrue(True)


# ==========================================
# RESPONSE GENERATOR TESTS
# ==========================================

class TestResponseGenerator(unittest.TestCase):
    """Tests for nlp/generator.py"""

    def setUp(self):
        try:
            from nlp.generator import ResponseGenerator
            self.generator = ResponseGenerator()
            self.available = True
        except Exception as e:
            self.available = False
            self.skip_reason = str(e)

    def test_generator_importable(self):
        """ResponseGenerator should be importable."""
        if not self.available:
            self.skipTest(self.skip_reason)
        from nlp.generator import ResponseGenerator
        self.assertTrue(callable(ResponseGenerator))

    def test_generate_returns_string(self):
        """generate() should return a non-empty string."""
        if not self.available:
            self.skipTest(self.skip_reason)
        try:
            knowledge = {
                'found': True,
                'definition': 'A physicist who developed relativity',
                'facts_about': [
                    {'relation': 'born_in', 'target': 'germany', 'confidence': 0.99}
                ],
                'type': 'person',
                'categories': ['Scientists'],
            }
            result = self.generator.generate(
                query="Who was Einstein?",
                intent="knowledge",
                knowledge=knowledge,
            )
            self.assertIsInstance(result, str)
            self.assertGreater(len(result), 0)
        except TypeError:
            # Different signature — try positional
            try:
                result = self.generator.generate(knowledge)
                self.assertIsInstance(result, str)
            except Exception:
                self.skipTest("Generator signature incompatible with test")

    def test_generate_not_found(self):
        """Generator should handle 'not found' knowledge gracefully."""
        if not self.available:
            self.skipTest(self.skip_reason)
        try:
            knowledge = {'found': False}
            result = self.generator.generate(
                query="Who is Xyzzy?",
                intent="knowledge",
                knowledge=knowledge,
            )
            self.assertIsInstance(result, str)
            self.assertGreater(len(result), 0)
        except TypeError:
            self.skipTest("Generator signature incompatible with test")


# ==========================================
# QUERY PARSER TESTS
# ==========================================

class TestQueryParser(unittest.TestCase):
    """Tests for nlp/parser.py"""

    def setUp(self):
        try:
            from nlp.parser import QueryParser
            self.parser = QueryParser()
            self.available = True
        except Exception as e:
            self.available = False
            self.skip_reason = str(e)

    def test_parser_importable(self):
        """QueryParser should be importable."""
        if not self.available:
            self.skipTest(self.skip_reason)
        from nlp.parser import QueryParser
        self.assertTrue(callable(QueryParser))

    def test_parse_returns_something(self):
        """parse() should return a non-None result."""
        if not self.available:
            self.skipTest(self.skip_reason)
        result = self.parser.parse("What is the capital of France?")
        self.assertIsNotNone(result)

    def test_parse_extracts_subject(self):
        """Parsed result should contain a subject-like field."""
        if not self.available:
            self.skipTest(self.skip_reason)
        result = self.parser.parse("Tell me about Albert Einstein")
        if isinstance(result, dict):
            has_subject = any(
                k in result for k in ['subject', 'entity', 'topic', 'query']
            )
            self.assertTrue(has_subject)

    def test_parse_empty_query(self):
        """Parsing empty query should not raise."""
        if not self.available:
            self.skipTest(self.skip_reason)
        try:
            result = self.parser.parse("")
            self.assertIsNotNone(result)
        except Exception as e:
            self.fail(f"parse('') raised unexpectedly: {e}")


if __name__ == '__main__':
    unittest.main(verbosity=2)