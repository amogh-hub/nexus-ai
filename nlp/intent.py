"""
NEXUS AI - Intent Classifier
===============================
Classifies user query intent for optimal routing.

Determines WHAT the user wants so NEXUS can decide
HOW to answer - via knowledge lookup, reasoning,
learning, or a combination.
"""

import re
from typing import Dict, List, Tuple, Optional
from nlp.tokenizer import NexusTokenizer
from utils.logger import get_logger

logger = get_logger("intent")


class Intent:
    """Represents a classified intent with confidence."""

    __slots__ = ['name', 'confidence', 'category', 'requires_reasoning',
                 'requires_learning', 'requires_search']

    def __init__(self, name: str, confidence: float = 0.5,
                 category: str = "general"):
        self.name = name
        self.confidence = confidence
        self.category = category
        self.requires_reasoning = False
        self.requires_learning = False
        self.requires_search = False

    def to_dict(self) -> Dict:
        return {
            'name': self.name,
            'confidence': self.confidence,
            'category': self.category,
            'requires_reasoning': self.requires_reasoning,
            'requires_learning': self.requires_learning,
            'requires_search': self.requires_search
        }

    def __repr__(self):
        return f"<Intent: {self.name} ({self.confidence:.2f})>"


class IntentClassifier:
    """
    Classifies user input into actionable intents.

    Intent Categories:
    - KNOWLEDGE: Factual lookups from the knowledge graph
    - REASONING: Requires inference and logical reasoning
    - LEARNING: Needs to learn something new
    - META: Questions about NEXUS itself
    - SOCIAL: Greetings, thanks, etc.
    - COMMAND: System commands
    """

    # Intent definitions with trigger patterns and keywords
    INTENT_RULES = {
        # Knowledge retrieval intents
        'factual_lookup': {
            'category': 'knowledge',
            'keywords': ['what is', 'who is', 'where is', 'when was',
                        'when did', 'how many', 'how much', 'how old',
                        'what are', 'who are', 'name of'],
            'patterns': [r'^(?:what|who|where|when)\s+'],
            'requires_reasoning': False,
            'requires_search': True
        },
        'definition_request': {
            'category': 'knowledge',
            'keywords': ['define', 'definition', 'what does', 'meaning of',
                        'what is a', 'what is an', 'what is the'],
            'patterns': [r'^define\s+', r'what\s+(?:does|is)\s+.+\s+mean'],
            'requires_reasoning': False,
            'requires_search': True
        },
        'property_lookup': {
            'category': 'knowledge',
            'keywords': ['capital of', 'population of', 'area of',
                        'height of', 'length of', 'size of', 'color of',
                        'age of', 'weight of', 'speed of'],
            'patterns': [r'(?:what|how)\s+(?:is|are)\s+the\s+\w+\s+of'],
            'requires_reasoning': False,
            'requires_search': True
        },

        # Reasoning intents
        'comparison': {
            'category': 'reasoning',
            'keywords': ['compare', 'difference between', 'similar to',
                        'versus', 'vs', 'differ from', 'similarities',
                        'differences', 'better than', 'worse than'],
            'patterns': [r'(?:compare|difference|similar)', r'(.+)\s+vs?\s+(.+)'],
            'requires_reasoning': True,
            'requires_search': True
        },
        'relationship_query': {
            'category': 'reasoning',
            'keywords': ['related to', 'connection between', 'relationship',
                        'how are', 'connected', 'link between',
                        'associated with'],
            'patterns': [r'how\s+(?:is|are)\s+.+\s+related'],
            'requires_reasoning': True,
            'requires_search': True
        },
        'causal_query': {
            'category': 'reasoning',
            'keywords': ['why', 'cause', 'because', 'reason',
                        'leads to', 'result in', 'effect of',
                        'consequence', 'due to'],
            'patterns': [r'^why\s+', r'what\s+(?:causes?|caused)'],
            'requires_reasoning': True,
            'requires_search': True
        },
        'explanation_request': {
            'category': 'reasoning',
            'keywords': ['explain', 'how does', 'how do', 'how is',
                        'describe', 'elaborate', 'tell me how',
                        'mechanism', 'process'],
            'patterns': [r'^(?:explain|describe)\s+', r'^how\s+does'],
            'requires_reasoning': True,
            'requires_search': True
        },
        'problem_solving': {
            'category': 'reasoning',
            'keywords': ['solve', 'calculate', 'compute', 'figure out',
                        'work out', 'find the answer', 'what if',
                        'prove', 'verify'],
            'patterns': [r'^(?:solve|calculate|prove)\s+'],
            'requires_reasoning': True,
            'requires_search': False
        },

        # List/exploration intents
        'list_request': {
            'category': 'knowledge',
            'keywords': ['list', 'list all', 'types of', 'kinds of',
                        'examples of', 'name all', 'show all',
                        'give me examples', 'enumerate'],
            'patterns': [r'^(?:list|name|show|give)\s+'],
            'requires_reasoning': False,
            'requires_search': True
        },
        'exploration': {
            'category': 'knowledge',
            'keywords': ['tell me about', 'know about', 'learn about',
                        'information about', 'everything about',
                        'more about', 'details about'],
            'patterns': [r'(?:tell|know|learn)\s+(?:me\s+)?about'],
            'requires_reasoning': False,
            'requires_search': True
        },

        # Verification intents
        'fact_check': {
            'category': 'reasoning',
            'keywords': ['is it true', 'is that correct', 'verify',
                        'fact check', 'really', 'actually',
                        'is it a fact'],
            'patterns': [r'^is\s+it\s+(?:true|correct)'],
            'requires_reasoning': True,
            'requires_search': True
        },
        'yes_no_question': {
            'category': 'knowledge',
            'keywords': [],
            'patterns': [r'^(?:is|are|was|were|does|do|did|can|could|will|would|has|have)\s+'],
            'requires_reasoning': False,
            'requires_search': True
        },

        # Meta intents (about NEXUS itself)
        'meta_help': {
            'category': 'meta',
            'keywords': ['help', 'what can you do', 'how to use',
                        'features', 'capabilities', 'commands',
                        'how do i', 'tutorial'],
            'patterns': [r'^help', r'what\s+can\s+you'],
            'requires_reasoning': False,
            'requires_search': False
        },
        'meta_stats': {
            'category': 'meta',
            'keywords': ['stats', 'statistics', 'how much do you know',
                        'knowledge count', 'status', 'how many facts',
                        'how many concepts', 'database size'],
            'patterns': [r'(?:stats|statistics|status)'],
            'requires_reasoning': False,
            'requires_search': False
        },
        'meta_learning': {
            'category': 'meta',
            'keywords': ['what have you learned', 'learning progress',
                        'learning status', 'training', 'recent learning'],
            'patterns': [r'(?:learn|training|progress)'],
            'requires_reasoning': False,
            'requires_search': False
        },

        # Social intents
        'greeting': {
            'category': 'social',
            'keywords': ['hello', 'hi', 'hey', 'good morning',
                        'good afternoon', 'good evening', 'howdy',
                        'greetings', 'sup', 'yo'],
            'patterns': [r'^(?:hello|hi|hey|greetings|howdy)'],
            'requires_reasoning': False,
            'requires_search': False
        },
        'gratitude': {
            'category': 'social',
            'keywords': ['thank', 'thanks', 'thank you', 'appreciate',
                        'grateful', 'thx', 'ty'],
            'patterns': [r'(?:thank|thanks|thx|ty)'],
            'requires_reasoning': False,
            'requires_search': False
        },
        'farewell': {
            'category': 'social',
            'keywords': ['bye', 'goodbye', 'see you', 'later',
                        'exit', 'quit', 'farewell'],
            'patterns': [r'^(?:bye|goodbye|farewell|exit|quit)'],
            'requires_reasoning': False,
            'requires_search': False
        },

        # Command intents
        'learn_command': {
            'category': 'command',
            'keywords': ['learn about', 'study', 'research', 'fetch',
                        'read about', 'get information about'],
            'patterns': [r'^(?:learn|study|research|fetch)\s+'],
            'requires_reasoning': False,
            'requires_learning': True
        },
    }

    def __init__(self):
        self.tokenizer = NexusTokenizer()

        # Compile patterns
        self._compiled_rules = {}
        for intent_name, rules in self.INTENT_RULES.items():
            compiled_patterns = []
            for pattern in rules.get('patterns', []):
                try:
                    compiled_patterns.append(
                        re.compile(pattern, re.IGNORECASE)
                    )
                except re.error:
                    pass
            self._compiled_rules[intent_name] = {
                **rules,
                'compiled_patterns': compiled_patterns
            }

        self._stats = {
            'classifications': 0,
            'intent_counts': {}
        }

        logger.info("Intent Classifier initialized")

    def classify(self, query: str) -> Intent:
        """
        Classify a query into an intent.
        Returns the best matching Intent.
        """
        if not query or not query.strip():
            return Intent('empty', 0.0, 'meta')

        self._stats['classifications'] += 1
        query_lower = query.lower().strip()

        # Score each intent
        scores = {}
        for intent_name, rules in self._compiled_rules.items():
            score = self._score_intent(query_lower, rules)
            if score > 0:
                scores[intent_name] = score

        if not scores:
            # Default to exploration
            intent = Intent('exploration', 0.4, 'knowledge')
            intent.requires_search = True
            return intent

        # Get best match
        best_intent = max(scores, key=scores.get)
        best_score = scores[best_intent]
        rules = self._compiled_rules[best_intent]

        intent = Intent(
            name=best_intent,
            confidence=min(best_score, 1.0),
            category=rules.get('category', 'general')
        )
        intent.requires_reasoning = rules.get('requires_reasoning', False)
        intent.requires_learning = rules.get('requires_learning', False)
        intent.requires_search = rules.get('requires_search', False)

        # Track stats
        self._stats['intent_counts'][best_intent] = (
            self._stats['intent_counts'].get(best_intent, 0) + 1
        )

        logger.debug(f"Intent: {intent}")
        return intent

    def classify_detailed(self, query: str) -> Dict:
        """
        Detailed classification with all scored intents.
        """
        query_lower = query.lower().strip()

        all_scores = {}
        for intent_name, rules in self._compiled_rules.items():
            score = self._score_intent(query_lower, rules)
            if score > 0.1:
                all_scores[intent_name] = round(score, 3)

        # Sort by score
        sorted_intents = sorted(
            all_scores.items(),
            key=lambda x: x[1],
            reverse=True
        )

        best = self.classify(query)

        return {
            'query': query,
            'best_intent': best.to_dict(),
            'all_intents': dict(sorted_intents),
            'intent_count': len(sorted_intents)
        }

    def _score_intent(self, query_lower: str, rules: Dict) -> float:
        """Score how well a query matches an intent's rules."""
        score = 0.0

        # Keyword matching
        keywords = rules.get('keywords', [])
        for keyword in keywords:
            if keyword in query_lower:
                # Exact phrase match is stronger
                score += 0.4
                # Bonus for match at the start
                if query_lower.startswith(keyword):
                    score += 0.2

        # Pattern matching
        for compiled in rules.get('compiled_patterns', []):
            if compiled.search(query_lower):
                score += 0.5

        # Normalize by number of triggers
        max_triggers = len(keywords) + len(rules.get('patterns', []))
        if max_triggers > 0:
            score = score / max(max_triggers * 0.3, 1)

        return min(score, 1.0)

    def get_stats(self) -> Dict:
        """Get classification statistics."""
        return self._stats.copy()

    def __repr__(self):
        return (
            f"<IntentClassifier: "
            f"{self._stats['classifications']} classified, "
            f"{len(self.INTENT_RULES)} intents>"
        )