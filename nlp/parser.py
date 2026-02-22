"""
NEXUS AI - Natural Language Query Parser
==========================================
Parses natural language queries into structured representations
that the knowledge engine can process.

FIX v1.1:
  - Multi-word subjects are now preserved ("quantum physics" stays whole)
  - Structural parse joins all key_terms as subject when no single entity found
  - Added 'yes'/'no' confirmation detection for pending-learn context
"""

import re
from typing import Dict, List, Optional, Tuple
from nlp.tokenizer import NexusTokenizer, Token
from utils.logger import get_logger

logger = get_logger("parser")


class ParsedQuery:
    """Structured representation of a parsed query."""

    def __init__(self):
        self.original = ""
        self.intent = "unknown"
        self.subject = None
        self.relation = None
        self.object = None
        self.expected_type = None
        self.key_terms = []
        self.entities = []
        self.modifiers = []
        self.is_question = False
        self.is_comparison = False
        self.is_definition = False
        self.is_list_request = False
        self.is_affirmative = False   # NEW: "yes", "sure", "yeah"
        self.is_negative = False      # NEW: "no", "nope", "nah"
        self.confidence = 0.5
        self.sub_queries = []

    def to_dict(self) -> Dict:
        return {
            'original': self.original,
            'intent': self.intent,
            'subject': self.subject,
            'relation': self.relation,
            'object': self.object,
            'expected_type': self.expected_type,
            'key_terms': self.key_terms,
            'entities': self.entities,
            'modifiers': self.modifiers,
            'is_question': self.is_question,
            'is_comparison': self.is_comparison,
            'is_definition': self.is_definition,
            'is_list_request': self.is_list_request,
            'is_affirmative': self.is_affirmative,
            'is_negative': self.is_negative,
            'confidence': self.confidence
        }

    def __repr__(self):
        return (
            f"<ParsedQuery: intent={self.intent}, "
            f"subject={self.subject}, "
            f"relation={self.relation}>"
        )


# Words that signal affirmative confirmation
AFFIRMATIVE_WORDS = {
    'yes', 'yeah', 'yep', 'yup', 'sure', 'ok', 'okay',
    'please', 'go ahead', 'do it', 'absolutely', 'correct',
    'right', 'indeed', 'affirmative', 'of course', 'definitely'
}

# Words that signal negative confirmation
NEGATIVE_WORDS = {
    'no', 'nope', 'nah', 'never mind', 'cancel', 'stop',
    'dont', "don't", 'skip', 'not now', 'negative'
}


class QueryParser:
    """
    Parses natural language into structured queries.

    Handles:
    - Factual questions (What is X? Where is Y?)
    - Relational queries (How are X and Y related?)
    - Definition requests (Define X. What does X mean?)
    - Comparison queries (Compare X and Y)
    - List queries (List all X)
    - Property queries (What is the population of X?)
    - Yes/No questions (Is X a Y?)
    - Complex multi-part queries
    - Confirmation responses (yes/no to NEXUS questions)  ← NEW
    """

    # Query templates: (pattern, intent, subject_group, relation, object_group)
    QUERY_PATTERNS = [
        # Definition queries
        (r'^what\s+(?:is|are)\s+(?:a\s+|an\s+|the\s+)?(.+?)[\?]?$',
         'definition', 1, 'defined_as', None),
        (r'^define\s+(.+?)[\?]?$',
         'definition', 1, 'defined_as', None),
        (r'^what\s+(?:does|do)\s+(.+?)\s+mean[\?]?$',
         'definition', 1, 'defined_as', None),
        (r'^(?:explain|describe)\s+(.+?)[\?]?$',
         'explanation', 1, 'defined_as', None),

        # Capital queries
        (r'^what\s+is\s+the\s+capital\s+of\s+(.+?)[\?]?$',
         'factual_query', 1, 'capital_of', None),
        (r'^(?:what|which)\s+(?:city\s+)?is\s+the\s+capital\s+of\s+(.+?)[\?]?$',
         'factual_query', 1, 'capital_of', None),

        # Location queries
        (r'^where\s+is\s+(.+?)(?:\s+located)?[\?]?$',
         'factual_query', 1, 'located_in', None),
        (r'^(?:in\s+)?which\s+country\s+is\s+(.+?)[\?]?$',
         'factual_query', 1, 'located_in', None),

        # Person queries
        (r'^who\s+(?:is|was)\s+(.+?)[\?]?$',
         'person_query', 1, 'is_a', None),

        (r'^who\s+invented\s+(.+?)[\?]?$',
         'factual_query', 1, 'invented_by', None),

        (r'^who\s+created\s+(.+?)[\?]?$',
         'factual_query', 1, 'created_by', None),

        (r'^who\s+discovered\s+(.+?)[\?]?$',
         'factual_query', 1, 'discovered_by', None),

        (r'^who\s+developed\s+(.+?)[\?]?$',
         'factual_query', 1, 'developed_by', None),

        (r'^who\s+wrote\s+(.+?)[\?]?$',
         'factual_query', 1, 'written_by', None),

        (r'^who\s+composed\s+(.+?)[\?]?$',
         'factual_query', 1, 'composed_by', None),

        (r'^who\s+founded\s+(.+?)[\?]?$',
         'factual_query', 1, 'founded_by', None),

        # Temporal queries
        (r'^when\s+(?:was|did)\s+(.+?)(?:\s+(?:born|founded|created|discovered|invented))?[\?]?$',
         'temporal_query', 1, 'occurred_in', None),
        (r'^when\s+was\s+(.+?)\s+born[\?]?$',
         'factual_query', 1, 'born_on', None),

        # Comparison queries
        (r'^compare\s+(.+?)\s+(?:and|with|to|vs\.?)\s+(.+?)[\?]?$',
         'comparison', 1, 'compared_to', 2),
        (r'^(?:what(?:\'s|\s+is)\s+the\s+)?difference\s+between\s+(.+?)\s+and\s+(.+?)[\?]?$',
         'comparison', 1, 'differs_from', 2),
        (r'^how\s+(?:is|are)\s+(.+?)\s+(?:different\s+from|similar\s+to)\s+(.+?)[\?]?$',
         'comparison', 1, 'compared_to', 2),

        # Relationship queries
        (r'^how\s+(?:is|are)\s+(.+?)\s+(?:related|connected)\s+(?:to\s+)?(.+?)[\?]?$',
         'relationship_query', 1, 'related_to', 2),
        (r'^what\s+is\s+the\s+(?:relationship|connection)\s+between\s+(.+?)\s+and\s+(.+?)[\?]?$',
         'relationship_query', 1, 'related_to', 2),

        # Causal queries
        (r'^why\s+(?:is|are|was|were|did|does|do)\s+(.+?)[\?]?$',
         'causal_query', 1, 'caused_by', None),
        (r'^what\s+(?:causes?|caused)\s+(.+?)[\?]?$',
         'causal_query', 1, 'caused_by', None),

        # List queries
        (r'^(?:list|name|give me)\s+(?:all\s+)?(?:the\s+)?(.+?)[\?]?$',
         'list_query', 1, 'is_a', None),
        (r'^what\s+are\s+(?:all\s+)?(?:the\s+)?(.+?)[\?]?$',
         'list_query', 1, 'is_a', None),

        # Property queries
        (r'^(?:what|how)\s+(?:is|are)\s+the\s+(\w+)\s+of\s+(.+?)[\?]?$',
         'property_query', 2, None, None),

        # Exploration
        (r'^(?:tell me about|learn about|know about|information about|ask me about)\s+(.+?)[\?]?$',
         'exploration', 1, None, None),
    ]

    RELATION_KEYWORDS = {
        'capital': 'capital_of',
        'population': 'has_population',
        'area': 'has_area',
        'founded': 'founded_in',
        'invented': 'invented_by',
        'discovered': 'discovered_by',
        'born': 'born_on',
        'died': 'died_on',
        'located': 'located_in',
        'part': 'part_of',
        'member': 'member_of',
        'type': 'is_a',
        'kind': 'is_a',
        'category': 'is_a',
        'example': 'instance_of',
        'language': 'spoken_in',
        'definition': 'defined_as',
        'meaning': 'defined_as',
        'opposite': 'opposes',
        'similar': 'similar_to',
        'related': 'related_to',
        'belongs': 'belongs_to',
    }

    def __init__(self):
        self.tokenizer = NexusTokenizer()

        # Compile patterns
        self._compiled_patterns = []
        for pattern_tuple in self.QUERY_PATTERNS:
            pattern, intent, *groups = pattern_tuple
            try:
                compiled = re.compile(pattern, re.IGNORECASE)
                self._compiled_patterns.append(
                    (compiled, intent, groups)
                )
            except re.error:
                pass

        self._stats = {
            'queries_parsed': 0,
            'pattern_matches': 0,
            'fallback_parses': 0,
            'confirmations': 0,
        }

        logger.info("Query Parser initialized")

    # ==========================================
    # MAIN PARSING METHOD
    # ==========================================

    def parse(self, query: str) -> ParsedQuery:
        """
        Parse a natural language query into structured form.
        """
        if not query or not query.strip():
            parsed = ParsedQuery()
            parsed.original = query or ""
            parsed.intent = "empty"
            return parsed

        self._stats['queries_parsed'] += 1
        query = query.strip()

        # ── NEW: detect pure confirmation words first ──────────────────────
        q_lower = query.lower().strip().rstrip('!')
        if q_lower in AFFIRMATIVE_WORDS or any(
            q_lower == w for w in AFFIRMATIVE_WORDS
        ):
            parsed = ParsedQuery()
            parsed.original = query
            parsed.intent = 'confirmation'
            parsed.is_affirmative = True
            parsed.confidence = 0.95
            self._stats['confirmations'] += 1
            logger.debug(f"Confirmation detected: '{query}' → affirmative")
            return parsed

        if q_lower in NEGATIVE_WORDS or any(
            q_lower == w for w in NEGATIVE_WORDS
        ):
            parsed = ParsedQuery()
            parsed.original = query
            parsed.intent = 'confirmation'
            parsed.is_negative = True
            parsed.confidence = 0.95
            self._stats['confirmations'] += 1
            logger.debug(f"Confirmation detected: '{query}' → negative")
            return parsed
        # ──────────────────────────────────────────────────────────────────

        # Try pattern matching first (most reliable)
        parsed = self._pattern_match(query)

        if parsed and parsed.confidence > 0.6:
            self._stats['pattern_matches'] += 1
            return parsed

        # Fall back to structural analysis
        parsed = self._structural_parse(query)
        self._stats['fallback_parses'] += 1

        return parsed

    def _pattern_match(self, query: str) -> Optional[ParsedQuery]:
        """Try to match query against known patterns."""
        query_clean = query.strip().rstrip('?').strip()

        for compiled, intent, groups in self._compiled_patterns:
            match = compiled.match(query)
            if not match:
                match = compiled.match(query_clean)

            if match:
                parsed = ParsedQuery()
                parsed.original = query
                parsed.intent = intent
                parsed.is_question = query.strip().endswith('?')
                parsed.confidence = 0.85

                subj_group, rel, obj_group = (
                    groups[0] if len(groups) > 0 else None,
                    groups[1] if len(groups) > 1 else None,
                    groups[2] if len(groups) > 2 else None
                )

                if subj_group and isinstance(subj_group, int):
                    try:
                        raw_subject = match.group(subj_group).strip()
                        parsed.subject = self._normalize_entity(raw_subject)
                    except (IndexError, AttributeError):
                        pass

                if subj_group and isinstance(subj_group, int):
                    try:
                        raw_subject = match.group(subj_group).strip()
                        parsed.subject = self._normalize_entity(raw_subject)
                    
                        
                    except (IndexError, AttributeError):
                        pass

                if rel:
                    parsed.relation = rel
                    
                # If factual_query and relation set, ensure subject is correct
                if intent == 'factual_query' and parsed.subject and parsed.relation:
                    parsed.intent = 'factual_query'
                    parsed.confidence = 0.95

                parsed.is_definition = intent == 'definition'
                parsed.is_comparison = intent == 'comparison'
                parsed.is_list_request = intent == 'list_query'

                tokenized = self.tokenizer.tokenize_query(query)
                parsed.key_terms = tokenized['key_terms']
                parsed.entities = [
                    t.text for t in tokenized['entity_candidates']
                ]

                if intent == 'property_query' and not parsed.relation:
                    parsed.relation = self._detect_relation_from_query(query)

                

                logger.debug(f"Pattern match: {parsed}")
                return parsed

        return None

    def _structural_parse(self, query: str) -> ParsedQuery:
        """
        Parse query using structural analysis when patterns don't match.

        KEY FIX: When the user types a bare multi-word phrase like
        "quantum physics" or "theory of relativity", we now keep the
        FULL phrase as the subject instead of only taking the first token.
        """
        parsed = ParsedQuery()
        parsed.original = query
        parsed.confidence = 0.5

        tokenized = self.tokenizer.tokenize_query(query)
        parsed.key_terms = tokenized['key_terms']
        parsed.entities = [t.text for t in tokenized['entity_candidates']]
        parsed.is_question = tokenized['is_question']

        # Determine intent from question words
        if tokenized['question_words']:
            qword = tokenized['question_words'][0].normalized
            parsed.intent = self._intent_from_question_word(qword)
        else:
            parsed.intent = 'exploration'

        # ── FIXED subject extraction ───────────────────────────────────────
        # Priority 1: named entity candidates
        if parsed.entities:
            # If multiple entities, join them (e.g. "New York City")
            parsed.subject = parsed.entities[0]
            if len(parsed.entities) > 1:
                parsed.object = parsed.entities[1]

        elif parsed.key_terms:
            # ── THE KEY FIX ──────────────────────────────────────────────
            # Old code: parsed.subject = parsed.key_terms[0]
            # This caused "quantum physics" → subject = "quantum"
            #
            # New code: if there are no question words (it's a plain noun
            # phrase), join ALL key terms as the subject. If there ARE
            # question words, only take the first term (it's answering
            # "what is X" so X is already extracted by pattern match).
            if not tokenized['question_words']:
                # Plain noun phrase: "quantum physics", "theory of relativity"
                # Join all non-stop key_terms to preserve the full concept
                parsed.subject = ' '.join(parsed.key_terms)
            else:
                # Question already parsed by pattern; fallback takes first
                parsed.subject = parsed.key_terms[0]
                if len(parsed.key_terms) > 1:
                    parsed.object = parsed.key_terms[1]
        # ──────────────────────────────────────────────────────────────────

        # Also: if the query has NO question words and NO stop words were
        # stripped (i.e. user typed a raw concept name), use the original
        # cleaned query as the subject for maximum fidelity.
        query_stripped = query.strip().rstrip('?').strip()
        if (not tokenized['question_words']
                and parsed.subject
                and len(query_stripped.split()) <= 6):
            # Use original text (lowercased) for short bare-noun queries
            parsed.subject = query_stripped.lower()

        parsed.relation = self._detect_relation_from_query(query)

        if any(w in query.lower() for w in
               ['compare', 'difference', 'similar', 'versus', 'vs', ' and ']):
            if parsed.subject and parsed.object:
                parsed.is_comparison = True
                parsed.intent = 'comparison'

        if any(w in query.lower() for w in
               ['what is', 'define', 'meaning', 'what are']):
            parsed.is_definition = True
            if parsed.intent == 'exploration':
                parsed.intent = 'definition'

        if any(w in query.lower() for w in
               ['list', 'types of', 'kinds of', 'examples of', 'name all']):
            parsed.is_list_request = True
            parsed.intent = 'list_query'

        if parsed.subject:
            parsed.subject = self._normalize_entity(parsed.subject)

        if parsed.object:
            parsed.object = self._normalize_entity(parsed.object)

        return parsed

    # ==========================================
    # HELPER METHODS
    # ==========================================

    def _intent_from_question_word(self, qword: str) -> str:
        """Map question word to intent."""
        mapping = {
            'what': 'definition',
            'who': 'person_query',
            'where': 'location_query',
            'when': 'temporal_query',
            'why': 'causal_query',
            'how': 'explanation',
            'which': 'selection_query',
            'whose': 'possession_query',
            'whom': 'person_query',
            'explain': 'explanation',
            'describe': 'explanation',
            'define': 'definition',
            'compare': 'comparison',
            'list': 'list_query',
            'name': 'list_query',
            'tell': 'exploration'
        }
        return mapping.get(qword, 'exploration')

    def _detect_relation_from_query(self, query: str) -> Optional[str]:
        """Detect relation from query keywords."""
        query_lower = query.lower()
        for keyword, relation in self.RELATION_KEYWORDS.items():
            if keyword in query_lower:
                return relation
        return None

    
    def get_stats(self) -> Dict:
        """Get parser statistics."""
        return self._stats.copy()

    def __repr__(self):
        return (
            f"<QueryParser: {self._stats['queries_parsed']} parsed, "
            f"{self._stats['pattern_matches']} pattern matches>"
        )

    def _normalize_entity(self, text: str) -> str:
        """Normalize entity text for consistent graph lookup."""
        if not text:
            return text

        text = text.strip().lower()

        # Remove leading articles
        text = re.sub(r'^(the|a|an)\s+', '', text)

        # Remove trailing punctuation
        text = re.sub(r'[^\w\s\-]', '', text)

        # Collapse multiple spaces
        text = re.sub(r'\s+', ' ', text)

        return text.strip()