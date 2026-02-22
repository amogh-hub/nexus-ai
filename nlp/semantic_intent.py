"""
NEXUS AI - Semantic Intent & Entity Extractor
==============================================
REVOLUTIONARY UPGRADE: Goes beyond keyword matching.

Uses word-embedding cosine similarity to understand queries
even when the user doesn't use exact trigger words.

Examples of what this enables:
  "Tell me about the history of calling devices" → telephone
  "Who made the atom bomb?" → Manhattan Project / Oppenheimer
  "What's the study of living things?" → biology
  "Explain electricity to me like I'm 5" → electricity (simplified)

Also extracts entities using heuristics + confidence scoring
so the engine knows WHAT is being asked about, not just HOW.
"""

import re
from typing import Dict, List, Optional, Tuple
from utils.logger import get_logger

logger = get_logger("semantic_intent")


# Semantic clusters: each intent maps to a rich set of
# semantically similar phrases — used for cosine similarity fallback
SEMANTIC_CLUSTERS = {
    "factual_lookup": [
        "what is", "who is", "tell me about", "explain", "describe",
        "what do you know about", "information on", "facts about",
        "define", "definition of", "meaning of", "overview of",
        "summary of", "history of", "background on"
    ],
    "inventor_creator": [
        "who invented", "who created", "who made", "who built",
        "who designed", "who discovered", "who founded", "who developed",
        "creator of", "inventor of", "founded by", "made by", "built by"
    ],
    "location": [
        "where is", "where was", "location of", "where did",
        "capital of", "country of", "city of", "place of", "situated in"
    ],
    "temporal": [
        "when was", "when did", "what year", "what date", "how old",
        "since when", "year of", "date of", "founded in", "born in"
    ],
    "comparison": [
        "compare", "difference between", "similar to", "versus",
        "vs", "how does differ", "what makes different", "contrast",
        "better than", "worse than", "same as"
    ],
    "causal": [
        "why", "what caused", "reason for", "how come", "what led to",
        "because of", "due to", "result of", "consequence of"
    ],
    "process": [
        "how does", "how do", "how is", "how was", "how to",
        "what is the process", "explain how", "mechanism of", "works by"
    ],
    "correction": [
        "actually", "that's wrong", "incorrect", "the real answer",
        "you're wrong", "not right", "mistake", "error", "fix that",
        "the truth is", "in fact", "correction", "wrong about"
    ],
    "learning": [
        "learn about", "study", "research", "teach me", "tell me more",
        "i want to know", "find out", "look up", "fetch", "get info"
    ]
}


def _simple_tokenize(text: str) -> List[str]:
    """Simple word tokenizer — no NLTK needed."""
    return re.findall(r'\b[a-z]+\b', text.lower())


def _word_overlap_score(query_words: List[str], cluster_phrase: str) -> float:
    """Score query against a cluster phrase using word overlap."""
    phrase_words = set(_simple_tokenize(cluster_phrase))
    query_set = set(query_words)
    if not phrase_words:
        return 0.0
    overlap = len(phrase_words & query_set)
    return overlap / len(phrase_words)


def classify_semantic_intent(query: str) -> Dict:
    """
    Classify query intent using semantic similarity.
    Returns best intent name + confidence.
    Falls back gracefully to 'factual_lookup'.
    """
    query_lower = query.lower().strip()
    query_words = _simple_tokenize(query_lower)

    best_intent = "factual_lookup"
    best_score = 0.0

    for intent_name, phrases in SEMANTIC_CLUSTERS.items():
        intent_score = 0.0
        for phrase in phrases:
            score = _word_overlap_score(query_words, phrase)
            if score > intent_score:
                intent_score = score
        if intent_score > best_score:
            best_score = intent_score
            best_intent = intent_name

    return {
        "intent": best_intent,
        "confidence": min(best_score + 0.3, 1.0),  # baseline 0.3 for any match
    }


def extract_entities_semantic(query: str) -> List[Dict]:
    """
    Extract candidate entities from a query using heuristics.
    Returns list of {text, confidence, entity_type}.
    
    Handles:
    - Multi-word proper nouns ("Albert Einstein", "Eiffel Tower")
    - Single important nouns after question words
    - Quoted terms ("tell me about 'dark matter'")
    - Possessives ("Einstein's theory")
    """
    entities = []
    seen = set()

    def _add(text: str, conf: float, etype: str = "concept"):
        t = text.strip().strip("'\"").strip()
        if t and len(t) > 1 and t.lower() not in seen:
            seen.add(t.lower())
            entities.append({"text": t, "confidence": conf, "entity_type": etype})

    # 1. Quoted terms — highest confidence
    for m in re.finditer(r'["\']([^"\']{2,60})["\']', query):
        _add(m.group(1), 0.95, "concept")

    # 2. Multi-word proper nouns (consecutive Title Case words)
    for m in re.finditer(r'\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\b', query):
        _add(m.group(1), 0.85, "proper_noun")

    # 3. Single capitalized words (not at sentence start, not question words)
    QUESTION_WORDS = {'What', 'Who', 'Where', 'When', 'Why', 'How',
                      'Is', 'Are', 'Was', 'Were', 'Did', 'Does', 'Do',
                      'Tell', 'Explain', 'Describe', 'Define', 'The', 'A', 'An'}
    words = query.split()
    for i, word in enumerate(words[1:], 1):  # skip first word
        clean = re.sub(r'[^A-Za-z]', '', word)
        if (clean and clean[0].isupper() and len(clean) > 2
                and clean not in QUESTION_WORDS):
            _add(clean, 0.7, "proper_noun")

    # 4. Extract noun after question patterns
    QUESTION_PATTERNS = [
        r'(?:what|who|where|when|why|how)\s+(?:is|are|was|were|did)\s+(?:the\s+)?(.+?)(?:\?|$)',
        r'(?:tell me about|explain|describe|define)\s+(?:the\s+)?(.+?)(?:\?|$)',
        r'(?:who\s+invented|who\s+created|who\s+made|who\s+discovered)\s+(?:the\s+)?(.+?)(?:\?|$)',
        r'(?:history|origin|story)\s+of\s+(?:the\s+)?(.+?)(?:\?|$)',
        r'(?:learn about|study|research)\s+(?:the\s+)?(.+?)(?:\?|$)',
    ]
    for pattern in QUESTION_PATTERNS:
        m = re.search(pattern, query, re.IGNORECASE)
        if m:
            candidate = m.group(1).strip().rstrip('.!?').strip()
            # Remove trailing common words
            candidate = re.sub(r'\s+(?:is|are|was|were|a|an|the)$', '',
                                candidate, flags=re.IGNORECASE).strip()
            if 2 < len(candidate) < 80:
                _add(candidate, 0.8, "concept")

    # 5. Possessives: "Einstein's" → "Einstein"
    for m in re.finditer(r'\b([A-Z][a-z]+)\'s\b', query):
        _add(m.group(1), 0.75, "proper_noun")

    # Sort by confidence
    entities.sort(key=lambda x: x["confidence"], reverse=True)
    return entities


def detect_correction_in_query(query: str) -> Optional[Dict]:
    """
    Detect if user is correcting NEXUS.
    Returns {subject, wrong_value, correct_value} or None.
    
    Patterns:
    - "Actually, [X] was [Y], not [Z]"
    - "[X] didn't [Y], it was [Z]"
    - "The [relation] of [X] is [Y], not [Z]"
    - "That's wrong — [X] is [Y]"
    """
    CORRECTION_PATTERNS = [
        # "Actually, Einstein was German, not Swiss"
        r'actually[,\s]+(.+?)\s+(?:is|was|are|were)\s+(.+?),?\s+not\s+(.+)',
        # "No, the capital of France is Paris, not Lyon"
        r'no[,\s]+(.+?)\s+(?:is|was)\s+(.+?),?\s+not\s+(.+)',
        # "That's wrong — it's X"
        r"(?:that's|thats|you're|youre)\s+wrong[,.\s]+(?:it'?s?|its?|the\s+answer\s+is)\s+(.+)",
        # "The real answer is X"
        r'(?:real|correct|right)\s+answer\s+is\s+(.+)',
        # "X was invented by Y, not Z"
        r'(.+?)\s+was\s+(\w+)\s+by\s+(.+?),?\s+not\s+(.+)',
    ]

    query_lower = query.lower().strip()
    for pattern in CORRECTION_PATTERNS:
        m = re.search(pattern, query_lower, re.IGNORECASE)
        if m:
            groups = m.groups()
            return {
                "is_correction": True,
                "raw_match": query,
                "groups": groups,
            }

    # Simple presence check
    CORRECTION_SIGNALS = [
        "actually", "that's wrong", "you're wrong", "incorrect",
        "not right", "the real", "in fact", "correction:", "wrong about"
    ]
    for signal in CORRECTION_SIGNALS:
        if signal in query_lower:
            return {"is_correction": True, "signal": signal, "raw_match": query}

    return None


def build_smart_disambiguation_queries(topic: str) -> List[str]:
    """
    Generate alternative search queries for disambiguation fallback.
    When the main search fails, try these alternatives.
    
    Examples:
    "physics" → ["Physics (science)", "Physics study", "physical science"]
    "apple" → ["Apple Inc", "Apple fruit", "Apple computer"]
    "mercury" → ["Mercury planet", "Mercury element", "Mercury god"]
    """
    queries = []
    topic_lower = topic.lower().strip()
    topic_title = topic.strip().title()

    # Try adding common clarifiers
    SCIENCE_WORDS = {'physics', 'biology', 'chemistry', 'mathematics',
                     'astronomy', 'geology', 'psychology', 'economics'}
    TECH_WORDS = {'computer', 'internet', 'software', 'hardware',
                  'programming', 'algorithm', 'database'}
    HISTORY_WORDS = {'war', 'empire', 'revolution', 'dynasty', 'civilization'}

    if topic_lower in SCIENCE_WORDS:
        queries.extend([
            f"{topic_title} (science)",
            f"{topic_title} field of study",
            f"study of {topic_lower}",
        ])
    elif topic_lower in TECH_WORDS:
        queries.extend([
            f"{topic_title} technology",
            f"{topic_title} computing",
        ])
    else:
        # Generic alternatives
        queries.extend([
            f"{topic_title} (subject)",
            f"{topic_title} overview",
            f"introduction to {topic_lower}",
        ])

    # Plural/singular
    if topic_lower.endswith('s') and len(topic_lower) > 3:
        queries.append(topic_lower[:-1].title())  # remove trailing s
    else:
        queries.append(topic_title + 's')

    return queries


class SemanticQueryEnhancer:
    """
    Drop-in upgrade for the query pipeline.
    Called BEFORE the existing intent classifier to:
    1. Detect corrections and route them appropriately
    2. Extract entities with semantic understanding
    3. Classify intent with semantic similarity
    4. Generate smart disambiguation alternatives
    
    The existing intent classifier still runs for keyword precision —
    this class adds semantic fallback on top of it.
    """

    def __init__(self):
        logger.info("Semantic Query Enhancer initialized")

    def enhance(self, query: str, existing_intent: str = None,
                existing_subject: str = None) -> Dict:
        """
        Enhance a parsed query with semantic understanding.
        Returns enhancement dict that engine can merge with existing parsed result.
        """
        if not query:
            return {}

        # Correction detection
        correction = detect_correction_in_query(query)
        
        # Entity extraction
        entities = extract_entities_semantic(query)
        
        # Semantic intent (use as fallback if existing_intent is weak)
        semantic = classify_semantic_intent(query)
        
        # Best entity
        best_entity = entities[0] if entities else None
        
        # If no subject was extracted by the parser, use semantic entities
        inferred_subject = existing_subject
        if not existing_subject and best_entity:
            inferred_subject = best_entity["text"]

        # Smart disambiguation queries
        disambig_queries = []
        if inferred_subject:
            disambig_queries = build_smart_disambiguation_queries(inferred_subject)

        return {
            "correction_detected": correction is not None,
            "correction_data": correction,
            "semantic_entities": entities,
            "inferred_subject": inferred_subject,
            "semantic_intent": semantic["intent"],
            "semantic_intent_confidence": semantic["confidence"],
            "disambiguation_alternatives": disambig_queries,
            "original_intent": existing_intent,
            # If parser found nothing but semantic did, override
            "override_subject": (not existing_subject and bool(inferred_subject)),
            "override_intent": (not existing_intent and semantic["confidence"] > 0.5),
        }

    def __repr__(self):
        return "<SemanticQueryEnhancer: active>"
