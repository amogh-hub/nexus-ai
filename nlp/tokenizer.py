"""
NEXUS AI - Custom Lightweight Tokenizer
==========================================
Breaks text into meaningful tokens for processing.

Unlike LLM tokenizers (BPE, SentencePiece) that split into
subword pieces for neural networks, NEXUS tokenizer produces
MEANINGFUL units: words, phrases, entities, numbers, dates.

This works OFFLINE with zero external models.
"""

import re
from typing import List, Dict, Tuple, Optional, Set
from collections import defaultdict


class Token:
    """Represents a single token with metadata."""

    __slots__ = ['text', 'token_type', 'position', 'length',
                 'normalized', 'is_stop_word', 'is_entity_candidate']

    def __init__(self, text: str, token_type: str = "word",
                 position: int = 0):
        self.text = text
        self.token_type = token_type
        self.position = position
        self.length = len(text)
        self.normalized = text.lower().strip()
        self.is_stop_word = False
        self.is_entity_candidate = False

    def to_dict(self) -> Dict:
        return {
            'text': self.text,
            'type': self.token_type,
            'position': self.position,
            'normalized': self.normalized,
            'is_stop': self.is_stop_word
        }

    def __repr__(self):
        return f"<Token: '{self.text}' [{self.token_type}] @{self.position}>"

    def __eq__(self, other):
        if isinstance(other, Token):
            return self.normalized == other.normalized
        return False

    def __hash__(self):
        return hash(self.normalized)


class NexusTokenizer:
    """
    Lightweight tokenizer designed for knowledge queries.

    Features:
    - Word tokenization with type detection
    - Stop word filtering
    - Entity candidate detection
    - Number/date recognition
    - Compound phrase detection
    - Query-optimized tokenization
    - Zero external dependencies
    """

    # Stop words that don't carry meaning for queries
    STOP_WORDS = {
        'a', 'an', 'the', 'is', 'are', 'was', 'were', 'be', 'been',
        'being', 'have', 'has', 'had', 'do', 'does', 'did', 'will',
        'would', 'could', 'should', 'may', 'might', 'shall', 'can',
        'of', 'in', 'to', 'for', 'with', 'on', 'at', 'from', 'by',
        'as', 'into', 'through', 'during', 'before', 'after', 'above',
        'below', 'between', 'under', 'over', 'up', 'down', 'out',
        'and', 'but', 'or', 'nor', 'not', 'so', 'yet', 'both',
        'either', 'neither', 'each', 'every', 'all', 'any', 'few',
        'more', 'most', 'other', 'some', 'such', 'no', 'only',
        'own', 'same', 'than', 'too', 'very', 'just', 'also',
        'about', 'there', 'here', 'then', 'now', 'when', 'where',
        'how', 'which', 'who', 'whom', 'this', 'that', 'these',
        'those', 'i', 'me', 'my', 'we', 'our', 'you', 'your',
        'he', 'him', 'his', 'she', 'her', 'it', 'its', 'they',
        'them', 'their', 'what', 'if', 'while', 'because', 'since',
        'although', 'though', 'until', 'unless', 'however',
        'please', 'tell', 'give', 'show', 'let', 'make',
        'much', 'many', 'well', 'really', 'actually', 'basically',
        'like', 'just', 'even', 'still', 'already', 'anyway'
    }

    # Question words that indicate query intent
    QUESTION_WORDS = {
        'what', 'who', 'where', 'when', 'why', 'how',
        'which', 'whose', 'whom', 'explain', 'describe',
        'define', 'compare', 'list', 'name', 'tell'
    }

    # Patterns for special token types
    PATTERNS = {
        'number': re.compile(r'^\d+\.?\d*$'),
        'year': re.compile(r'^(1[0-9]{3}|2[0-9]{3})$'),
        'date': re.compile(
            r'^\d{1,2}[/-]\d{1,2}[/-]\d{2,4}$'
        ),
        'percentage': re.compile(r'^\d+\.?\d*%$'),
        'ordinal': re.compile(r'^\d+(st|nd|rd|th)$', re.IGNORECASE),
        'email': re.compile(r'^[\w.-]+@[\w.-]+\.\w+$'),
        'url': re.compile(r'^https?://\S+$'),
        'abbreviation': re.compile(r'^[A-Z]{2,6}$'),
    }

    # Common compound phrases to keep together
    COMPOUND_PHRASES = {
        'united states', 'united kingdom', 'new york', 'los angeles',
        'san francisco', 'world war', 'solar system', 'black hole',
        'big bang', 'human rights', 'global warming', 'climate change',
        'machine learning', 'artificial intelligence', 'deep learning',
        'natural language', 'computer science', 'real time',
        'prime minister', 'middle ages', 'north america',
        'south america', 'south africa', 'north korea', 'south korea',
        'hong kong', 'saudi arabia', 'new zealand', 'sri lanka',
        'european union', 'how many', 'how much', 'how long',
        'how far', 'how old', 'what is', 'who is', 'where is',
        'when was', 'when did', 'why is', 'why did', 'why does',
        'related to', 'known as', 'such as', 'as well as',
        'in order to', 'due to', 'part of', 'made of',
        'theory of', 'speed of', 'type of', 'kind of'
    }

    def __init__(self):
        # Build compound phrase lookup
        self._compound_lookup = self._build_compound_lookup()

        # Word frequency tracking for importance weighting
        self._word_frequencies = defaultdict(int)
        self._total_words = 0

    def _build_compound_lookup(self) -> Dict[str, List[str]]:
        """Build a lookup table for compound phrase detection."""
        lookup = defaultdict(list)
        for phrase in self.COMPOUND_PHRASES:
            first_word = phrase.split()[0]
            lookup[first_word].append(phrase)
        return dict(lookup)

    # ==========================================
    # MAIN TOKENIZATION
    # ==========================================

    def tokenize(self, text: str, keep_stops: bool = False,
                 detect_entities: bool = True) -> List[Token]:
        """
        Tokenize text into meaningful units.

        Args:
            text: Input text
            keep_stops: Whether to keep stop words
            detect_entities: Whether to detect entity candidates

        Returns:
            List of Token objects
        """
        if not text or not text.strip():
            return []

        # Step 1: Normalize input
        text = self._normalize_input(text)

        # Step 2: Split into raw words
        raw_words = self._split_words(text)

        # Step 3: Detect compound phrases
        merged_words = self._merge_compounds(raw_words)

        # Step 4: Create tokens with type detection
        tokens = []
        position = 0

        for word in merged_words:
            if not word.strip():
                continue

            token = Token(
                text=word,
                token_type=self._detect_type(word),
                position=position
            )

            # Check stop word
            token.is_stop_word = word.lower() in self.STOP_WORDS

            # Check entity candidate
            if detect_entities:
                token.is_entity_candidate = self._is_entity_candidate(
                    word, token.token_type
                )

            # Filter stop words if requested
            if not keep_stops and token.is_stop_word:
                position += 1
                continue

            tokens.append(token)
            position += 1

            # Track frequency
            self._word_frequencies[word.lower()] += 1
            self._total_words += 1

        return tokens

    def tokenize_query(self, query: str) -> Dict:
        """
        Specialized tokenization for user queries.
        Returns structured query information.
        """
        # Full tokenization keeping stops for structure analysis
        all_tokens = self.tokenize(query, keep_stops=True, detect_entities=True)

        # Filtered tokens without stops
        content_tokens = [t for t in all_tokens if not t.is_stop_word]

        # Detect question words
        question_words = [
            t for t in all_tokens
            if t.normalized in self.QUESTION_WORDS
        ]

        # Detect entity candidates
        entities = [
            t for t in all_tokens
            if t.is_entity_candidate
        ]

        # Extract key terms (content words sorted by importance)
        key_terms = self._extract_key_terms(content_tokens)

        return {
            'original': query,
            'all_tokens': all_tokens,
            'content_tokens': content_tokens,
            'question_words': question_words,
            'entity_candidates': entities,
            'key_terms': key_terms,
            'token_count': len(all_tokens),
            'content_count': len(content_tokens),
            'has_question': len(question_words) > 0,
            'is_question': query.strip().endswith('?') or len(question_words) > 0
        }

    # ==========================================
    # WORD SPLITTING & MERGING
    # ==========================================

    def _normalize_input(self, text: str) -> str:
        """Normalize input text."""
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text.strip())
        return text

    def _split_words(self, text: str) -> List[str]:
        """Split text into words, preserving meaningful punctuation."""
        # Split on whitespace and punctuation boundaries
        # But keep contractions, hyphenated words, numbers with decimals
        pattern = r"""
            (?:[A-Z]\.)+                    # Abbreviations (U.S.A.)
            | \w+(?:[-']\w+)*              # Words with hyphens/apostrophes
            | \d+(?:\.\d+)?(?:%)?           # Numbers/percentages
            | [.!?;,:]                       # Punctuation (separate tokens)
        """
        words = re.findall(pattern, text, re.VERBOSE | re.UNICODE)
        return words

    def _merge_compounds(self, words: List[str]) -> List[str]:
        """Merge compound phrases into single tokens."""
        if not words:
            return words

        merged = []
        i = 0

        while i < len(words):
            word_lower = words[i].lower()

            # Check if this word starts any compound phrase
            if word_lower in self._compound_lookup:
                best_match = None
                best_length = 0

                for phrase in self._compound_lookup[word_lower]:
                    phrase_words = phrase.split()
                    phrase_len = len(phrase_words)

                    # Check if the phrase matches
                    if i + phrase_len <= len(words):
                        candidate = ' '.join(
                            w.lower() for w in words[i:i + phrase_len]
                        )
                        if candidate == phrase and phrase_len > best_length:
                            best_match = phrase
                            best_length = phrase_len

                if best_match:
                    # Use original casing from first word
                    merged.append(' '.join(words[i:i + best_length]))
                    i += best_length
                    continue

            merged.append(words[i])
            i += 1

        return merged

    # ==========================================
    # TYPE DETECTION
    # ==========================================

    def _detect_type(self, word: str) -> str:
        """Detect the type of a token."""
        # Check special patterns
        for type_name, pattern in self.PATTERNS.items():
            if pattern.match(word):
                return type_name

        # Punctuation
        if word in '.!?;,:':
            return 'punctuation'

        # Question word
        if word.lower() in self.QUESTION_WORDS:
            return 'question_word'

        # Capitalized (potential proper noun)
        if word[0].isupper() and len(word) > 1 and not word.isupper():
            return 'proper_noun'

        # All caps (acronym)
        if word.isupper() and len(word) >= 2:
            return 'acronym'

        # Contains space (compound phrase)
        if ' ' in word:
            return 'compound'

        return 'word'

    def _is_entity_candidate(self, word: str, token_type: str) -> bool:
        """Determine if a token might be an entity name."""
        if token_type in ('proper_noun', 'acronym', 'compound', 'abbreviation'):
            return True

        if word[0].isupper() and len(word) > 2:
            return True

        # Multi-word tokens are usually entities
        if ' ' in word:
            return True

        return False

    # ==========================================
    # KEY TERM EXTRACTION
    # ==========================================

    def _extract_key_terms(self, tokens: List[Token]) -> List[str]:
        """
        Extract key terms sorted by importance.
        Uses a simple TF-based scoring.
        """
        scored_terms = []

        for token in tokens:
            if token.token_type == 'punctuation':
                continue

            score = 1.0

            # Boost entity candidates
            if token.is_entity_candidate:
                score *= 2.0

            # Boost proper nouns
            if token.token_type == 'proper_noun':
                score *= 1.8

            # Boost compounds
            if token.token_type == 'compound':
                score *= 1.5

            # Boost longer words (usually more specific)
            if len(token.text) > 6:
                score *= 1.3

            # Boost rare words (inverse frequency)
            freq = self._word_frequencies.get(token.normalized, 0)
            if freq > 0 and self._total_words > 0:
                idf = max(0.1, 1.0 - (freq / self._total_words))
                score *= (1 + idf)

            scored_terms.append((token.normalized, score))

        # Sort by score descending
        scored_terms.sort(key=lambda x: x[1], reverse=True)

        # Return unique terms preserving order
        seen = set()
        result = []
        for term, score in scored_terms:
            if term not in seen:
                seen.add(term)
                result.append(term)

        return result

    # ==========================================
    # UTILITY METHODS
    # ==========================================

    def get_words(self, text: str) -> List[str]:
        """Quick method: get just the word strings."""
        tokens = self.tokenize(text, keep_stops=False)
        return [t.text for t in tokens]

    def get_content_words(self, text: str) -> List[str]:
        """Get only content-bearing words (no stop words)."""
        tokens = self.tokenize(text, keep_stops=False)
        return [t.normalized for t in tokens
                if t.token_type not in ('punctuation',)]

    def get_entities(self, text: str) -> List[str]:
        """Quick method: get entity candidates from text."""
        tokens = self.tokenize(text, keep_stops=True, detect_entities=True)
        return [t.text for t in tokens if t.is_entity_candidate]

    def normalize_text(self, text: str) -> str:
        """Normalize text to lowercase content words."""
        words = self.get_content_words(text)
        return ' '.join(words)

    def similarity_tokens(self, text_a: str, text_b: str) -> float:
        """Simple token overlap similarity between two texts."""
        tokens_a = set(self.get_content_words(text_a))
        tokens_b = set(self.get_content_words(text_b))

        if not tokens_a or not tokens_b:
            return 0.0

        intersection = tokens_a & tokens_b
        union = tokens_a | tokens_b

        return len(intersection) / len(union) if union else 0.0

    def get_stats(self) -> Dict:
        """Get tokenizer statistics."""
        return {
            'vocabulary_size': len(self._word_frequencies),
            'total_words_processed': self._total_words,
            'stop_words_count': len(self.STOP_WORDS),
            'compound_phrases_count': len(self.COMPOUND_PHRASES)
        }

    def __repr__(self):
        return (
            f"<NexusTokenizer: vocab={len(self._word_frequencies)}, "
            f"processed={self._total_words}>"
        )