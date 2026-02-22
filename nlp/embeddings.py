"""
NEXUS AI - Lightweight Word Embeddings
=========================================
Local word embeddings without heavy ML models.

Instead of downloading 500MB+ word2vec/GloVe files,
NEXUS builds embeddings incrementally from the knowledge
it learns. This means embeddings IMPROVE as NEXUS learns.

Uses:
- Character n-gram hashing (like FastText, but simpler)
- Co-occurrence statistics from knowledge graph
- TF-IDF weighting
- Zero external model files needed
"""

import numpy as np
import hashlib
import json
import os
import threading
from typing import List, Dict, Optional, Tuple
from collections import defaultdict

from utils.logger import get_logger
from utils.config_loader import get_config

logger = get_logger("embeddings")


class WordEmbeddings:
    """
    Lightweight word embedding system.

    Generates vector representations for words using:
    1. Character n-gram hashing (works for ANY word, even unseen ones)
    2. Co-occurrence statistics (built from knowledge graph)
    3. Learned adjustments from usage patterns

    This approach means:
    - No pre-trained model files needed
    - Works offline immediately
    - Improves over time
    - Handles any language/vocabulary
    - Tiny memory footprint
    """

    def __init__(self, dimensions: int = 128,
                 data_dir: str = "data/embeddings/"):
        self.dimensions = dimensions
        self.data_dir = data_dir
        self._lock = threading.RLock()

        # Learned embeddings (override hash-based ones)
        self._learned_embeddings: Dict[str, np.ndarray] = {}

        # Co-occurrence matrix (sparse)
        self._cooccurrence: Dict[str, Dict[str, float]] = defaultdict(
            lambda: defaultdict(float)
        )

        # Word frequency for IDF weighting
        self._word_freq: Dict[str, int] = defaultdict(int)
        self._total_docs = 0

        # Ensure directory
        os.makedirs(data_dir, exist_ok=True)

        # Load saved embeddings
        self._load()

        logger.info(
            f"Embeddings initialized: dim={dimensions}, "
            f"learned={len(self._learned_embeddings)}"
        )

    # ==========================================
    # EMBEDDING GENERATION
    # ==========================================

    def get_embedding(self, word: str) -> np.ndarray:
        """
        Get embedding vector for a word.

        Priority:
        1. Learned embedding (if exists)
        2. Hash-based embedding (always works)
        """
        word = word.lower().strip()

        # Check learned embeddings first
        if word in self._learned_embeddings:
            return self._learned_embeddings[word]

        # Generate hash-based embedding
        return self._hash_embedding(word)

    def get_text_embedding(self, text: str) -> np.ndarray:
        """
        Get embedding for a text (sentence/phrase).
        Uses weighted average of word embeddings.
        """
        words = text.lower().split()

        if not words:
            return np.zeros(self.dimensions, dtype=np.float32)

        embeddings = []
        weights = []

        for word in words:
            word = word.strip('.,;:!?()"\'')
            if not word:
                continue

            emb = self.get_embedding(word)
            weight = self._get_word_weight(word)

            embeddings.append(emb)
            weights.append(weight)

        if not embeddings:
            return np.zeros(self.dimensions, dtype=np.float32)

        # Weighted average
        weights = np.array(weights, dtype=np.float32)
        weights = weights / max(weights.sum(), 1e-8)

        result = np.zeros(self.dimensions, dtype=np.float32)
        for emb, w in zip(embeddings, weights):
            result += emb * w

        # Normalize
        norm = np.linalg.norm(result)
        if norm > 0:
            result = result / norm

        return result

    def get_batch_embeddings(self, words: List[str]) -> np.ndarray:
        """Get embeddings for multiple words as a matrix."""
        result = np.zeros(
            (len(words), self.dimensions), dtype=np.float32
        )
        for i, word in enumerate(words):
            result[i] = self.get_embedding(word)
        return result

    # ==========================================
    # HASH-BASED EMBEDDINGS
    # ==========================================

    def _hash_embedding(self, word: str) -> np.ndarray:
        """
        Generate embedding using character n-gram hashing.

        This technique (inspired by FastText):
        - Works for any word, even never-seen-before ones
        - Similar words get similar vectors (cat, cats)
        - No vocabulary limit
        - Deterministic (same word always gives same vector)
        """
        vector = np.zeros(self.dimensions, dtype=np.float32)

        # Character n-grams (size 2, 3, 4)
        padded = f"<{word}>"
        ngrams = []

        for n in range(2, 5):
            for i in range(len(padded) - n + 1):
                ngrams.append(padded[i:i + n])

        # Also include the full word
        ngrams.append(word)

        # Hash each n-gram into the vector
        for ngram in ngrams:
            hash_bytes = hashlib.md5(
                ngram.encode('utf-8')
            ).digest()

            # Use hash to set specific dimensions
            for i in range(0, min(len(hash_bytes), self.dimensions), 2):
                if i + 1 < len(hash_bytes):
                    idx = hash_bytes[i] % self.dimensions
                    val = (hash_bytes[i + 1] - 128) / 128.0
                    vector[idx] += val

        # Normalize
        norm = np.linalg.norm(vector)
        if norm > 0:
            vector = vector / norm

        return vector

    # ==========================================
    # SIMILARITY
    # ==========================================

    def similarity(self, word_a: str, word_b: str) -> float:
        """Compute cosine similarity between two words."""
        emb_a = self.get_embedding(word_a)
        emb_b = self.get_embedding(word_b)
        return float(np.dot(emb_a, emb_b))

    def text_similarity(self, text_a: str, text_b: str) -> float:
        """Compute cosine similarity between two texts."""
        emb_a = self.get_text_embedding(text_a)
        emb_b = self.get_text_embedding(text_b)
        return float(np.dot(emb_a, emb_b))

    def find_similar(self, word: str, top_k: int = 10) -> List[Tuple[str, float]]:
        """Find most similar words from learned vocabulary."""
        target_emb = self.get_embedding(word)
        similarities = []

        for other_word, other_emb in self._learned_embeddings.items():
            if other_word != word.lower():
                sim = float(np.dot(target_emb, other_emb))
                similarities.append((other_word, sim))

        similarities.sort(key=lambda x: x[1], reverse=True)
        return similarities[:top_k]

    # ==========================================
    # LEARNING (Improving embeddings over time)
    # ==========================================

    def learn_from_context(self, words: List[str]):
        """
        Learn word relationships from co-occurring words.
        Called when processing new text/knowledge.
        """
        with self._lock:
            # Update co-occurrence
            for i, word_a in enumerate(words):
                word_a = word_a.lower().strip('.,;:!?()"\'')
                if not word_a:
                    continue

                self._word_freq[word_a] += 1

                # Window of 5 words
                window = words[max(0, i - 5):i + 6]
                for word_b in window:
                    word_b = word_b.lower().strip('.,;:!?()"\'')
                    if word_b and word_b != word_a:
                        self._cooccurrence[word_a][word_b] += 1.0

            self._total_docs += 1

    def learn_relationship(self, word_a: str, word_b: str,
                            similarity_boost: float = 0.1):
        """
        Learn that two words are related.
        Adjusts embeddings to be more similar.
        """
        with self._lock:
            word_a = word_a.lower().strip()
            word_b = word_b.lower().strip()

            emb_a = self.get_embedding(word_a).copy()
            emb_b = self.get_embedding(word_b).copy()

            # Move embeddings closer together
            direction = emb_b - emb_a
            adjustment = direction * similarity_boost

            new_emb_a = emb_a + adjustment
            new_emb_b = emb_b - adjustment

            # Normalize
            norm_a = np.linalg.norm(new_emb_a)
            norm_b = np.linalg.norm(new_emb_b)

            if norm_a > 0:
                self._learned_embeddings[word_a] = (
                    new_emb_a / norm_a
                ).astype(np.float32)

            if norm_b > 0:
                self._learned_embeddings[word_b] = (
                    new_emb_b / norm_b
                ).astype(np.float32)

    def refine_embeddings(self):
        """
        Refine embeddings based on accumulated co-occurrence data.
        Run periodically to improve quality.
        """
        with self._lock:
            if not self._cooccurrence:
                return

            refined = 0
            for word, cooccurrences in self._cooccurrence.items():
                if len(cooccurrences) < 3:
                    continue

                # Get current embedding
                current = self.get_embedding(word).copy()

                # Average nearby word embeddings (weighted by co-occurrence)
                neighbor_sum = np.zeros(self.dimensions, dtype=np.float32)
                total_weight = 0

                top_neighbors = sorted(
                    cooccurrences.items(),
                    key=lambda x: x[1],
                    reverse=True
                )[:20]

                for neighbor, count in top_neighbors:
                    neighbor_emb = self.get_embedding(neighbor)
                    weight = min(count / 10.0, 1.0)
                    neighbor_sum += neighbor_emb * weight
                    total_weight += weight

                if total_weight > 0:
                    neighbor_avg = neighbor_sum / total_weight

                    # Blend: 70% original + 30% context
                    new_emb = current * 0.7 + neighbor_avg * 0.3

                    norm = np.linalg.norm(new_emb)
                    if norm > 0:
                        self._learned_embeddings[word] = (
                            new_emb / norm
                        ).astype(np.float32)
                        refined += 1

            if refined > 0:
                logger.learning(f"Refined {refined} word embeddings")

    def _get_word_weight(self, word: str) -> float:
        """Get importance weight for a word (IDF-like)."""
        freq = self._word_freq.get(word, 0)

        if freq == 0 or self._total_docs == 0:
            return 1.0

        # IDF-like weighting: rare words are more important
        idf = np.log(1 + self._total_docs / (1 + freq))
        return max(0.1, min(idf, 3.0))

    # ==========================================
    # PERSISTENCE
    # ==========================================

    def save(self):
        """Save learned embeddings to disk."""
        with self._lock:
            try:
                # Save learned embeddings
                emb_data = {}
                for word, emb in self._learned_embeddings.items():
                    emb_data[word] = emb.tolist()

                filepath = os.path.join(self.data_dir, 'learned_embeddings.json')
                with open(filepath, 'w') as f:
                    json.dump(emb_data, f)

                # Save word frequencies
                freq_path = os.path.join(self.data_dir, 'word_frequencies.json')
                with open(freq_path, 'w') as f:
                    json.dump({
                        'frequencies': dict(self._word_freq),
                        'total_docs': self._total_docs
                    }, f)

                logger.info(
                    f"Saved {len(emb_data)} embeddings, "
                    f"{len(self._word_freq)} word frequencies"
                )

            except Exception as e:
                logger.error(f"Failed to save embeddings: {e}")

    def _load(self):
        """Load saved embeddings from disk."""
        try:
            # Load learned embeddings
            filepath = os.path.join(self.data_dir, 'learned_embeddings.json')
            if os.path.exists(filepath):
                with open(filepath, 'r') as f:
                    emb_data = json.load(f)

                for word, emb_list in emb_data.items():
                    self._learned_embeddings[word] = np.array(
                        emb_list, dtype=np.float32
                    )

                logger.info(
                    f"Loaded {len(self._learned_embeddings)} embeddings"
                )

            # Load word frequencies
            freq_path = os.path.join(self.data_dir, 'word_frequencies.json')
            if os.path.exists(freq_path):
                with open(freq_path, 'r') as f:
                    data = json.load(f)

                self._word_freq = defaultdict(
                    int, data.get('frequencies', {})
                )
                self._total_docs = data.get('total_docs', 0)

        except Exception as e:
            logger.debug(f"No saved embeddings found: {e}")

    # ==========================================
    # STATS
    # ==========================================

    def get_stats(self) -> Dict:
        """Get embedding statistics."""
        return {
            'dimensions': self.dimensions,
            'learned_words': len(self._learned_embeddings),
            'vocabulary_size': len(self._word_freq),
            'total_documents': self._total_docs,
            'cooccurrence_pairs': sum(
                len(v) for v in self._cooccurrence.values()
            ),
            'memory_mb': round(
                len(self._learned_embeddings) * self.dimensions * 4 / (1024 * 1024),
                2
            )
        }

    @property
    def vocabulary_size(self) -> int:
        return len(self._word_freq)

    def __repr__(self):
        return (
            f"<WordEmbeddings: dim={self.dimensions}, "
            f"learned={len(self._learned_embeddings)}, "
            f"vocab={len(self._word_freq)}>"
        )