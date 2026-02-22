"""
NEXUS AI - Sentence Encoder
===============================
Better semantic understanding using sentence-level embeddings.

Upgrades NEXUS's ability to understand query meaning and
find semantically similar concepts.

Uses lightweight models that run locally:
- all-MiniLM-L6-v2 (~80MB, very fast)
- Falls back to NEXUS's built-in hash embeddings
"""

import os
import numpy as np
from typing import Dict, List, Optional, Tuple

from utils.logger import get_logger
from utils.config_loader import get_config

logger = get_logger("encoder")


class SentenceEncoder:
    """
    Sentence-level semantic encoder.

    Uses sentence-transformers if available,
    falls back to bag-of-words with NEXUS embeddings.
    """

    def __init__(self, model_name: str = None):
        self.config = get_config()
        self._model = None
        self._model_name = ""
        self._backend = 'fallback'
        self._fallback_embeddings = None

        # Try to load sentence-transformers model
        if self._try_load_sentence_transformers(model_name):
            return

        # Fallback to built-in embeddings
        self._backend = 'fallback'
        logger.info(
            "Using built-in embeddings. Install sentence-transformers "
            "for better semantic understanding: "
            "pip install sentence-transformers"
        )

    def _try_load_sentence_transformers(self, model_name: str = None) -> bool:
        """Try to load sentence-transformers model."""
        try:
            from sentence_transformers import SentenceTransformer

            model_name = model_name or self.config.get(
                'models.sentence_encoder',
                'all-MiniLM-L6-v2'
            )

            # Only load if explicitly enabled or model exists locally
            if not self.config.get('models.use_sentence_encoder', False):
                return False

            logger.info(f"Loading sentence encoder: {model_name}")
            self._model = SentenceTransformer(model_name)
            self._model_name = model_name
            self._backend = 'sentence_transformers'
            logger.info(f"Sentence encoder loaded: {model_name}")
            return True

        except ImportError:
            pass
        except Exception as e:
            logger.warning(f"Failed to load sentence encoder: {e}")

        return False

    def set_fallback_embeddings(self, embeddings):
        """Set fallback embeddings (from nlp.embeddings)."""
        self._fallback_embeddings = embeddings

    # ==========================================
    # ENCODING
    # ==========================================

    def encode(self, text: str) -> np.ndarray:
        """Encode a single text into a vector."""
        if self._backend == 'sentence_transformers' and self._model:
            return self._model.encode(text, convert_to_numpy=True)

        # Fallback
        return self._fallback_encode(text)

    def encode_batch(self, texts: List[str]) -> np.ndarray:
        """Encode multiple texts."""
        if self._backend == 'sentence_transformers' and self._model:
            return self._model.encode(texts, convert_to_numpy=True)

        return np.array([self._fallback_encode(t) for t in texts])

    def _fallback_encode(self, text: str) -> np.ndarray:
        """Fallback encoding using built-in embeddings."""
        if self._fallback_embeddings:
            return self._fallback_embeddings.get_text_embedding(text)

        # Last resort: hash-based
        import hashlib
        dimensions = 128
        vector = np.zeros(dimensions, dtype=np.float32)

        words = text.lower().split()
        for word in words:
            hash_bytes = hashlib.md5(word.encode()).digest()
            for i in range(min(len(hash_bytes), dimensions)):
                idx = hash_bytes[i] % dimensions
                vector[idx] += (hash_bytes[i] - 128) / 128.0

        norm = np.linalg.norm(vector)
        if norm > 0:
            vector = vector / norm

        return vector

    # ==========================================
    # SIMILARITY
    # ==========================================

    def similarity(self, text_a: str, text_b: str) -> float:
        """Compute semantic similarity between two texts."""
        emb_a = self.encode(text_a)
        emb_b = self.encode(text_b)
        return float(np.dot(emb_a, emb_b) /
                      (np.linalg.norm(emb_a) * np.linalg.norm(emb_b) + 1e-8))

    def find_most_similar(self, query: str,
                           candidates: List[str],
                           top_k: int = 5) -> List[Tuple[str, float]]:
        """Find most similar texts from candidates."""
        query_emb = self.encode(query)
        candidate_embs = self.encode_batch(candidates)

        # Compute similarities
        similarities = []
        for i, cand_emb in enumerate(candidate_embs):
            sim = float(np.dot(query_emb, cand_emb) /
                        (np.linalg.norm(query_emb) *
                         np.linalg.norm(cand_emb) + 1e-8))
            similarities.append((candidates[i], sim))

        similarities.sort(key=lambda x: x[1], reverse=True)
        return similarities[:top_k]

    # ==========================================
    # STATUS
    # ==========================================

    @property
    def is_loaded(self) -> bool:
        return self._backend == 'sentence_transformers'

    def get_stats(self) -> Dict:
        return {
            'backend': self._backend,
            'model_name': self._model_name,
            'loaded': self._backend == 'sentence_transformers'
        }

    def __repr__(self):
        return f"<SentenceEncoder: {self._backend} ({self._model_name or 'fallback'})>"