"""
NEXUS AI - Lightweight Vector Store
=====================================
Local vector similarity search without heavy ML libraries.
Uses numpy for efficient computation.

This enables NEXUS to find semantically similar concepts
even when exact labels don't match.
"""

import numpy as np
import json
import os
import sqlite3
import threading
from typing import List, Tuple, Optional, Dict


class VectorStore:
    """
    Lightweight local vector store for semantic similarity.
    
    Instead of massive embedding models, we use:
    - TF-IDF based vectors (computed locally)
    - Cosine similarity for matching
    - SQLite for persistence
    - Numpy for fast math
    """

    def __init__(self, dimensions: int = 128,
                 db_path: str = "data/knowledge_base/vectors.db"):
        self.dimensions = dimensions
        self.db_path = db_path
        self._lock = threading.RLock()

        # In-memory index for fast search
        self._vectors = {}       # id -> numpy array
        self._labels = {}        # id -> label string
        self._next_id = 0

        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self._init_db()
        self._load_from_disk()

    def _init_db(self):
        """Initialize SQLite storage for vectors."""
        conn = sqlite3.connect(self.db_path)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS vectors (
                id INTEGER PRIMARY KEY,
                label TEXT NOT NULL,
                vector BLOB NOT NULL,
                metadata TEXT DEFAULT '{}'
            )
        """)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_vector_label ON vectors(label)")
        conn.commit()
        conn.close()

    def _load_from_disk(self):
        """Load all vectors into memory for fast search."""
        conn = sqlite3.connect(self.db_path)
        rows = conn.execute("SELECT id, label, vector FROM vectors").fetchall()
        conn.close()

        for row in rows:
            vid, label, vector_blob = row
            vector = np.frombuffer(vector_blob, dtype=np.float32)
            self._vectors[vid] = vector
            self._labels[vid] = label
            if vid >= self._next_id:
                self._next_id = vid + 1

    def add(self, label: str, vector: np.ndarray,
            metadata: Dict = None) -> int:
        """Add a vector to the store."""
        with self._lock:
            # Normalize vector
            vector = self._normalize(vector.astype(np.float32))

            vec_id = self._next_id
            self._next_id += 1

            # Store in memory
            self._vectors[vec_id] = vector
            self._labels[vec_id] = label

            # Persist to disk
            conn = sqlite3.connect(self.db_path)
            conn.execute(
                "INSERT INTO vectors (id, label, vector, metadata) VALUES (?, ?, ?, ?)",
                (vec_id, label, vector.tobytes(), json.dumps(metadata or {}))
            )
            conn.commit()
            conn.close()

            return vec_id

    def search(self, query_vector: np.ndarray, top_k: int = 10,
               threshold: float = 0.5) -> List[Tuple[int, str, float]]:
        """
        Find most similar vectors.
        Returns list of (id, label, similarity_score).
        """
        if not self._vectors:
            return []

        query_vector = self._normalize(query_vector.astype(np.float32))

        # Compute cosine similarity against all vectors
        scores = []
        for vid, stored_vector in self._vectors.items():
            similarity = float(np.dot(query_vector, stored_vector))
            if similarity >= threshold:
                scores.append((vid, self._labels[vid], similarity))

        # Sort by similarity descending
        scores.sort(key=lambda x: x[2], reverse=True)
        return scores[:top_k]

    def search_batch(self, query_vectors: np.ndarray, top_k: int = 10,
                     threshold: float = 0.5) -> List[List[Tuple]]:
        """Search for multiple query vectors at once."""
        results = []
        for qv in query_vectors:
            results.append(self.search(qv, top_k, threshold))
        return results

    def get_vector(self, vec_id: int) -> Optional[np.ndarray]:
        """Get a vector by ID."""
        return self._vectors.get(vec_id)

    def get_label(self, vec_id: int) -> Optional[str]:
        """Get label by vector ID."""
        return self._labels.get(vec_id)

    def delete(self, vec_id: int):
        """Delete a vector."""
        with self._lock:
            self._vectors.pop(vec_id, None)
            self._labels.pop(vec_id, None)

            conn = sqlite3.connect(self.db_path)
            conn.execute("DELETE FROM vectors WHERE id = ?", (vec_id,))
            conn.commit()
            conn.close()

    def _normalize(self, vector: np.ndarray) -> np.ndarray:
        """Normalize vector to unit length."""
        norm = np.linalg.norm(vector)
        if norm > 0:
            return vector / norm
        return vector

    @property
    def size(self) -> int:
        """Number of stored vectors."""
        return len(self._vectors)

    def get_stats(self) -> Dict:
        """Get store statistics."""
        return {
            'total_vectors': self.size,
            'dimensions': self.dimensions,
            'memory_mb': round(
                (self.size * self.dimensions * 4) / (1024 * 1024), 2
            )
        }

    def __repr__(self):
        return f"<VectorStore: {self.size} vectors, dim={self.dimensions}>"