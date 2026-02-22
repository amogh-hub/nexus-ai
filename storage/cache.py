"""
NEXUS AI - Intelligent Caching System
=======================================
LRU cache with time-based expiration.
Keeps NEXUS responsive on low-end devices.
"""

import time
import threading
from typing import Any, Optional, Dict
from collections import OrderedDict


class LRUCache:
    """
    Least Recently Used cache with TTL support.
    Thread-safe for concurrent access.
    """

    def __init__(self, max_size: int = 10000, default_ttl: int = 3600):
        self.max_size = max_size
        self.default_ttl = default_ttl  # seconds
        self._cache = OrderedDict()
        self._timestamps = {}
        self._ttls = {}
        self._lock = threading.RLock()
        self._hits = 0
        self._misses = 0

    def get(self, key: str) -> Optional[Any]:
        """Get a value from cache."""
        with self._lock:
            if key in self._cache:
                # Check TTL
                if self._is_expired(key):
                    self._remove(key)
                    self._misses += 1
                    return None

                # Move to end (most recently used)
                self._cache.move_to_end(key)
                self._hits += 1
                return self._cache[key]

            self._misses += 1
            return None

    def set(self, key: str, value: Any, ttl: int = None):
        """Set a value in cache."""
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
            elif len(self._cache) >= self.max_size:
                # Remove oldest
                oldest_key = next(iter(self._cache))
                self._remove(oldest_key)

            self._cache[key] = value
            self._timestamps[key] = time.time()
            self._ttls[key] = ttl or self.default_ttl

    def has(self, key: str) -> bool:
        """Check if key exists and is not expired."""
        with self._lock:
            if key in self._cache:
                if self._is_expired(key):
                    self._remove(key)
                    return False
                return True
            return False

    def delete(self, key: str):
        """Remove a key from cache."""
        with self._lock:
            self._remove(key)

    def clear(self):
        """Clear entire cache."""
        with self._lock:
            self._cache.clear()
            self._timestamps.clear()
            self._ttls.clear()

    def _is_expired(self, key: str) -> bool:
        """Check if a cache entry has expired."""
        if key not in self._timestamps:
            return True
        elapsed = time.time() - self._timestamps[key]
        return elapsed > self._ttls.get(key, self.default_ttl)

    def _remove(self, key: str):
        """Remove a key and its metadata."""
        self._cache.pop(key, None)
        self._timestamps.pop(key, None)
        self._ttls.pop(key, None)

    def cleanup(self):
        """Remove all expired entries."""
        with self._lock:
            expired = [k for k in self._cache if self._is_expired(k)]
            for key in expired:
                self._remove(key)
            return len(expired)

    def get_stats(self) -> Dict:
        """Get cache performance statistics."""
        total = self._hits + self._misses
        hit_rate = (self._hits / total * 100) if total > 0 else 0

        return {
            'size': len(self._cache),
            'max_size': self.max_size,
            'hits': self._hits,
            'misses': self._misses,
            'hit_rate': round(hit_rate, 2),
            'memory_entries': len(self._cache)
        }

    @property
    def size(self) -> int:
        return len(self._cache)

    def __repr__(self):
        stats = self.get_stats()
        return f"<Cache: {stats['size']}/{stats['max_size']} hit_rate={stats['hit_rate']}%>"


class QueryCache(LRUCache):
    """Specialized cache for query results."""

    def __init__(self, max_size: int = 5000):
        super().__init__(max_size=max_size, default_ttl=1800)  # 30 min TTL

    def cache_query(self, query: str, result: Any):
        """Cache a query result. Never cache not_found results since
        they become stale after the user triggers learning."""
        if isinstance(result, dict) and result.get('type') == 'not_found':
            return  # Don't cache — topic may be learned moments later
        key = self._normalize_query(query)
        self.set(key, result)

    def invalidate_topic(self, topic: str):
        """Remove all cached entries that mention a topic (after learning)."""
        if not topic:
            return
        topic_lower = topic.lower()
        with self._lock:
            keys_to_remove = [
                k for k in list(self._cache.keys())
                if topic_lower in k
            ]
            for k in keys_to_remove:
                self._remove(k)

    def get_cached_query(self, query: str) -> Optional[Any]:
        """Get cached query result."""
        key = self._normalize_query(query)
        return self.get(key)

    def _normalize_query(self, query: str) -> str:
        """Normalize query for consistent cache keys."""
        return query.lower().strip()


class KnowledgeCache(LRUCache):
    """Specialized cache for knowledge graph lookups."""

    def __init__(self, max_size: int = 10000):
        super().__init__(max_size=max_size, default_ttl=7200)  # 2 hour TTL

    def cache_node(self, label: str, node_data: Dict):
        """Cache a node lookup."""
        self.set(f"node:{label.lower()}", node_data)

    def get_cached_node(self, label: str) -> Optional[Dict]:
        """Get cached node data."""
        return self.get(f"node:{label.lower()}")

    def cache_relations(self, label: str, relations: list):
        """Cache relations for a concept."""
        self.set(f"rel:{label.lower()}", relations)

    def get_cached_relations(self, label: str) -> Optional[list]:
        """Get cached relations."""
        return self.get(f"rel:{label.lower()}")