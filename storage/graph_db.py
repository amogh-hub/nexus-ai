"""
NEXUS AI - Graph Database
============================
SQLite-backed knowledge graph storage.

Single source of truth for all graph operations.
"""

import os
import json
import sqlite3
import threading
from typing import Dict, List, Optional
from dataclasses import dataclass, field
from datetime import datetime

from utils.logger import get_logger
from utils.config_loader import get_config

logger = get_logger("graph_db")


# ==========================================
# NODE DATACLASS
# ==========================================

@dataclass
class Node:
    id: int = 0
    label: str = ""
    node_type: str = "concept"
    confidence: float = 0.8
    source: str = ""
    properties: Dict = field(default_factory=dict)
    access_count: int = 0
    created_at: str = ""
    updated_at: str = ""

    def to_dict(self) -> Dict:
        return {
            "id": self.id,
            "label": self.label,
            "type": self.node_type,
            "confidence": round(self.confidence, 3),
            "source": self.source,
            "access_count": self.access_count,
            "created_at": self.created_at,
        }

    def __repr__(self):
        return f"<Node:{self.id} '{self.label}' ({self.node_type})>"


# ==========================================
# GRAPH DATABASE
# ==========================================

class GraphDatabase:

    def __init__(self, db_path: str = None):
        self.config = get_config()
        self.db_path = db_path or self.config.get(
            "storage.knowledge_db",
            "data/knowledge_base/nexus_graph.db"
        )

        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)

        self._local = threading.local()
        self._write_lock = threading.RLock()
        self._node_cache: Dict[str, Node] = {}
        self._cache_limit = 5000

        self._init_schema()

        db_size = os.path.getsize(self.db_path) if os.path.exists(self.db_path) else 0
        logger.info(
            f"GraphDatabase initialized: {self.db_path} "
            f"({db_size / 1024 / 1024:.1f} MB)"
        )

    # ==========================================
    # CONNECTION
    # ==========================================

    def _get_connection(self) -> sqlite3.Connection:
        if not hasattr(self._local, "conn") or self._local.conn is None:
            self._local.conn = sqlite3.connect(self.db_path, timeout=30)
            self._local.conn.row_factory = sqlite3.Row
            self._local.conn.execute("PRAGMA journal_mode=WAL")
            self._local.conn.execute("PRAGMA foreign_keys=ON")
        return self._local.conn

    def _init_schema(self):
        conn = self._get_connection()
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS nodes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                label TEXT NOT NULL,
                label_lower TEXT NOT NULL,
                node_type TEXT DEFAULT 'concept',
                confidence REAL DEFAULT 0.8,
                source TEXT DEFAULT '',
                properties TEXT DEFAULT '{}',
                access_count INTEGER DEFAULT 0,
                created_at TEXT DEFAULT '',
                updated_at TEXT DEFAULT ''
            );

            CREATE TABLE IF NOT EXISTS edges (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source_id INTEGER NOT NULL,
                target_id INTEGER NOT NULL,
                relation TEXT NOT NULL,
                confidence REAL DEFAULT 0.8,
                source TEXT DEFAULT '',
                properties TEXT DEFAULT '{}',
                created_at TEXT DEFAULT '',
                FOREIGN KEY (source_id) REFERENCES nodes(id),
                FOREIGN KEY (target_id) REFERENCES nodes(id)
            );

            CREATE UNIQUE INDEX IF NOT EXISTS idx_edges_unique
            ON edges(source_id, target_id, relation);

            CREATE INDEX IF NOT EXISTS idx_nodes_label
            ON nodes(label_lower);
        """)
        conn.commit()

    # ==========================================
    # NODE OPERATIONS
    # ==========================================

    def add_node(self, label: str, node_type="concept",
                 confidence=0.8, source="", properties=None) -> int:

        if not label:
            return -1

        label = label.strip()
        label_lower = label.lower()
        now = datetime.now().isoformat()
        props_json = json.dumps(properties or {})

        with self._write_lock:
            conn = self._get_connection()

            existing = conn.execute(
                "SELECT id FROM nodes WHERE label_lower=?",
                (label_lower,)
            ).fetchone()

            if existing:
                return existing["id"]

            cursor = conn.execute(
                """INSERT INTO nodes
                (label, label_lower, node_type, confidence,
                 source, properties, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (label, label_lower, node_type,
                 confidence, source, props_json, now, now)
            )
            conn.commit()
            return cursor.lastrowid

    def find_node(self, label: str) -> Optional[Node]:
        if not label:
            return None

        label_lower = label.lower()

        if label_lower in self._node_cache:
            return self._node_cache[label_lower]

        conn = self._get_connection()
        row = conn.execute(
            "SELECT * FROM nodes WHERE label_lower=? LIMIT 1",
            (label_lower,)
        ).fetchone()

        if not row:
            return None

        node = Node(
            id=row["id"],
            label=row["label"],
            node_type=row["node_type"],
            confidence=row["confidence"],
            source=row["source"],
            properties=json.loads(row["properties"] or "{}"),
            access_count=row["access_count"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

        if len(self._node_cache) < self._cache_limit:
            self._node_cache[label_lower] = node

        return node

    def get_node_by_id(self, node_id: int) -> Optional[Node]:
        conn = self._get_connection()
        row = conn.execute(
            "SELECT * FROM nodes WHERE id=?",
            (node_id,)
        ).fetchone()

        if not row:
            return None

        return Node(
            id=row["id"],
            label=row["label"],
            node_type=row["node_type"],
            confidence=row["confidence"],
            source=row["source"],
            properties=json.loads(row["properties"] or "{}"),
            access_count=row["access_count"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    # ==========================================
    # EDGE OPERATIONS
    # ==========================================

    def add_edge(self, source_id: int, target_id: int,
                 relation: str, confidence=0.8,
                 source="", properties=None) -> int:

        if not relation:
            return -1

        relation = relation.strip().lower().replace(" ", "_")
        now = datetime.now().isoformat()
        props_json = json.dumps(properties or {})

        with self._write_lock:
            conn = self._get_connection()

            existing = conn.execute(
                """SELECT id FROM edges
                WHERE source_id=? AND target_id=? AND relation=?""",
                (source_id, target_id, relation)
            ).fetchone()

            if existing:
                return existing["id"]

            cursor = conn.execute(
                """INSERT INTO edges
                (source_id, target_id, relation,
                 confidence, source, properties, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (source_id, target_id, relation,
                 confidence, source, props_json, now)
            )
            conn.commit()
            return cursor.lastrowid

    def get_edges_from(self, node_id: int, relation: Optional[str] = None) -> List[Dict]:
        conn = self._get_connection()
        if relation:
            relation = relation.strip().lower().replace(" ", "_")
            rows = conn.execute(
                """SELECT e.*, n.label AS target_label
                   FROM edges e
                   JOIN nodes n ON e.target_id = n.id
                   WHERE e.source_id = ? AND e.relation = ?""",
                (node_id, relation)
            ).fetchall()
        else:
            rows = conn.execute(
                """SELECT e.*, n.label AS target_label
                   FROM edges e
                   JOIN nodes n ON e.target_id = n.id
                   WHERE e.source_id = ?""",
                (node_id,)
            ).fetchall()
        return [dict(r) for r in rows]

    def get_edges_to(self, node_id: int,
                     relation: Optional[str] = None) -> List[Dict]:
        conn = self._get_connection()
        if relation:
            relation = relation.strip().lower().replace(" ", "_")
            rows = conn.execute(
                """SELECT e.*, n.label AS source_label
                   FROM edges e
                   JOIN nodes n ON e.source_id = n.id
                   WHERE e.target_id = ? AND e.relation = ?""",
                (node_id, relation)
            ).fetchall()
        else:
            rows = conn.execute(
                """SELECT e.*, n.label AS source_label
                   FROM edges e
                   JOIN nodes n ON e.source_id = n.id
                   WHERE e.target_id = ?""",
                (node_id,)
            ).fetchall()
        return [dict(r) for r in rows]

    def search_nodes(self, query: str, limit: int = 20) -> List[Node]:
        """Return nodes whose label contains the query string (case-insensitive)."""
        if not query or not query.strip():
            return []
        conn = self._get_connection()
        pattern = f"%{query.strip().lower()}%"
        rows = conn.execute(
            """SELECT * FROM nodes WHERE label_lower LIKE ? ORDER BY label
               LIMIT ?""",
            (pattern, limit)
        ).fetchall()
        return [
            Node(
                id=row["id"],
                label=row["label"],
                node_type=row["node_type"],
                confidence=row["confidence"],
                source=row["source"],
                properties=json.loads(row["properties"] or "{}"),
                access_count=row["access_count"],
                created_at=row["created_at"],
                updated_at=row["updated_at"],
            )
            for row in rows
        ]

    def update_access_count(self, node_id: int) -> None:
        """Increment the access count and updated_at for a node."""
        now = datetime.now().isoformat()
        with self._write_lock:
            conn = self._get_connection()
            conn.execute(
                """UPDATE nodes SET access_count = access_count + 1,
                   updated_at = ? WHERE id = ?""",
                (now, node_id)
            )
            conn.commit()

    # ==========================================
    # GRAPH ALGORITHMS
    # ==========================================

    def find_path(self, label_a: str, label_b: str, max_depth=6):
        from collections import deque

        node_a = self.find_node(label_a)
        node_b = self.find_node(label_b)

        if not node_a or not node_b:
            return None

        if node_a.id == node_b.id:
            return [{"id": node_a.id, "label": node_a.label}]

        queue = deque([[node_a]])
        visited = {node_a.id}

        while queue:
            path = queue.popleft()
            if len(path) > max_depth:
                continue

            current = path[-1]

            for edge in self.get_edges_from(current.id):
                tid = edge["target_id"]

                if tid in visited:
                    continue

                visited.add(tid)
                target = self.get_node_by_id(tid)

                if not target:
                    continue

                new_path = path + [target]

                if target.id == node_b.id:
                    return [{"id": n.id, "label": n.label} for n in new_path]

                queue.append(new_path)

        return None

    def find_common_connections(self, label_a: str, label_b: str):
        node_a = self.find_node(label_a)
        node_b = self.find_node(label_b)

        if not node_a or not node_b:
            return []

        edges_a = {e["target_id"]: e for e in self.get_edges_from(node_a.id)}
        edges_b = {e["target_id"]: e for e in self.get_edges_from(node_b.id)}

        shared = set(edges_a.keys()) & set(edges_b.keys())
        results = []

        for nid in shared:
            n = self.get_node_by_id(nid)
            if n:
                results.append({
                    "label": n.label,
                    "relation_from_a": edges_a[nid]["relation"],
                    "relation_from_b": edges_b[nid]["relation"],
                })

        return results

    def update_node(self, node_id: int, confidence=None, node_type=None):
        now = datetime.now().isoformat()

        with self._write_lock:
            conn = self._get_connection()

            if confidence is not None:
                conn.execute(
                    "UPDATE nodes SET confidence=?, updated_at=? WHERE id=?",
                    (float(confidence), now, node_id)
                )

            if node_type is not None:
                conn.execute(
                    "UPDATE nodes SET node_type=?, updated_at=? WHERE id=?",
                    (node_type, now, node_id)
                )

            conn.execute(
                "UPDATE nodes SET access_count = access_count + 1 WHERE id=?",
                (node_id,)
            )

            conn.commit()

    # ==========================================
    # STATS
    # ==========================================

    def get_stats(self):
        conn = self._get_connection()

        total_nodes = conn.execute(
            "SELECT COUNT(*) FROM nodes"
        ).fetchone()[0]

        total_edges = conn.execute(
            "SELECT COUNT(*) FROM edges"
        ).fetchone()[0]

        return {
            "total_nodes": total_nodes,
            "total_edges": total_edges,
            "db_path": self.db_path
        }

    def close(self) -> None:
        """Close the thread-local connection if open."""
        if hasattr(self._local, "conn") and self._local.conn is not None:
            self._local.conn.close()
            self._local.conn = None

    def __repr__(self):
        stats = self.get_stats()
        return (
            f"<GraphDatabase: {stats['total_nodes']} nodes, "
            f"{stats['total_edges']} edges>"
        )