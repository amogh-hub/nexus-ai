"""
NEXUS AI — Persistent Conversation Memory
==========================================
Stores ALL conversations permanently in SQLite.
Survives restarts. Users can search past sessions.

Unlike the in-memory Memory class, this never forgets.
Every question, every answer, every topic — stored forever.
"""

import sqlite3
import json
import time
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional

from utils.logger import get_logger
from utils.config_loader import get_config

logger = get_logger("persistent_memory")


class PersistentMemory:
    """
    Permanent SQLite-backed conversation memory.

    Schema:
      sessions   — one row per chat session
      messages   — every user/assistant message
      topics     — topics discussed (for quick recall)
    """

    def __init__(self, db_path: str = None):
        config = get_config()
        if db_path is None:
            data_dir = Path(config.get("storage.data_directory", "data/"))
            db_path = str(data_dir / "memory.db")

        self._db_path = db_path
        self._conn: Optional[sqlite3.Connection] = None
        self._session_id: Optional[str] = None
        self._initialized = False
        self._init_db()

    def _init_db(self):
        """Create tables if they don't exist."""
        try:
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(
                self._db_path,
                check_same_thread=False,
                timeout=10
            )
            self._conn.row_factory = sqlite3.Row
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")

            self._conn.executescript("""
                CREATE TABLE IF NOT EXISTS sessions (
                    id          TEXT PRIMARY KEY,
                    started_at  TEXT NOT NULL,
                    ended_at    TEXT,
                    turn_count  INTEGER DEFAULT 0,
                    topics      TEXT DEFAULT '[]'
                );

                CREATE TABLE IF NOT EXISTS messages (
                    id          INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id  TEXT NOT NULL,
                    role        TEXT NOT NULL,
                    content     TEXT NOT NULL,
                    type        TEXT,
                    topic       TEXT,
                    confidence  REAL,
                    source      TEXT,
                    timestamp   TEXT NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES sessions(id)
                );

                CREATE TABLE IF NOT EXISTS topics (
                    topic       TEXT NOT NULL,
                    session_id  TEXT NOT NULL,
                    count       INTEGER DEFAULT 1,
                    last_asked  TEXT NOT NULL,
                    PRIMARY KEY (topic, session_id)
                );

                CREATE INDEX IF NOT EXISTS idx_messages_session
                    ON messages(session_id);
                CREATE INDEX IF NOT EXISTS idx_messages_topic
                    ON messages(topic);
                CREATE INDEX IF NOT EXISTS idx_topics_topic
                    ON topics(topic);
            """)
            self._conn.commit()
            self._initialized = True
            logger.info(f"Persistent memory: {self._db_path}")
        except Exception as e:
            logger.error(f"Persistent memory init failed: {e}")
            self._initialized = False

    # ==========================================
    # SESSION MANAGEMENT
    # ==========================================

    def start_session(self) -> str:
        """Start a new conversation session. Returns session ID."""
        if not self._initialized:
            return ""
        self._session_id = f"sess_{int(time.time() * 1000)}"
        now = datetime.now().isoformat()
        try:
            self._conn.execute(
                "INSERT INTO sessions (id, started_at) VALUES (?, ?)",
                (self._session_id, now)
            )
            self._conn.commit()
        except Exception as e:
            logger.error(f"start_session error: {e}")
        return self._session_id

    def end_session(self):
        """Mark current session as ended."""
        if not self._initialized or not self._session_id:
            return
        try:
            self._conn.execute(
                "UPDATE sessions SET ended_at = ? WHERE id = ?",
                (datetime.now().isoformat(), self._session_id)
            )
            self._conn.commit()
        except Exception as e:
            logger.error(f"end_session error: {e}")

    # ==========================================
    # MESSAGE STORAGE
    # ==========================================

    def add_user_message(self, content: str, topic: str = ""):
        """Store a user message."""
        self._add_message("user", content, topic=topic)

    def add_nexus_message(self, content: str, metadata: Dict = None):
        """Store a NEXUS response with metadata."""
        meta = metadata or {}
        self._add_message(
            "nexus",
            content,
            msg_type=meta.get("type", ""),
            topic=meta.get("topic", ""),
            confidence=meta.get("confidence"),
            source=meta.get("source", ""),
        )
        # Track topic
        topic = meta.get("topic", "")
        if topic:
            self._track_topic(topic)

    def _add_message(self, role: str, content: str,
                     msg_type: str = "", topic: str = "",
                     confidence: float = None, source: str = ""):
        if not self._initialized or not self._session_id:
            return
        try:
            now = datetime.now().isoformat()
            self._conn.execute(
                """INSERT INTO messages
                   (session_id, role, content, type, topic, confidence, source, timestamp)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (self._session_id, role, content, msg_type,
                 topic, confidence, source, now)
            )
            self._conn.execute(
                "UPDATE sessions SET turn_count = turn_count + 1 WHERE id = ?",
                (self._session_id,)
            )
            self._conn.commit()
        except Exception as e:
            logger.error(f"add_message error: {e}")

    def _track_topic(self, topic: str):
        if not self._initialized or not self._session_id or not topic:
            return
        now = datetime.now().isoformat()
        try:
            self._conn.execute(
                """INSERT INTO topics (topic, session_id, count, last_asked)
                   VALUES (?, ?, 1, ?)
                   ON CONFLICT(topic, session_id)
                   DO UPDATE SET count = count + 1, last_asked = ?""",
                (topic, self._session_id, now, now)
            )
            self._conn.commit()
        except Exception as e:
            logger.error(f"track_topic error: {e}")

    # ==========================================
    # RECALL / SEARCH
    # ==========================================

    def get_recent_sessions(self, limit: int = 10) -> List[Dict]:
        """Get recent sessions with summaries."""
        if not self._initialized:
            return []
        try:
            rows = self._conn.execute(
                """SELECT id, started_at, ended_at, turn_count, topics
                   FROM sessions
                   ORDER BY started_at DESC
                   LIMIT ?""",
                (limit,)
            ).fetchall()
            result = []
            for r in rows:
                result.append({
                    "id": r["id"],
                    "started_at": r["started_at"],
                    "ended_at": r["ended_at"],
                    "turn_count": r["turn_count"],
                    "topics": json.loads(r["topics"] or "[]"),
                })
            return result
        except Exception as e:
            logger.error(f"get_recent_sessions error: {e}")
            return []

    def get_session_messages(self, session_id: str = None,
                              limit: int = 50) -> List[Dict]:
        """Get messages for a session (defaults to current)."""
        if not self._initialized:
            return []
        sid = session_id or self._session_id
        if not sid:
            return []
        try:
            rows = self._conn.execute(
                """SELECT role, content, type, topic, confidence, source, timestamp
                   FROM messages
                   WHERE session_id = ?
                   ORDER BY id ASC
                   LIMIT ?""",
                (sid, limit)
            ).fetchall()
            return [dict(r) for r in rows]
        except Exception as e:
            logger.error(f"get_session_messages error: {e}")
            return []

    def search_messages(self, query: str, limit: int = 20) -> List[Dict]:
        """Full-text search across all stored messages."""
        if not self._initialized or not query:
            return []
        try:
            rows = self._conn.execute(
                """SELECT m.role, m.content, m.topic, m.timestamp, m.session_id
                   FROM messages m
                   WHERE m.content LIKE ?
                   ORDER BY m.id DESC
                   LIMIT ?""",
                (f"%{query}%", limit)
            ).fetchall()
            return [dict(r) for r in rows]
        except Exception as e:
            logger.error(f"search_messages error: {e}")
            return []

    def get_top_topics(self, limit: int = 20) -> List[Dict]:
        """Get most frequently asked topics across all sessions."""
        if not self._initialized:
            return []
        try:
            rows = self._conn.execute(
                """SELECT topic, SUM(count) as total, MAX(last_asked) as last_asked
                   FROM topics
                   GROUP BY topic
                   ORDER BY total DESC
                   LIMIT ?""",
                (limit,)
            ).fetchall()
            return [dict(r) for r in rows]
        except Exception as e:
            logger.error(f"get_top_topics error: {e}")
            return []

    def get_stats(self) -> Dict:
        """Memory statistics."""
        if not self._initialized:
            return {}
        try:
            total_sessions = self._conn.execute(
                "SELECT COUNT(*) FROM sessions"
            ).fetchone()[0]
            total_messages = self._conn.execute(
                "SELECT COUNT(*) FROM messages"
            ).fetchone()[0]
            total_topics = self._conn.execute(
                "SELECT COUNT(DISTINCT topic) FROM topics"
            ).fetchone()[0]
            return {
                "total_sessions": total_sessions,
                "total_messages": total_messages,
                "unique_topics": total_topics,
                "current_session": self._session_id,
                "db_path": self._db_path,
            }
        except Exception as e:
            logger.error(f"get_stats error: {e}")
            return {}

    @property
    def session_id(self) -> str:
        return self._session_id or ""

    @property
    def is_initialized(self) -> bool:
        return self._initialized
