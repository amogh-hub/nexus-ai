"""
NEXUS AI - Memory System
============================
Short-term and long-term memory for conversations
and reasoning context.

Short-term: Current conversation context
Long-term: Learned patterns and user preferences

Unlike LLMs with fixed context windows,
NEXUS has structured memory that persists.
"""

import time
from typing import Dict, List, Optional, Any
from datetime import datetime
from collections import deque

from utils.logger import get_logger

logger = get_logger("memory")


class ConversationTurn:
    """A single turn in a conversation."""

    def __init__(self, role: str, content: str,
                 metadata: Dict = None):
        self.role = role
        self.content = content
        self.metadata = metadata or {}
        self.timestamp = datetime.now().isoformat()

    def to_dict(self) -> Dict:
        return {
            'role': self.role,
            'content': self.content,
            'metadata': self.metadata,
            'timestamp': self.timestamp
        }


class Conversation:
    """Represents a complete conversation session."""

    def __init__(self, conversation_id: str = None):
        self.id = conversation_id or f"conv_{int(time.time())}"
        self.turns: List[ConversationTurn] = []
        self.started_at = datetime.now().isoformat()
        self.context: Dict = {}
        self.topics_discussed: List[str] = []

    def add_turn(self, role: str, content: str,
                 metadata: Dict = None):
        """Add a turn to the conversation."""
        turn = ConversationTurn(role, content, metadata)
        self.turns.append(turn)

        if metadata and 'topic' in metadata:
            topic = metadata['topic']
            if topic and topic not in self.topics_discussed:
                self.topics_discussed.append(topic)

    def get_recent_turns(self, limit: int = 10) -> List[Dict]:
        """Get recent conversation turns."""
        return [t.to_dict() for t in self.turns[-limit:]]

    def get_context_summary(self) -> str:
        """Get a summary of conversation context."""
        if not self.turns:
            return "No conversation history."

        topics = ', '.join(self.topics_discussed[-5:]) if self.topics_discussed else 'general'
        return (
            f"Conversation with {len(self.turns)} turns. "
            f"Topics: {topics}."
        )

    @property
    def turn_count(self) -> int:
        return len(self.turns)

    @property
    def last_user_query(self) -> Optional[str]:
        for turn in reversed(self.turns):
            if turn.role == 'user':
                return turn.content
        return None

    def to_dict(self) -> Dict:
        return {
            'id': self.id,
            'started_at': self.started_at,
            'turn_count': len(self.turns),
            'topics': self.topics_discussed,
            'turns': [t.to_dict() for t in self.turns[-50:]],
            'context': self.context
        }


class Memory:
    """
    NEXUS memory system.

    Components:
    1. Working Memory: Current conversation and reasoning context
    2. Conversation History: Past conversations
    3. User Model: Learned user preferences
    4. Reasoning Cache: Recent reasoning chains
    """

    def __init__(self, max_conversations: int = 100,
                 max_turns_per_conversation: int = 200):
        self.max_conversations = max_conversations
        self.max_turns = max_turns_per_conversation

        # Working memory
        self._current_conversation: Optional[Conversation] = None
        self._working_context: Dict = {}
        self._recent_topics: deque = deque(maxlen=50)
        self._recent_entities: deque = deque(maxlen=100)

        # Conversation history
        self._conversations: deque = deque(maxlen=max_conversations)

        # User model
        self._user_preferences: Dict = {
            'preferred_detail_level': 'medium',  # brief, medium, detailed
            'topics_of_interest': [],
            'correction_history': [],
            'interaction_count': 0,
            'favorite_topics': {}
        }

        # Reasoning cache
        self._reasoning_cache: deque = deque(maxlen=50)

        # Stats
        self._stats = {
            'total_conversations': 0,
            'total_turns': 0,
            'unique_topics': 0,
            'entities_seen': 0
        }

        logger.info("Memory system initialized")

    # ==========================================
    # CONVERSATION MANAGEMENT
    # ==========================================

    def start_conversation(self) -> Conversation:
        """Start a new conversation."""
        # Save current conversation if exists
        if self._current_conversation and self._current_conversation.turn_count > 0:
            self._conversations.append(self._current_conversation)

        self._current_conversation = Conversation()
        self._working_context = {}
        self._stats['total_conversations'] += 1

        logger.debug(f"New conversation started: {self._current_conversation.id}")
        return self._current_conversation

    def get_current_conversation(self) -> Conversation:
        """Get current conversation, creating one if needed."""
        if not self._current_conversation:
            self.start_conversation()
        return self._current_conversation

    def add_user_message(self, message: str, metadata: Dict = None):
        """Record a user message."""
        conv = self.get_current_conversation()

        # Build metadata
        meta = metadata or {}

        conv.add_turn('user', message, meta)
        self._stats['total_turns'] += 1
        self._user_preferences['interaction_count'] += 1

        # Track topics
        if meta.get('topic'):
            topic = meta['topic']
            self._recent_topics.append(topic)
            self._stats['unique_topics'] = len(set(self._recent_topics))

            # Update favorite topics
            favorites = self._user_preferences['favorite_topics']
            favorites[topic] = favorites.get(topic, 0) + 1

        # Track entities
        if meta.get('entities'):
            for entity in meta['entities']:
                self._recent_entities.append(entity)
            self._stats['entities_seen'] = len(set(self._recent_entities))

    def add_nexus_response(self, response: str, metadata: Dict = None):
        """Record a NEXUS response."""
        conv = self.get_current_conversation()
        conv.add_turn('nexus', response, metadata or {})
        self._stats['total_turns'] += 1

    # ==========================================
    # CONTEXT MANAGEMENT
    # ==========================================

    def set_context(self, key: str, value: Any):
        """Set a value in working context."""
        self._working_context[key] = value

    def get_context(self, key: str, default: Any = None) -> Any:
        """Get a value from working context."""
        return self._working_context.get(key, default)

    def get_full_context(self) -> Dict:
        """Get the full working context."""
        conv = self.get_current_conversation()
        return {
            'working': self._working_context.copy(),
            'recent_topics': list(self._recent_topics)[-10:],
            'recent_entities': list(self._recent_entities)[-20:],
            'conversation_summary': conv.get_context_summary(),
            'turn_count': conv.turn_count,
            'topics_discussed': conv.topics_discussed[-10:],
            'interaction_count': self._user_preferences['interaction_count']
        }

    def get_relevant_context(self, query: str) -> Dict:
        """
        Get context relevant to the current query.
        Checks if the query relates to recent conversation topics.
        """
        context = {
            'is_followup': False,
            'previous_topic': None,
            'previous_answer': None,
            'related_recent_topics': [],
            'mentioned_entities': []
        }

        conv = self.get_current_conversation()

        # Check if this is a follow-up question
        query_lower = query.lower()
        followup_indicators = [
            'it', 'that', 'this', 'they', 'them', 'those',
            'what about', 'how about', 'and', 'also',
            'more', 'else', 'another', 'again'
        ]

        for indicator in followup_indicators:
            if query_lower.startswith(indicator) or f' {indicator} ' in query_lower:
                context['is_followup'] = True
                break

        # Get previous topic if follow-up
        if context['is_followup'] and conv.topics_discussed:
            context['previous_topic'] = conv.topics_discussed[-1]

            # Get previous answer
            for turn in reversed(conv.turns):
                if turn.role == 'nexus':
                    context['previous_answer'] = turn.content[:200]
                    break

        # Find related recent topics
        query_words = set(query_lower.split())
        for topic in self._recent_topics:
            topic_words = set(topic.lower().split())
            if query_words & topic_words:
                context['related_recent_topics'].append(topic)

        # Check for recently mentioned entities
        for entity in self._recent_entities:
            if entity.lower() in query_lower:
                context['mentioned_entities'].append(entity)

        return context

    # ==========================================
    # REASONING CACHE
    # ==========================================

    def cache_reasoning(self, query: str, result: Dict):
        """Cache a reasoning result for potential reuse."""
        self._reasoning_cache.append({
            'query': query.lower(),
            'result': result,
            'timestamp': datetime.now().isoformat()
        })

    def get_cached_reasoning(self, query: str) -> Optional[Dict]:
        """Check if we have a cached reasoning result."""
        query_lower = query.lower()
        for cached in reversed(self._reasoning_cache):
            if cached['query'] == query_lower:
                return cached['result']
        return None

    # ==========================================
    # USER MODEL
    # ==========================================

    def get_user_preferences(self) -> Dict:
        """Get learned user preferences."""
        return self._user_preferences.copy()

    def update_preference(self, key: str, value: Any):
        """Update a user preference."""
        self._user_preferences[key] = value

    def get_favorite_topics(self, limit: int = 10) -> List[str]:
        """Get user's most frequently discussed topics."""
        favorites = self._user_preferences.get('favorite_topics', {})
        sorted_topics = sorted(
            favorites.items(),
            key=lambda x: x[1],
            reverse=True
        )
        return [topic for topic, count in sorted_topics[:limit]]

    # ==========================================
    # HISTORY
    # ==========================================

    def get_conversation_history(self, limit: int = 10) -> List[Dict]:
        """Get recent conversation summaries."""
        recent = list(self._conversations)[-limit:]
        return [
            {
                'id': c.id,
                'started_at': c.started_at,
                'turns': c.turn_count,
                'topics': c.topics_discussed
            }
            for c in reversed(recent)
        ]

    def search_history(self, query: str) -> List[Dict]:
        """Search conversation history for a topic."""
        results = []
        query_lower = query.lower()

        for conv in self._conversations:
            for turn in conv.turns:
                if query_lower in turn.content.lower():
                    results.append({
                        'conversation_id': conv.id,
                        'role': turn.role,
                        'content': turn.content[:200],
                        'timestamp': turn.timestamp
                    })

        return results[:20]

    # ==========================================
    # STATE PERSISTENCE
    # ==========================================

    def save_state(self) -> Dict:
        """Save memory state."""
        state = {
            'user_preferences': self._user_preferences,
            'recent_topics': list(self._recent_topics),
            'recent_entities': list(self._recent_entities),
            'stats': self._stats.copy(),
            'conversations': []
        }

        # Save recent conversations
        for conv in list(self._conversations)[-20:]:
            state['conversations'].append(conv.to_dict())

        # Save current conversation
        if self._current_conversation:
            state['current_conversation'] = self._current_conversation.to_dict()

        return state

    def load_state(self, state: Dict):
        """Restore memory state."""
        self._user_preferences.update(state.get('user_preferences', {}))

        for topic in state.get('recent_topics', []):
            self._recent_topics.append(topic)

        for entity in state.get('recent_entities', []):
            self._recent_entities.append(entity)

        saved_stats = state.get('stats', {})
        for key, value in saved_stats.items():
            if key in self._stats:
                self._stats[key] = value

        logger.info("Memory state restored")

    def get_stats(self) -> Dict:
        """Get memory statistics."""
        return {
            **self._stats,
            'current_conversation_turns': (
                self._current_conversation.turn_count
                if self._current_conversation else 0
            ),
            'stored_conversations': len(self._conversations),
            'working_context_keys': len(self._working_context),
            'reasoning_cache_size': len(self._reasoning_cache)
        }

    def __repr__(self):
        return (
            f"<Memory: {self._stats['total_turns']} turns, "
            f"{len(self._conversations)} conversations>"
        )