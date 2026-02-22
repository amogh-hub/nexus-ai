"""
NEXUS AI - Continuous Training System
========================================
The 24/7 learning orchestrator that coordinates all
knowledge acquisition and improvement.

This is what makes NEXUS ALIVE - it never stops growing.

Pipeline:
1. Wikipedia Client fetches articles
2. Extractor pulls structured knowledge
3. Indexer stores in knowledge graph
4. Pattern Learner finds patterns
5. Embeddings get refined
6. Knowledge gets validated
7. REPEAT FOREVER
"""

import time
import threading
from typing import Dict, List, Optional, Callable
from datetime import datetime
from collections import deque

from knowledge.wikipedia_client import WikipediaClient, WikiArticle
from knowledge.indexer import KnowledgeIndexer
from knowledge.validator import KnowledgeValidator
from nlp.embeddings import WordEmbeddings
from utils.logger import get_logger
from utils.config_loader import get_config
from utils.performance import PerformanceMonitor

logger = get_logger("trainer")


class LearningEvent:
    """Records a single learning event."""

    __slots__ = ['event_type', 'source', 'details', 'facts_learned',
                 'entities_learned', 'timestamp', 'duration_ms']

    def __init__(self, event_type: str, source: str = "",
                 details: str = "", facts_learned: int = 0,
                 entities_learned: int = 0, duration_ms: float = 0):
        self.event_type = event_type
        self.source = source
        self.details = details
        self.facts_learned = facts_learned
        self.entities_learned = entities_learned
        self.timestamp = datetime.now().isoformat()
        self.duration_ms = duration_ms

    def to_dict(self) -> Dict:
        return {
            'type': self.event_type,
            'source': self.source,
            'details': self.details,
            'facts_learned': self.facts_learned,
            'entities_learned': self.entities_learned,
            'timestamp': self.timestamp,
            'duration_ms': round(self.duration_ms, 1)
        }


class ContinuousTrainer:
    """
    Orchestrates all continuous learning activities.

    Responsibilities:
    1. Coordinate Wikipedia fetching and indexing
    2. Schedule learning tasks
    3. Monitor learning progress
    4. Adapt learning strategy based on gaps
    5. Manage resource usage
    6. Track learning history
    """

    def __init__(self, knowledge_graph=None, embeddings: WordEmbeddings = None):
        self.config = get_config()
        self.kg = knowledge_graph
        self.embeddings = embeddings

        # Components (initialized when knowledge graph is set)
        self.wiki_client = None
        self.indexer = None
        self.validator = None
        self.perf = PerformanceMonitor(
            max_memory_mb=self.config.get('performance.max_memory_mb', 1024)
        )

        # State
        self._running = False
        self._paused = False
        self._thread = None
        self._lock = threading.RLock()

        # Learning history
        self._events: deque = deque(maxlen=1000)
        self._learning_queue: deque = deque(maxlen=500)

        # Cache: topic (normalized) -> last learn result (instant repeat lookups)
        self._learned_topics_cache: Dict[str, Dict] = {}
        self._cache_max_size = 500

        # Statistics
        self._stats = {
            'total_articles_processed': 0,
            'total_facts_learned': 0,
            'total_entities_learned': 0,
            'total_learning_time_ms': 0,
            'learning_sessions': 0,
            'current_session_start': None,
            'is_running': False,
            'is_paused': False,
            'topics_requested': 0,
            'embedding_refinements': 0
        }

        # Callbacks
        self._on_learn_callbacks: List[Callable] = []

        # Titles currently being processed by learn_topic() — used to prevent
        # the wiki callback from double-indexing the same article.
        self._targeted_in_progress: set = set()

        logger.info("Continuous Trainer initialized")

    def initialize(self, knowledge_graph, embeddings: WordEmbeddings = None):
        """Initialize with knowledge graph reference."""
        self.kg = knowledge_graph
        self.embeddings = embeddings or WordEmbeddings()

        # Create components
        self.wiki_client = WikipediaClient()
        self.indexer = KnowledgeIndexer(self.kg)
        self.validator = KnowledgeValidator(self.kg)

        # Register article callback
        self.wiki_client.on_article_fetched(self._on_article_fetched)

        logger.info("Continuous Trainer components initialized")

    def on_knowledge_learned(self, callback: Callable):
        """Register callback for when new knowledge is learned."""
        self._on_learn_callbacks.append(callback)

    # ==========================================
    # LEARNING CONTROL
    # ==========================================

    def start(self):
        """Start continuous learning."""
        if self._running:
            logger.warning("Trainer already running")
            return

        if not self.kg:
            logger.error("Cannot start: knowledge graph not set")
            return

        if not self.wiki_client:
            self.initialize(self.kg)

        self._running = True
        self._paused = False
        self._stats['is_running'] = True
        self._stats['current_session_start'] = datetime.now().isoformat()
        self._stats['learning_sessions'] += 1

        # Start Wikipedia continuous fetching
        self.wiki_client.start_continuous_learning()

        # Start indexer background processing
        self.indexer.start_background_processing()

        # Start main learning thread
        self._thread = threading.Thread(
            target=self._learning_loop,
            daemon=True,
            name="nexus-trainer"
        )
        self._thread.start()

        logger.info("🧠 Continuous learning STARTED")

    def stop(self):
        """Stop continuous learning."""
        self._running = False
        self._stats['is_running'] = False

        if self.wiki_client:
            self.wiki_client.stop_continuous_learning()

        if self.indexer:
            self.indexer.stop_background_processing()

        if self._thread:
            self._thread.join(timeout=15)

        # Save embeddings
        if self.embeddings:
            self.embeddings.save()

        logger.info("Continuous learning STOPPED")

    def pause(self):
        """Pause learning (can be resumed)."""
        self._paused = True
        self._stats['is_paused'] = True
        logger.info("Learning PAUSED")

    def resume(self):
        """Resume paused learning."""
        self._paused = False
        self._stats['is_paused'] = False
        logger.info("Learning RESUMED")

    # ==========================================
    # TARGETED LEARNING
    # ==========================================

    def learn_topic(self, topic: str) -> Dict:
        """
        Explicitly learn about a specific topic.
        Called when user asks about something unknown.
        Returns learning result. Uses cache for repeat topics (instant).
        """
        start_time = time.time()
        self._stats['topics_requested'] += 1

        cache_key = (topic or '').strip().lower()
        if cache_key and cache_key in self._learned_topics_cache:
            cached = self._learned_topics_cache[cache_key].copy()
            cached['from_cache'] = True
            cached['time_ms'] = round((time.time() - start_time) * 1000, 1)
            return cached

        logger.learning(f"Targeted learning requested: {topic}")

        if not self.wiki_client:
            return {
                'status': 'error',
                'message': 'Learning system not initialized'
            }

        # Fetch from Wikipedia
        article = self.wiki_client.learn_about(topic)

        if not article:
            return {
                'status': 'not_found',
                'topic': topic,
                'message': f"Could not find Wikipedia article for '{topic}'"
            }

        # Mark this title so _on_article_fetched callback skips it —
        # prevents double-indexing when the wiki client fires its callback
        # for the same article we're about to index right here.
        self._targeted_in_progress.add(article.title)

        try:
            # Index the article (with citation for transparent sourcing)
            index_result = self.indexer.index_article(
                title=article.title,
                text=article.full_text,
                summary=article.summary,
                categories=article.categories,
                source="wikipedia_targeted",
                source_title=article.title,
                source_url=getattr(article, 'url', None) or ""
            )

            # Learn word relationships from text
            if self.embeddings and article.full_text:
                words = article.full_text.split()[:500]
                self.embeddings.learn_from_context(words)

            elapsed = (time.time() - start_time) * 1000

            # Record event
            event = LearningEvent(
                event_type='targeted_learning',
                source='wikipedia',
                details=f"Learned about: {article.title}",
                facts_learned=index_result.get('facts_added', 0),
                entities_learned=index_result.get('entities_found', 0),
                duration_ms=elapsed
            )
            self._events.append(event)

            # Notify callbacks
            for callback in self._on_learn_callbacks:
                try:
                    callback(event)
                except Exception as e:
                    logger.error(f"Learn callback error: {e}")

            result = {
                'status': 'learned',
                'topic': article.title,
                'facts_added': index_result.get('facts_added', 0),
                'entities_found': index_result.get('entities_found', 0),
                'definition_added': index_result.get('definition_added', False),
                'time_ms': round(elapsed, 1),
                'article_length': len(article.full_text),
                'from_cache': False
            }

            # Cache for instant repeat lookups
            if cache_key and len(self._learned_topics_cache) < self._cache_max_size:
                self._learned_topics_cache[cache_key] = result.copy()
                for alt in (topic, article.title):
                    ak = (alt or '').strip().lower()
                    if ak and ak != cache_key and ak not in self._learned_topics_cache:
                        self._learned_topics_cache[ak] = result.copy()
                        break

            logger.learning(
                f"Learned about '{article.title}': "
                f"{result['facts_added']} facts in {elapsed:.0f}ms"
            )

            return result

        finally:
            # Always release the in-progress lock so the callback guard is removed
            self._targeted_in_progress.discard(article.title)

    def prioritize_topic(self, topic: str):
        """Add a topic to high-priority learning queue."""
        self._learning_queue.appendleft(topic)
        if self.wiki_client:
            self.wiki_client.prioritize_topic(topic)
        logger.learning(f"Topic prioritized: {topic}")

    # ==========================================
    # MAIN LEARNING LOOP
    # ==========================================

    def _learning_loop(self):
        """Main background learning orchestration loop."""
        cycle_count = 0

        while self._running:
            try:
                if self._paused:
                    time.sleep(5)
                    continue

                # Check resources
                if self.perf.should_throttle():
                    logger.warning("Resources low, throttling learning")
                    time.sleep(30)
                    continue

                cycle_count += 1

                # Process priority learning queue
                if self._learning_queue:
                    topic = self._learning_queue.popleft()
                    self.learn_topic(topic)

                # Periodic tasks based on cycle count
                if cycle_count % 10 == 0:
                    self._refine_embeddings()

                if cycle_count % 50 == 0:
                    self._validate_knowledge_sample()

                if cycle_count % 100 == 0:
                    self._save_progress()

                # Sleep between cycles
                time.sleep(5)

            except Exception as e:
                logger.error(f"Learning loop error: {e}")
                time.sleep(10)

    def _on_article_fetched(self, article: WikiArticle):
        """Callback when Wikipedia client fetches an article.

        FIX: Skip articles that are currently being processed by learn_topic()
        to prevent double-indexing (which caused the duplicate [KNOWLEDGE]
        log lines seen in the server output).
        """
        # Guard: targeted learning already handles indexing for this title
        if article.title in self._targeted_in_progress:
            return

        try:
            start_time = time.time()

            # Index the article
            result = self.indexer.index_article(
                title=article.title,
                text=article.full_text,
                summary=article.summary,
                categories=article.categories,
                source="wikipedia_continuous"
            )

            # Learn word embeddings from context
            if self.embeddings and article.full_text:
                words = article.full_text.split()[:500]
                self.embeddings.learn_from_context(words)

            elapsed = (time.time() - start_time) * 1000

            # Update stats
            facts_added = result.get('facts_added', 0)
            entities = result.get('entities_found', 0)

            self._stats['total_articles_processed'] += 1
            self._stats['total_facts_learned'] += facts_added
            self._stats['total_entities_learned'] += entities
            self._stats['total_learning_time_ms'] += elapsed

            # Record event
            event = LearningEvent(
                event_type='continuous_learning',
                source='wikipedia',
                details=f"Indexed: {article.title}",
                facts_learned=facts_added,
                entities_learned=entities,
                duration_ms=elapsed
            )
            self._events.append(event)

            # Notify callbacks
            for callback in self._on_learn_callbacks:
                try:
                    callback(event)
                except Exception:
                    pass

        except Exception as e:
            logger.error(f"Article processing error: {e}")

    # ==========================================
    # PERIODIC IMPROVEMENT TASKS
    # ==========================================

    def _refine_embeddings(self):
        """Periodically refine word embeddings."""
        if self.embeddings:
            try:
                self.embeddings.refine_embeddings()
                self._stats['embedding_refinements'] += 1
            except Exception as e:
                logger.error(f"Embedding refinement error: {e}")

    def _validate_knowledge_sample(self):
        """Periodically validate a sample of knowledge."""
        if self.validator:
            try:
                report = self.validator.validate_all(limit=20)
                low_quality = report.get('low_quality_count', 0)
                if low_quality > 0:
                    logger.learning(
                        f"Knowledge validation: "
                        f"{low_quality} low-quality concepts found"
                    )
            except Exception as e:
                logger.error(f"Validation error: {e}")

    def _save_progress(self):
        """Periodically save learning progress."""
        if self.embeddings:
            try:
                self.embeddings.save()
            except Exception:
                pass

    # ==========================================
    # STATUS & STATISTICS
    # ==========================================

    def get_stats(self) -> Dict:
        """Get comprehensive learning statistics."""
        stats = self._stats.copy()

        # Add component stats
        if self.wiki_client:
            stats['wikipedia'] = self.wiki_client.get_stats()

        if self.indexer:
            stats['indexer'] = self.indexer.get_stats()

        if self.embeddings:
            stats['embeddings'] = self.embeddings.get_stats()

        # Calculate rates
        if stats.get('current_session_start'):
            start = datetime.fromisoformat(stats['current_session_start'])
            elapsed_hours = max(
                (datetime.now() - start).total_seconds() / 3600, 0.001
            )
            stats['facts_per_hour'] = round(
                stats['total_facts_learned'] / elapsed_hours, 1
            )
            stats['articles_per_hour'] = round(
                stats['total_articles_processed'] / elapsed_hours, 1
            )
        else:
            stats['facts_per_hour'] = 0
            stats['articles_per_hour'] = 0

        return stats

    def get_recent_events(self, limit: int = 50) -> List[Dict]:
        """Get recent learning events."""
        events = list(self._events)[-limit:]
        return [e.to_dict() for e in reversed(events)]

    def get_learning_summary(self) -> Dict:
        """Get a human-readable learning summary."""
        stats = self.get_stats()

        return {
            'status': 'active' if self._running and not self._paused
                      else 'paused' if self._paused else 'stopped',
            'total_facts': stats['total_facts_learned'],
            'total_entities': stats['total_entities_learned'],
            'total_articles': stats['total_articles_processed'],
            'facts_per_hour': stats.get('facts_per_hour', 0),
            'articles_per_hour': stats.get('articles_per_hour', 0),
            'sessions': stats['learning_sessions'],
            'recent_events': self.get_recent_events(10)
        }

    # ==========================================
    # STATE PERSISTENCE
    # ==========================================

    def save_state(self) -> Dict:
        """Save trainer state for persistence."""
        state = {
            'stats': self._stats.copy(),
            'learning_queue': list(self._learning_queue),
            'recent_events': [e.to_dict() for e in list(self._events)[-100:]]
        }

        if self.wiki_client:
            state['wiki_state'] = self.wiki_client.save_state()

        if self.indexer:
            state['indexer_state'] = self.indexer.save_state()

        return state

    def load_state(self, state: Dict):
        """Restore trainer state."""
        saved_stats = state.get('stats', {})
        for key, value in saved_stats.items():
            if key in self._stats:
                self._stats[key] = value

        for topic in state.get('learning_queue', []):
            self._learning_queue.append(topic)

        if self.wiki_client and 'wiki_state' in state:
            self.wiki_client.load_state(state['wiki_state'])

        if self.indexer and 'indexer_state' in state:
            self.indexer.load_state(state['indexer_state'])

        logger.info("Trainer state restored")

    def __repr__(self):
        status = "running" if self._running else "stopped"
        return (
            f"<ContinuousTrainer: {status}, "
            f"{self._stats['total_facts_learned']} facts learned>"
        )