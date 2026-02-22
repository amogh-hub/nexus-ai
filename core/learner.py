"""
NEXUS AI - Core Learner
==========================
The high-level learning coordinator that sits between engine.py
and the low-level learning modules (continuous_trainer,
pattern_learner, feedback_loop, scheduler).

Responsibilities:
  - Coordinate all learning subsystems from one place
  - Expose a simple API for engine.py to trigger learning
  - Track what NEXUS has learned, when, and from where
  - Provide learning status and diagnostics
  - Handle graceful start/stop of background learning

This module was originally planned to be merged into engine.py.
It is implemented here as a proper standalone coordinator to keep
concerns separated and to make the learning system independently testable.

Learning modes:
  1. CONTINUOUS — Background 24/7 Wikipedia ingestion
  2. ON_DEMAND — User asks NEXUS to learn a specific topic
  3. FEEDBACK — User corrects NEXUS; system learns from correction
  4. PATTERN — System discovers patterns in accumulated knowledge
"""

import time
import threading
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field
from datetime import datetime

from learning.continuous_trainer import ContinuousTrainer
from learning.pattern_learner import PatternLearner
from learning.feedback_loop import FeedbackLoop
from learning.scheduler import LearningScheduler

from utils.logger import get_logger
from utils.config_loader import get_config

logger = get_logger("learner")


# ==========================================
# DATA STRUCTURES
# ==========================================

@dataclass
class LearningEvent:
    """Records a single learning event."""
    event_type: str         # 'wikipedia', 'feedback', 'pattern', 'on_demand'
    topic: str
    facts_learned: int
    confidence: float
    source: str
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    success: bool = True
    error: str = ""


@dataclass
class LearningStatus:
    """Current state of the learning system."""
    is_running: bool
    continuous_learning_active: bool
    articles_processed: int
    total_facts_learned: int
    patterns_discovered: int
    feedback_events: int
    uptime_seconds: float
    last_learned_topic: str
    learning_rate: float
    memory_usage_mb: float


# ==========================================
# CORE LEARNER
# ==========================================

class Learner:
    """
    High-level learning coordinator for NEXUS AI.

    Coordinates all learning subsystems and exposes a clean API
    for the engine to trigger and monitor learning.

    Used by: core/engine.py
    """

    def __init__(self, knowledge_graph=None, embeddings=None):
        """
        Initialize the Learner.

        Args:
            knowledge_graph: NEXUS KnowledgeGraph instance.
            embeddings:       WordEmbeddings instance.
        """
        self.kg = knowledge_graph
        self.embeddings = embeddings
        self.config = get_config()
        self._initialized = False
        self._lock = threading.RLock()

        # Sub-systems (lazy initialized)
        self._trainer: Optional[ContinuousTrainer] = None
        self._pattern_learner: Optional[PatternLearner] = None
        self._feedback: Optional[FeedbackLoop] = None
        self._scheduler: Optional[LearningScheduler] = None

        # Learning history
        self._events: List[LearningEvent] = []
        self._start_time: Optional[float] = None

        self._stats = {
            'articles_processed': 0,
            'total_facts_learned': 0,
            'patterns_discovered': 0,
            'feedback_events': 0,
            'on_demand_requests': 0,
            'errors': 0,
            'last_topic': '',
            'last_event_time': None,
        }

    def initialize(self, knowledge_graph=None, embeddings=None) -> bool:
        """
        Initialize all learning sub-systems.

        Args:
            knowledge_graph: Override the KG set in __init__.
            embeddings:       Override the embeddings set in __init__.

        Returns:
            True if successful.

        Used by: core/engine.py
        """
        if knowledge_graph:
            self.kg = knowledge_graph
        if embeddings:
            self.embeddings = embeddings

        try:
            logger.info("Initializing Learner sub-systems...")

            # Continuous trainer (Wikipedia 24/7)
            self._trainer = ContinuousTrainer(self.kg, self.embeddings)
            self._trainer.initialize(self.kg, self.embeddings)

            # Pattern learner
            self._pattern_learner = PatternLearner(self.kg)

            # Feedback loop
            self._feedback = FeedbackLoop(self.kg)

            # Scheduler
            self._scheduler = LearningScheduler()

            self._initialized = True
            self._start_time = time.time()

            logger.info("Learner initialized — all sub-systems ready")
            return True

        except Exception as e:
            logger.error(f"Learner initialization failed: {e}")
            return False

    # ==========================================
    # CONTINUOUS LEARNING (24/7 BACKGROUND)
    # ==========================================

    def start_continuous_learning(self) -> bool:
        """
        Start the 24/7 background Wikipedia learning loop.

        Returns:
            True if started successfully.

        Used by: core/engine.py (on startup)
        """
        self._ensure_initialized()
        try:
            self._trainer.start()
            logger.learning("Continuous learning STARTED (24/7 Wikipedia ingestion)")
            return True
        except Exception as e:
            logger.error(f"Failed to start continuous learning: {e}")
            return False

    def stop_continuous_learning(self) -> bool:
        """
        Gracefully stop the background learning loop.

        Used by: core/engine.py (on shutdown)
        """
        if not self._trainer:
            return True
        try:
            self._trainer.stop()
            logger.learning("Continuous learning STOPPED")
            return True
        except Exception as e:
            logger.error(f"Failed to stop continuous learning: {e}")
            return False

    def is_learning(self) -> bool:
        """Return True if continuous learning is currently active."""
        if not self._trainer:
            return False
        return getattr(self._trainer, '_running', False)

    # ==========================================
    # ON-DEMAND LEARNING
    # ==========================================

    def learn_topic(self, topic: str) -> Dict:
        """
        Immediately learn about a specific topic from Wikipedia.

        Args:
            topic: The topic to learn about (e.g., "quantum mechanics").

        Returns:
            Dict with 'success', 'facts_learned', 'topic', 'summary'.

        Used by: core/engine.py (when user says "learn about X")
        """
        self._ensure_initialized()
        self._stats['on_demand_requests'] += 1

        logger.learning(f"On-demand learning: '{topic}'")
        start = time.time()

        result = {
            'success': False,
            'topic': topic,
            'facts_learned': 0,
            'summary': '',
            'elapsed_ms': 0,
        }

        try:
            # Use ContinuousTrainer.learn_topic (the correct method name)
            learn_result = self._trainer.learn_topic(topic)

            status = learn_result.get('status', 'error')
            if status == 'learned':
                facts = learn_result.get('facts_added', 0)
                result['success'] = True
                result['facts_learned'] = facts
                result['summary'] = learn_result.get('topic', topic)
                self._stats['total_facts_learned'] += facts
                self._stats['articles_processed'] += 1
                self._stats['last_topic'] = topic
                self._stats['last_event_time'] = datetime.now().isoformat()

                event = LearningEvent(
                    event_type='on_demand',
                    topic=topic,
                    facts_learned=facts,
                    confidence=0.85,
                    source='wikipedia',
                    success=True,
                )
                with self._lock:
                    self._events.append(event)
                    if len(self._events) > 1000:
                        self._events = self._events[-500:]

                logger.learning(
                    f"Learned '{topic}': {facts} facts in "
                    f"{(time.time()-start)*1000:.0f}ms"
                )
            else:
                result['summary'] = learn_result.get(
                    'message',
                    f"Could not retrieve information about '{topic}'"
                )
                self._stats['errors'] += 1

        except Exception as e:
            logger.error(f"On-demand learning failed for '{topic}': {e}")
            result['summary'] = f"Learning failed: {e}"
            self._stats['errors'] += 1

        result['elapsed_ms'] = (time.time() - start) * 1000
        return result

    def prioritize_topic(self, topic: str):
        """
        Add a topic to the front of the learning queue.

        Used by: core/engine.py
        """
        self._ensure_initialized()
        try:
            self._trainer.prioritize_topic(topic)
            logger.learning(f"Prioritized topic: '{topic}'")
        except Exception as e:
            logger.warning(f"Could not prioritize topic '{topic}': {e}")

    # ==========================================
    # FEEDBACK LEARNING
    # ==========================================

    def record_feedback(self, query: str, response: str,
                         feedback: str, is_positive: bool) -> bool:
        """
        Record user feedback and update the knowledge base accordingly.

        Args:
            query:       The original user query.
            response:    NEXUS's response that was evaluated.
            feedback:    The user's feedback text.
            is_positive: Whether the feedback was positive.

        Returns:
            True if feedback was successfully processed.

        Used by: core/engine.py, ui/app.py
        """
        self._ensure_initialized()
        self._stats['feedback_events'] += 1

        try:
            # FeedbackLoop uses submit_rating for positive/negative feedback
            feedback_result = self._feedback.submit_rating(
                query=query,
                answer=response,
                rating=5 if is_positive else 1,
                comment=feedback,
            )
            success = isinstance(feedback_result, dict)

            event = LearningEvent(
                event_type='feedback',
                topic=query[:100],
                facts_learned=0,
                confidence=0.9 if is_positive else 0.3,
                source='user_feedback',
                success=success,
            )
            with self._lock:
                self._events.append(event)

            logger.learning(
                f"Feedback recorded: {'positive' if is_positive else 'negative'} "
                f"for query='{query[:50]}'"
            )
            return success

        except Exception as e:
            logger.error(f"Feedback recording failed: {e}")
            return False

    def correct_fact(self, subject: str, relation: str,
                      wrong_value: str, correct_value: str) -> bool:
        """
        Correct a specific fact in the knowledge base.

        Used by: core/engine.py, ui/app.py
        """
        self._ensure_initialized()
        try:
            # FeedbackLoop uses submit_correction for fact corrections
            feedback_result = self._feedback.submit_correction(
                query=f"{subject} {relation} {wrong_value}",
                original_answer=wrong_value,
                corrected_answer=correct_value,
                explanation=f"Correcting: {subject} {relation} '{wrong_value}' → '{correct_value}'"
            )
            success = isinstance(feedback_result, dict) and feedback_result.get('status') != 'error'
            if success:
                self._stats['feedback_events'] += 1
                logger.learning(
                    f"Corrected: {subject} {relation} "
                    f"'{wrong_value}' → '{correct_value}'"
                )
            return success
        except Exception as e:
            logger.error(f"Fact correction failed: {e}")
            return False

    # ==========================================
    # PATTERN LEARNING
    # ==========================================

    def discover_patterns(self, domain: Optional[str] = None) -> Dict:
        """
        Run the pattern learner to discover new patterns
        in the accumulated knowledge.

        Args:
            domain: Optional domain to focus on (e.g., "science").

        Returns:
            Dict with 'patterns_found', 'examples'.

        Used by: core/engine.py (scheduled task), learning/scheduler.py
        """
        self._ensure_initialized()

        try:
            # PatternLearner uses analyze() not discover()
            raw_result = self._pattern_learner.analyze()
            n = len(raw_result.get('patterns', raw_result.get('type_patterns', {})))
            result = {
                'patterns_found': n,
                'facts_added': 0,
                'domain': domain,
                'details': raw_result,
            }
            self._stats['patterns_discovered'] += n
            self._stats['total_facts_learned'] += result.get('facts_added', 0)

            logger.learning(
                f"Pattern discovery: {n} patterns found"
                + (f" in '{domain}'" if domain else "")
            )
            return result  # type: ignore

        except Exception as e:
            logger.error(f"Pattern discovery failed: {e}")
            return {'patterns_found': 0, 'error': str(e)}

    # ==========================================
    # STATUS & MONITORING
    # ==========================================

    def get_status(self) -> LearningStatus:
        """
        Get the current learning system status.

        Used by: core/engine.py, ui/app.py (learning dashboard)
        """
        uptime = (time.time() - self._start_time) if self._start_time else 0.0

        # Try to get memory usage
        try:
            import psutil
            import os
            proc = psutil.Process(os.getpid())
            mem_mb = proc.memory_info().rss / 1024 / 1024
        except Exception:
            mem_mb = 0.0

        trainer_stats = {}
        if self._trainer:
            try:
                trainer_stats = self._trainer.get_stats()
            except Exception:
                pass

        articles = (
            trainer_stats.get('articles_processed', 0)
            + self._stats['articles_processed']
        )

        return LearningStatus(
            is_running=self._initialized,
            continuous_learning_active=self.is_learning(),
            articles_processed=articles,
            total_facts_learned=self._stats['total_facts_learned'],
            patterns_discovered=self._stats['patterns_discovered'],
            feedback_events=self._stats['feedback_events'],
            uptime_seconds=uptime,
            last_learned_topic=self._stats.get('last_topic', ''),
            learning_rate=self.config.get('learning.learning_rate', 0.01),
            memory_usage_mb=mem_mb,
        )

    def get_recent_events(self, limit: int = 20) -> List[Dict]:
        """
        Get recent learning events.

        Used by: ui/app.py (learning dashboard)
        """
        with self._lock:
            events = self._events[-limit:]

        return [
            {
                'type': e.event_type,
                'topic': e.topic,
                'facts': e.facts_learned,
                'confidence': e.confidence,
                'source': e.source,
                'timestamp': e.timestamp,
                'success': e.success,
            }
            for e in reversed(events)
        ]

    def get_stats(self) -> Dict:
        """
        Return learning statistics.

        Used by: core/engine.py, ui/app.py
        """
        stats = self._stats.copy()
        if self._trainer:
            try:
                stats['trainer'] = self._trainer.get_stats()
            except Exception:
                pass
        if self._pattern_learner:
            try:
                stats['patterns'] = self._pattern_learner.get_stats()
            except Exception:
                pass
        return stats

    # ==========================================
    # STATE PERSISTENCE
    # ==========================================

    def save_state(self) -> Dict:
        """
        Save learner state for persistence across restarts.

        Used by: storage/persistence.py, core/engine.py
        """
        state = {'stats': self._stats.copy()}
        if self._trainer:
            try:
                state['trainer'] = self._trainer.save_state()
            except Exception:
                pass
        if self._feedback:
            try:
                state['feedback'] = self._feedback.save_state()
            except Exception:
                pass
        return state

    def load_state(self, state: Dict):
        """
        Restore learner state from a previous session.

        Used by: core/engine.py (on startup)
        """
        saved_stats = state.get('stats', {})
        for key, value in saved_stats.items():
            if key in self._stats:
                self._stats[key] = value

        if self._trainer and 'trainer' in state:
            try:
                self._trainer.load_state(state['trainer'])
            except Exception:
                pass
        if self._feedback and 'feedback' in state:
            try:
                self._feedback.load_state(state['feedback'])
            except Exception:
                pass

        logger.info("Learner state restored from disk")

    # ==========================================
    # UTILITY
    # ==========================================

    def _ensure_initialized(self):
        """Lazy-initialize if not already done."""
        if not self._initialized:
            self.initialize(self.kg, self.embeddings)

    def shutdown(self):
        """Graceful shutdown of all learning sub-systems."""
        self.stop_continuous_learning()
        if self._scheduler:
            try:
                self._scheduler.stop()
            except Exception:
                pass
        logger.info("Learner shut down gracefully")

    def __repr__(self):
        status = "running" if self.is_learning() else "idle"
        return (
            f"<Learner: {status}, "
            f"facts={self._stats['total_facts_learned']}, "
            f"articles={self._stats['articles_processed']}>"
        )