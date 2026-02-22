"""
NEXUS AI - Learning Scheduler
================================
Schedules and prioritizes learning tasks.

Manages what NEXUS should learn next based on:
- User queries (learn what users ask about)
- Knowledge gaps (fill holes in the graph)
- Pattern suggestions (learn related concepts)
- Exploration (random discovery)
"""

import time
import threading
import heapq
from typing import Dict, List, Optional, Callable
from datetime import datetime
from dataclasses import dataclass, field

from utils.logger import get_logger

logger = get_logger("scheduler")


@dataclass(order=True)
class LearningTask:
    """A scheduled learning task."""
    priority: float
    topic: str = field(compare=False)
    task_type: str = field(compare=False, default="general")
    reason: str = field(compare=False, default="")
    created_at: str = field(compare=False, default="")
    attempts: int = field(compare=False, default=0)
    max_attempts: int = field(compare=False, default=3)

    def __post_init__(self):
        if not self.created_at:
            self.created_at = datetime.now().isoformat()
        # Negate priority so higher priority = lower number = popped first
        self.priority = -self.priority

    def to_dict(self) -> Dict:
        return {
            'topic': self.topic,
            'type': self.task_type,
            'priority': -self.priority,
            'reason': self.reason,
            'attempts': self.attempts,
            'created_at': self.created_at
        }


class LearningScheduler:
    """
    Manages learning task queue with priorities.

    Priority Levels:
    - 100: User explicitly asked to learn
    - 80: User query about unknown topic
    - 60: Knowledge gap detected by patterns
    - 40: Related to frequently accessed concepts
    - 20: Category exploration
    - 10: Random exploration
    """

    PRIORITY_USER_REQUEST = 100
    PRIORITY_USER_QUERY = 80
    PRIORITY_KNOWLEDGE_GAP = 60
    PRIORITY_RELATED = 40
    PRIORITY_CATEGORY = 20
    PRIORITY_RANDOM = 10

    def __init__(self):
        self._task_queue: List[LearningTask] = []
        self._completed: List[LearningTask] = []
        self._failed: List[LearningTask] = []
        self._seen_topics: set = set()
        self._lock = threading.RLock()

        self._stats = {
            'tasks_scheduled': 0,
            'tasks_completed': 0,
            'tasks_failed': 0,
            'total_queue_processed': 0
        }

        logger.info("Learning Scheduler initialized")

    # ==========================================
    # TASK MANAGEMENT
    # ==========================================

    def schedule(self, topic: str, priority: float = 50,
                 task_type: str = "general",
                 reason: str = "") -> bool:
        """
        Schedule a learning task.
        Returns True if scheduled, False if already known/queued.
        """
        with self._lock:
            topic_lower = topic.lower().strip()

            if topic_lower in self._seen_topics:
                return False

            if len(topic_lower) < 2:
                return False

            task = LearningTask(
                priority=priority,
                topic=topic,
                task_type=task_type,
                reason=reason
            )

            heapq.heappush(self._task_queue, task)
            self._seen_topics.add(topic_lower)
            self._stats['tasks_scheduled'] += 1

            logger.debug(
                f"Scheduled: '{topic}' priority={priority} "
                f"type={task_type}"
            )

            return True

    def schedule_from_user_query(self, topic: str):
        """Schedule learning triggered by user query about unknown topic."""
        self.schedule(
            topic=topic,
            priority=self.PRIORITY_USER_QUERY,
            task_type="user_query",
            reason=f"User asked about '{topic}'"
        )

    def schedule_from_user_request(self, topic: str):
        """Schedule learning explicitly requested by user."""
        self.schedule(
            topic=topic,
            priority=self.PRIORITY_USER_REQUEST,
            task_type="user_request",
            reason=f"User requested to learn about '{topic}'"
        )

    def schedule_knowledge_gap(self, topic: str,
                                gap_description: str = ""):
        """Schedule learning to fill a knowledge gap."""
        self.schedule(
            topic=topic,
            priority=self.PRIORITY_KNOWLEDGE_GAP,
            task_type="knowledge_gap",
            reason=gap_description or f"Knowledge gap detected for '{topic}'"
        )

    def schedule_related(self, topic: str,
                          related_to: str = ""):
        """Schedule learning a related topic."""
        self.schedule(
            topic=topic,
            priority=self.PRIORITY_RELATED,
            task_type="related_topic",
            reason=f"Related to '{related_to}'" if related_to else ""
        )

    def schedule_exploration(self, topic: str):
        """Schedule exploratory learning."""
        self.schedule(
            topic=topic,
            priority=self.PRIORITY_RANDOM,
            task_type="exploration",
            reason="Random exploration"
        )

    # ==========================================
    # TASK RETRIEVAL
    # ==========================================

    def get_next_task(self) -> Optional[LearningTask]:
        """Get the highest priority task from the queue."""
        with self._lock:
            while self._task_queue:
                task = heapq.heappop(self._task_queue)

                # Skip if too many attempts
                if task.attempts >= task.max_attempts:
                    self._failed.append(task)
                    self._stats['tasks_failed'] += 1
                    continue

                task.attempts += 1
                self._stats['total_queue_processed'] += 1
                return task

        return None

    def get_next_batch(self, batch_size: int = 5) -> List[LearningTask]:
        """Get a batch of tasks."""
        tasks = []
        for _ in range(batch_size):
            task = self.get_next_task()
            if task:
                tasks.append(task)
            else:
                break
        return tasks

    def complete_task(self, task: LearningTask):
        """Mark a task as completed."""
        with self._lock:
            self._completed.append(task)
            self._stats['tasks_completed'] += 1

    def fail_task(self, task: LearningTask):
        """Mark a task as failed (may retry)."""
        with self._lock:
            if task.attempts < task.max_attempts:
                # Re-queue with lower priority
                task.priority = task.priority + 0.1  # Slightly lower priority
                heapq.heappush(self._task_queue, task)
            else:
                self._failed.append(task)
                self._stats['tasks_failed'] += 1

    # ==========================================
    # QUEUE INSPECTION
    # ==========================================

    def get_queue_status(self) -> Dict:
        """Get current queue status."""
        with self._lock:
            type_counts = {}
            for task in self._task_queue:
                t = task.task_type
                type_counts[t] = type_counts.get(t, 0) + 1

            return {
                'queue_size': len(self._task_queue),
                'completed': len(self._completed),
                'failed': len(self._failed),
                'type_breakdown': type_counts,
                'next_topic': (
                    self._task_queue[0].topic if self._task_queue
                    else None
                ),
                'stats': self._stats.copy()
            }

    def get_pending_tasks(self, limit: int = 20) -> List[Dict]:
        """Get list of pending tasks."""
        with self._lock:
            sorted_tasks = sorted(self._task_queue)
            return [t.to_dict() for t in sorted_tasks[:limit]]

    def get_completed_tasks(self, limit: int = 20) -> List[Dict]:
        """Get recently completed tasks."""
        return [t.to_dict() for t in self._completed[-limit:]]

    @property
    def queue_size(self) -> int:
        return len(self._task_queue)

    @property
    def is_empty(self) -> bool:
        return len(self._task_queue) == 0

    # ==========================================
    # PERSISTENCE
    # ==========================================

    def save_state(self) -> Dict:
        """Save scheduler state."""
        with self._lock:
            return {
                'pending': [t.to_dict() for t in self._task_queue],
                'seen_topics': list(self._seen_topics),
                'stats': self._stats.copy()
            }

    def load_state(self, state: Dict):
        """Restore scheduler state."""
        self._seen_topics = set(state.get('seen_topics', []))
        saved_stats = state.get('stats', {})
        for key, value in saved_stats.items():
            if key in self._stats:
                self._stats[key] = value

        # Re-queue pending tasks
        for task_dict in state.get('pending', []):
            self.schedule(
                topic=task_dict.get('topic', ''),
                priority=task_dict.get('priority', 10),
                task_type=task_dict.get('type', 'restored'),
                reason=task_dict.get('reason', 'Restored from save')
            )

        logger.info(
            f"Scheduler state restored: {len(self._task_queue)} pending"
        )

    def get_stats(self) -> Dict:
        """Get scheduler statistics."""
        return self._stats.copy()

    def __repr__(self):
        return (
            f"<LearningScheduler: {len(self._task_queue)} pending, "
            f"{self._stats['tasks_completed']} completed>"
        )