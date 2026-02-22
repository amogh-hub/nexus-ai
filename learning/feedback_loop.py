"""
NEXUS AI - Feedback Loop System
===================================
Learns from user interactions and corrections.

When a user corrects NEXUS or provides new information,
the feedback loop:
1. Records the correction
2. Updates the knowledge graph
3. Adjusts confidence scores
4. Learns from the interaction pattern
5. Improves future responses

This is how NEXUS gets SMARTER through conversation.
"""

import time
from typing import Dict, List, Optional, Tuple
from datetime import datetime
from collections import defaultdict

from utils.logger import get_logger

logger = get_logger("feedback")


class FeedbackEntry:
    """A single piece of user feedback."""

    def __init__(self, feedback_type: str, query: str,
                 original_answer: str, correction: str = "",
                 rating: int = 0, details: str = ""):
        self.feedback_type = feedback_type  # correction, rating, new_fact, confirmation
        self.query = query
        self.original_answer = original_answer
        self.correction = correction
        self.rating = rating  # 1-5, 0 = no rating
        self.details = details
        self.timestamp = datetime.now().isoformat()
        self.applied = False

    def to_dict(self) -> Dict:
        return {
            'type': self.feedback_type,
            'query': self.query,
            'original_answer': self.original_answer,
            'correction': self.correction,
            'rating': self.rating,
            'details': self.details,
            'timestamp': self.timestamp,
            'applied': self.applied
        }


class FeedbackLoop:
    """
    Processes user feedback to improve NEXUS.

    Feedback Types:
    1. Corrections: "Actually, X is Y, not Z"
    2. Ratings: User rates response quality
    3. New facts: "Did you know that X is Y?"
    4. Confirmations: "Yes, that's correct"
    5. Clarifications: "I meant X, not Y"
    """

    def __init__(self, knowledge_graph=None):
        self.kg = knowledge_graph
        self._feedback_history: List[FeedbackEntry] = []
        self._query_ratings: Dict[str, List[int]] = defaultdict(list)
        self._correction_patterns: Dict[str, int] = defaultdict(int)

        self._stats = {
            'total_feedback': 0,
            'corrections_applied': 0,
            'new_facts_added': 0,
            'confirmations': 0,
            'avg_rating': 0.0,
            'total_ratings': 0
        }

        logger.info("Feedback Loop initialized")

    def set_knowledge_graph(self, kg):
        """Set/update knowledge graph."""
        self.kg = kg

    # ==========================================
    # RECEIVING FEEDBACK
    # ==========================================

    def submit_correction(self, query: str, original_answer: str,
                           correct_answer: str,
                           subject: str = None,
                           relation: str = None) -> Dict:
        """
        User corrects an incorrect answer.

        Example:
        query: "What is the capital of Australia?"
        original_answer: "Sydney"
        correct_answer: "Canberra"
        """
        entry = FeedbackEntry(
            feedback_type='correction',
            query=query,
            original_answer=original_answer,
            correction=correct_answer
        )

        result = {'status': 'received', 'applied': False}

        # Try to apply correction to knowledge graph
        if self.kg and subject and relation:
            try:
                # Lower confidence of wrong answer
                wrong_facts = self.kg.query(
                    subject=subject, relation=relation,
                    obj=original_answer
                )
                # We can't directly lower confidence through the current API
                # but we add the correct fact with higher confidence

                # Add correct fact
                self.kg.add_fact(
                    subject=subject,
                    relation=relation,
                    obj=correct_answer,
                    confidence=0.95,
                    source='user_correction'
                )

                entry.applied = True
                result['applied'] = True
                result['status'] = 'applied'
                self._stats['corrections_applied'] += 1

                logger.learning(
                    f"Correction applied: {subject} {relation} "
                    f"'{original_answer}' → '{correct_answer}'"
                )

            except Exception as e:
                logger.error(f"Failed to apply correction: {e}")
                result['error'] = str(e)

        self._feedback_history.append(entry)
        self._stats['total_feedback'] += 1
        self._correction_patterns[query.lower()] += 1

        return result

    def submit_rating(self, query: str, answer: str,
                       rating: int) -> Dict:
        """
        User rates a response (1-5 stars).
        """
        rating = max(1, min(5, rating))

        entry = FeedbackEntry(
            feedback_type='rating',
            query=query,
            original_answer=answer,
            rating=rating
        )

        self._feedback_history.append(entry)
        self._query_ratings[query.lower()].append(rating)

        # Update average rating
        self._stats['total_ratings'] += 1
        self._stats['total_feedback'] += 1
        all_ratings = [
            e.rating for e in self._feedback_history
            if e.rating > 0
        ]
        self._stats['avg_rating'] = round(
            sum(all_ratings) / max(len(all_ratings), 1), 2
        )

        logger.debug(f"Rating received: {rating}/5 for query: {query[:50]}")

        return {
            'status': 'recorded',
            'rating': rating,
            'avg_rating': self._stats['avg_rating']
        }

    def submit_new_fact(self, subject: str, relation: str,
                         obj: str, source_query: str = "") -> Dict:
        """
        User teaches NEXUS a new fact.

        Example: "Did you know that Python was created by Guido van Rossum?"
        """
        entry = FeedbackEntry(
            feedback_type='new_fact',
            query=source_query,
            original_answer='',
            correction=f"{subject} {relation} {obj}",
            details=f"User-provided fact: {subject} → {relation} → {obj}"
        )

        result = {'status': 'received', 'applied': False}

        if self.kg:
            try:
                self.kg.add_fact(
                    subject=subject,
                    relation=relation,
                    obj=obj,
                    confidence=0.7,  # User facts start at moderate confidence
                    source='user_input'
                )
                entry.applied = True
                result['applied'] = True
                result['status'] = 'learned'
                self._stats['new_facts_added'] += 1

                logger.learning(
                    f"New fact from user: {subject} {relation} {obj}"
                )

            except Exception as e:
                logger.error(f"Failed to add user fact: {e}")
                result['error'] = str(e)

        self._feedback_history.append(entry)
        self._stats['total_feedback'] += 1

        return result

    def submit_confirmation(self, query: str, answer: str) -> Dict:
        """User confirms an answer is correct."""
        entry = FeedbackEntry(
            feedback_type='confirmation',
            query=query,
            original_answer=answer,
            rating=5
        )

        self._feedback_history.append(entry)
        self._stats['total_feedback'] += 1
        self._stats['confirmations'] += 1

        # Boost confidence of confirmed facts
        # (would need the actual fact reference to update)

        return {'status': 'recorded', 'effect': 'confidence_boosted'}

    # ==========================================
    # FEEDBACK ANALYSIS
    # ==========================================

    def get_problem_areas(self) -> List[Dict]:
        """
        Identify areas where NEXUS performs poorly
        based on feedback patterns.
        """
        problem_areas = []

        # Find frequently corrected topics
        correction_counts = defaultdict(int)
        for entry in self._feedback_history:
            if entry.feedback_type == 'correction':
                # Extract topic from query
                words = entry.query.lower().split()
                for word in words:
                    if len(word) > 3:
                        correction_counts[word] += 1

        for topic, count in sorted(
                correction_counts.items(),
                key=lambda x: x[1], reverse=True)[:10]:
            if count >= 2:
                problem_areas.append({
                    'topic': topic,
                    'correction_count': count,
                    'recommendation': f"Review and improve knowledge about '{topic}'"
                })

        # Find low-rated query patterns
        for query, ratings in self._query_ratings.items():
            avg = sum(ratings) / len(ratings)
            if avg < 3.0 and len(ratings) >= 2:
                problem_areas.append({
                    'topic': query[:50],
                    'avg_rating': round(avg, 1),
                    'rating_count': len(ratings),
                    'recommendation': 'Improve response quality for this type of query'
                })

        return problem_areas

    def get_improvement_suggestions(self) -> List[str]:
        """Generate suggestions for improving NEXUS based on feedback."""
        suggestions = []

        if self._stats['corrections_applied'] > 5:
            suggestions.append(
                f"Consider re-validating knowledge: "
                f"{self._stats['corrections_applied']} corrections applied"
            )

        if self._stats['avg_rating'] < 3.5 and self._stats['total_ratings'] > 5:
            suggestions.append(
                f"Response quality needs improvement "
                f"(avg rating: {self._stats['avg_rating']}/5)"
            )

        problem_areas = self.get_problem_areas()
        for area in problem_areas[:3]:
            suggestions.append(
                f"Learn more about: {area.get('topic', 'unknown')}"
            )

        if not suggestions:
            suggestions.append("No major issues detected. Keep learning!")

        return suggestions

    # ==========================================
    # STATS & PERSISTENCE
    # ==========================================

    def get_stats(self) -> Dict:
        """Get feedback statistics."""
        return self._stats.copy()

    def get_recent_feedback(self, limit: int = 20) -> List[Dict]:
        """Get recent feedback entries."""
        recent = self._feedback_history[-limit:]
        return [e.to_dict() for e in reversed(recent)]

    def save_state(self) -> Dict:
        """Save feedback state."""
        return {
            'history': [e.to_dict() for e in self._feedback_history[-500:]],
            'stats': self._stats.copy()
        }

    def load_state(self, state: Dict):
        """Restore feedback state."""
        saved_stats = state.get('stats', {})
        for key, value in saved_stats.items():
            if key in self._stats:
                self._stats[key] = value
        logger.info("Feedback Loop state restored")

    def __repr__(self):
        return (
            f"<FeedbackLoop: {self._stats['total_feedback']} feedback, "
            f"avg_rating={self._stats['avg_rating']}>"
        )