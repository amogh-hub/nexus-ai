"""
NEXUS AI - Knowledge Indexer
================================
Indexes extracted knowledge into the knowledge graph.

COMPLETE REWRITE — every method referenced by
learning/continuous_trainer.py is implemented here.
"""

import time
import threading
from typing import Dict, List, Optional
from collections import deque

from knowledge.extractor import KnowledgeExtractor
from utils.logger import get_logger
from utils.config_loader import get_config

logger = get_logger("indexer")


class KnowledgeIndexer:
    """
    Indexes extracted knowledge into the knowledge graph.

    All methods referenced by learning/continuous_trainer.py:
    - index_article(title, text, summary, categories, source) ✅
    - start_background_processing() ✅
    - stop_background_processing() ✅
    - get_stats() ✅
    - save_state() / load_state() ✅
    """

    def __init__(self, knowledge_graph=None):
        self.kg = knowledge_graph
        self.extractor = KnowledgeExtractor()

        # Background processing
        self._processing_active = False
        self._processing_thread: Optional[threading.Thread] = None
        self._queue: deque = deque(maxlen=1000)
        self._lock = threading.RLock()

        # Stats
        self._stats = {
            'articles_indexed': 0,
            'total_facts_added': 0,
            'total_entities_found': 0,
            'total_definitions_added': 0,
            'indexing_errors': 0,
            'total_time_ms': 0,
            'queue_size': 0
        }

        logger.info("Knowledge Indexer initialized")

    # ==========================================
    # MAIN INDEXING METHOD
    # ==========================================

    def index_article(self, title: str, text: str,
                       summary: str = "", categories: List[str] = None,
                       source: str = "wikipedia",
                       source_title: Optional[str] = None,
                       source_url: Optional[str] = None) -> Dict:
        """
        Index a complete article into the knowledge graph.

        Steps:
        1. Extract entities and relations from text
        2. Extract definition from summary
        3. Add all facts to knowledge graph (with citation when source_title given)
        4. Add categories
        5. Return indexing results

        When source_title is provided (e.g. from Wikipedia), facts are stored
        with a human-readable source like "Wikipedia: Pakistan" for citations.
        Used by: learning/continuous_trainer.py
        """
        start_time = time.time()
        citation = f"Wikipedia: {source_title}" if source_title else source

        result = {
            'title': title,
            'facts_added': 0,
            'entities_found': 0,
            'definition_added': False,
            'categories_added': 0,
            'status': 'error'
        }

        if not self.kg or not title:
            return result

        try:
            facts_added = 0
            entities_found = 0

            # Step 1: Extract knowledge from text
            if text:
                extracted = self.extractor.extract_from_article(
                    title=title,
                    text=text,
                    categories=categories
                )

                # Add entities
                for entity in extracted.get('entities', []):
                    entity_name = entity.get('name', '')
                    entity_type = entity.get('type', 'concept')
                    if entity_name and len(entity_name) > 1:
                        self.kg.graph.add_node(
                            entity_name, entity_type, 0.7, citation
                        )
                        entities_found += 1

                # Add relations/facts — with conflict detection
                for relation in extracted.get('relations', []):
                    subject = relation.get('subject', '')
                    rel = relation.get('relation', '')
                    obj = relation.get('object', '')
                    conf = relation.get('confidence', 0.7)

                    if subject and rel and obj:
                        # Check for conflicts before adding
                        existing = self.kg.get_fact(subject, rel)
                        if existing and existing.get('object', '').lower() != obj.lower():
                            # Two sources disagree — flag it, keep higher confidence
                            existing_conf = existing.get('confidence', 0.5)
                            if conf > existing_conf:
                                logger.debug(
                                    f"Conflict: '{subject}' {rel} → "
                                    f"'{existing['object']}' (old) vs '{obj}' (new, higher conf). Updating."
                                )
                                self.kg.add_fact(
                                    subject=subject, relation=rel, obj=obj,
                                    confidence=conf, source=citation
                                )
                                facts_added += 1
                            else:
                                logger.debug(
                                    f"Conflict: '{subject}' {rel} → keeping '{existing['object']}' "
                                    f"(conf={existing_conf:.2f}) over '{obj}' (conf={conf:.2f})"
                                )
                        else:
                            success = self.kg.add_fact(
                                subject=subject, relation=rel, obj=obj,
                                confidence=conf, source=citation
                            )
                            if success:
                                facts_added += 1

            # Step 2: Extract and add definition
            if summary:
                definition = self._extract_definition(summary, title)
                if definition:
                    success = self.kg.add_definition(
                        title, definition, 0.9, citation
                    )
                    if success:
                        result['definition_added'] = True
                        facts_added += 1

            # Step 3: Add categories
            if categories:
                for category in categories[:10]:
                    category = category.strip()
                    if category and len(category) > 1:
                        success = self.kg.add_category(
                            title, category, 0.8, citation
                        )
                        if success:
                            result['categories_added'] += 1
                            facts_added += 1

            # Step 4: Add title as entity
            self.kg.graph.add_node(title, 'concept', 0.9, citation)

            # Update stats
            elapsed = (time.time() - start_time) * 1000
            self._stats['articles_indexed'] += 1
            self._stats['total_facts_added'] += facts_added
            self._stats['total_entities_found'] += entities_found
            self._stats['total_time_ms'] += elapsed

            if result['definition_added']:
                self._stats['total_definitions_added'] += 1

            result['facts_added'] = facts_added
            result['entities_found'] = entities_found
            result['status'] = 'indexed'
            result['time_ms'] = round(elapsed, 1)

            logger.debug(
                f"Indexed '{title}': {facts_added} facts, "
                f"{entities_found} entities, {elapsed:.0f}ms"
            )

        except Exception as e:
            logger.error(f"Indexing error for '{title}': {e}")
            self._stats['indexing_errors'] += 1
            result['status'] = 'error'
            result['error'] = str(e)

        return result

    def _extract_definition(self, summary: str,
                             title: str) -> Optional[str]:
        """Extract a clean definition from a summary."""
        if not summary:
            return None

        # Split by period or newline to get first sentence
        import re
        # First try splitting on '. ' (period-space = sentence boundary)
        # but avoid splitting on abbreviations like "U.S." or "Dr."
        first = summary.strip()
        # Take up to the first real sentence ending (not abbreviation)
        match = re.search(r'(?<=[a-z\d])\.\s+[A-Z]', first)
        if match:
            first = first[:match.start() + 1]
        else:
            # Fallback: take up to the first period
            dot_pos = first.find('.')
            if dot_pos > 20:
                first = first[:dot_pos]

        first = first.strip()

        if len(first) > 20 and len(first) < 1200:
            # Remove the subject from the beginning if present
            lower = first.lower()
            title_lower = title.lower()
            if lower.startswith(title_lower):
                # "Einstein was a physicist" → "a physicist"
                rest = first[len(title):].strip()
                # Remove "is", "was", "are"
                for prefix in ['is ', 'was ', 'are ', 'were ',
                               'is a ', 'was a ', 'is an ', 'was an ',
                               'is the ', 'was the ']:
                    if rest.lower().startswith(prefix):
                        rest = rest[len(prefix):]
                        break
                if rest and len(rest) > 5:
                    return rest.strip()
            return first

        return None

    # ==========================================
    # BACKGROUND PROCESSING
    # ==========================================

    def start_background_processing(self):
        """
        Start background thread for queued indexing.

        Used by: learning/continuous_trainer.py
        """
        if self._processing_active:
            return

        self._processing_active = True
        self._processing_thread = threading.Thread(
            target=self._background_loop,
            daemon=True,
            name="nexus-indexer"
        )
        self._processing_thread.start()
        logger.info("Background indexing STARTED")

    def stop_background_processing(self):
        """
        Stop background indexing.

        Used by: learning/continuous_trainer.py
        """
        self._processing_active = False
        if self._processing_thread:
            self._processing_thread.join(timeout=10)
            self._processing_thread = None
        logger.info("Background indexing STOPPED")

    def queue_article(self, title: str, text: str,
                       summary: str = "", categories: List[str] = None,
                       source: str = "wikipedia"):
        """Queue an article for background indexing."""
        with self._lock:
            self._queue.append({
                'title': title,
                'text': text,
                'summary': summary,
                'categories': categories or [],
                'source': source
            })
            self._stats['queue_size'] = len(self._queue)

    def _background_loop(self):
        """Background processing loop."""
        while self._processing_active:
            try:
                if self._queue:
                    with self._lock:
                        if self._queue:
                            item = self._queue.popleft()
                            self._stats['queue_size'] = len(self._queue)
                        else:
                            item = None

                    if item:
                        self.index_article(
                            title=item['title'],
                            text=item['text'],
                            summary=item.get('summary', ''),
                            categories=item.get('categories', []),
                            source=item.get('source', 'wikipedia')
                        )
                else:
                    time.sleep(2)

            except Exception as e:
                logger.error(f"Background indexing error: {e}")
                time.sleep(5)

    # ==========================================
    # STATE & STATS
    # ==========================================

    def get_stats(self) -> Dict:
        """
        Get indexer statistics.

        Used by: learning/continuous_trainer.py
        """
        stats = self._stats.copy()
        stats['queue_size'] = len(self._queue)
        stats['processing_active'] = self._processing_active

        if stats['articles_indexed'] > 0:
            stats['avg_facts_per_article'] = round(
                stats['total_facts_added'] / stats['articles_indexed'], 1
            )
            stats['avg_time_per_article_ms'] = round(
                stats['total_time_ms'] / stats['articles_indexed'], 1
            )
        else:
            stats['avg_facts_per_article'] = 0
            stats['avg_time_per_article_ms'] = 0

        return stats

    def save_state(self) -> Dict:
        """
        Save indexer state.

        Used by: learning/continuous_trainer.py
        """
        return {
            'stats': self._stats.copy(),
            'queue_size': len(self._queue)
        }

    def load_state(self, state: Dict):
        """
        Restore indexer state.

        Used by: learning/continuous_trainer.py
        """
        saved_stats = state.get('stats', {})
        for key, value in saved_stats.items():
            if key in self._stats:
                self._stats[key] = value
        logger.info("Indexer state restored")

    def __repr__(self):
        return (
            f"<KnowledgeIndexer: {self._stats['articles_indexed']} indexed, "
            f"{self._stats['total_facts_added']} facts>"
        )