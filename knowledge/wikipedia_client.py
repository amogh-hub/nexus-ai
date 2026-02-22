"""
NEXUS AI - Wikipedia Client
===============================
Fetches and processes Wikipedia articles for learning.

FIX v1.1:
  - Disambiguation pages are now detected and skipped
  - learn_about() searches for the REAL article, not the disambiguation page
  - Disambiguation detected by categories AND by summary text patterns
  - fetch_random_article() also filters out disambiguation pages
"""

import time
import random
import threading
from typing import Dict, List, Optional, Callable
from dataclasses import dataclass, field

from utils.logger import get_logger
from utils.config_loader import get_config

logger = get_logger("wikipedia")


@dataclass
class WikiArticle:
    """A fetched Wikipedia article."""
    title: str = ""
    summary: str = ""
    full_text: str = ""
    categories: List[str] = field(default_factory=list)
    url: str = ""
    page_id: int = 0


# Category strings that identify disambiguation pages
DISAMBIGUATION_CATEGORY_SIGNALS = {
    'disambiguation pages',
    'disambiguation',
    'all disambiguation pages',
    'all article disambiguation pages',
    'all set index articles',
    'set index articles',
    'short description is different from wikidata',
}

# Summary text patterns that strongly indicate disambiguation
DISAMBIGUATION_TEXT_SIGNALS = [
    'may refer to:',
    'may also refer to:',
    'can refer to:',
    'can also refer to:',
    'refers to multiple',
    'is a disambiguation',
    'other uses, see',
]


def _is_disambiguation(page) -> bool:
    """
    Return True if the Wikipedia page is a disambiguation page.
    Checks both categories and summary text.
    """
    # Check categories
    if hasattr(page, 'categories'):
        for cat_key in page.categories.keys():
            cat_lower = cat_key.lower().replace('category:', '').strip()
            if cat_lower in DISAMBIGUATION_CATEGORY_SIGNALS:
                return True
            if 'disambiguation' in cat_lower:
                return True

    # Check summary text
    summary_lower = (page.summary or '').lower()
    for signal in DISAMBIGUATION_TEXT_SIGNALS:
        if signal in summary_lower:
            return True

    # Check title
    title_lower = (page.title or '').lower()
    if title_lower.endswith('(disambiguation)'):
        return True

    return False


class WikipediaClient:
    """
    Wikipedia API client for knowledge acquisition.

    All methods referenced by learning/continuous_trainer.py:
    - learn_about(topic) ✅
    - fetch_random_article() ✅
    - on_article_fetched(callback) ✅
    - start_continuous_learning() ✅
    - stop_continuous_learning() ✅
    - prioritize_topic(topic) ✅
    - get_fetched_titles() ✅
    - get_stats() ✅
    - save_state() / load_state() ✅
    """

    def __init__(self):
        self.config = get_config()
        self._wiki = None
        self._init_wiki()

        self._fetched_titles: List[str] = []
        self._callbacks: List[Callable] = []
        self._priority_queue: List[str] = []

        self._learning_active = False
        self._learning_thread: Optional[threading.Thread] = None

        self._stats = {
            'articles_fetched': 0,
            'articles_failed': 0,
            'disambiguation_skipped': 0,
            'total_text_length': 0,
            'continuous_running': False
        }

        self._delay = self.config.get('wikipedia.fetch_delay_seconds', 2)
        self._max_retries = self.config.get('wikipedia.max_retries', 3)
        self._categories = self.config.get(
            'wikipedia.categories_to_explore',
            ['Science', 'Technology', 'History']
        )

        logger.info("Wikipedia Client initialized")

    def _init_wiki(self):
        """Initialize Wikipedia API."""
        try:
            import wikipediaapi
            lang = self.config.get('wikipedia.language', 'en')
            self._wiki = wikipediaapi.Wikipedia(
                user_agent='NEXUS-AI/2.0 (local learning engine)',
                language=lang
            )
            logger.info("Wikipedia API connected")
        except ImportError:
            logger.warning(
                "wikipedia-api not installed. "
                "Install: pip install wikipedia-api"
            )
            self._wiki = None
        except Exception as e:
            logger.error(f"Wikipedia init error: {e}")
            self._wiki = None

    # ==========================================
    # ARTICLE FETCHING
    # ==========================================

    def _normalize_topic_for_wikipedia(self, topic: str) -> str:
        """
        Normalize topic for Wikipedia lookup (e.g. 'pakistan' -> 'Pakistan').
        Wikipedia titles are case-sensitive; this improves hit rate.
        """
        if not topic or not topic.strip():
            return topic
        return topic.strip().title()

    def _should_use_search_first(self, topic: str, normalized: str) -> bool:
        """
        Return True for topics that often hit disambiguation pages (e.g. single
        common words like "movies", "apple") so we use search to find a real article.
        """
        word = normalized.strip()
        if not word or ' ' in word:
            return False
        # Known ambiguous single-word topics where Wikipedia has a disambiguation page
        ambiguous_single_words = {
            'movies', 'movie', 'film', 'apple', 'python', 'java', 'eagle',
            'mercury', 'spring', 'china', 'turkey', 'jordan', 'george', 'michael',
        }
        return word.lower() in ambiguous_single_words

    def learn_about(self, topic: str) -> Optional[WikiArticle]:
        """
        Fetch a Wikipedia article about a specific topic.
        Skips disambiguation pages and searches for a real article.
        Returns WikiArticle or None if not found.

        FIX: Disambiguation pages are now detected and skipped.
        FIX: Topic is normalized (title-case) so "pakistan" -> "Pakistan".
        """
        if not self._wiki:
            return self._fallback_fetch(topic)

        normalized = self._normalize_topic_for_wikipedia(topic)
        # Search-first for short/ambiguous terms (e.g. "movies" -> Film) so we
        # land on a real article instead of a disambiguation page.
        use_search_first = self._should_use_search_first(topic, normalized)

        for attempt in range(self._max_retries):
            try:
                if use_search_first:
                    page = self._search_for_real_page(normalized)
                    if not page:
                        page = self._wiki.page(normalized)
                else:
                    page = self._wiki.page(normalized)

                if not page or not page.exists():
                    page = self._search_for_real_page(topic)
                    if not page:
                        return None

                # ── FIX: Skip disambiguation pages ────────────────────────
                if _is_disambiguation(page):
                    logger.info(
                        f"'{page.title}' is a disambiguation page — "
                        f"searching for real article on '{topic}'"
                    )
                    self._stats['disambiguation_skipped'] += 1
                    page = self._search_for_real_page(topic, skip_title=page.title)
                    if not page:
                        # REVOLUTIONARY FIX: Try semantic alternative queries
                        # before giving up — "physics" might find "Physics (science)"
                        page = self._try_semantic_alternatives(topic)
                        if not page:
                            logger.warning(
                                f"Could not find non-disambiguation article for '{topic}'"
                            )
                            return None
                # ──────────────────────────────────────────────────────────

                article = self._page_to_article(page)
                if article:
                    if article.title not in self._fetched_titles:
                        self._fetched_titles.append(article.title)
                    self._stats['articles_fetched'] += 1
                    self._stats['total_text_length'] += len(article.full_text)
                    logger.learning(
                        f"Fetched: '{article.title}' "
                        f"({len(article.full_text)} chars)"
                    )
                    # Fire callbacks
                    for cb in self._callbacks:
                        try:
                            cb(article)
                        except Exception as e:
                            logger.error(f"Article callback error: {e}")
                    return article

            except Exception as e:
                logger.warning(
                    f"Wikipedia fetch attempt {attempt + 1} failed: {e}"
                )
                time.sleep(1)

        self._stats['articles_failed'] += 1
        return None

    def _try_semantic_alternatives(self, topic: str):
        """
        When all disambiguation resolution fails, try semantically
        derived alternative queries. This is the last-resort fallback.
        
        Examples:
          "physics" → tries "Physics (science)", "physical science", etc.
          "apple" → tries "Apple Inc", "Apple (fruit)"
        """
        try:
            from nlp.semantic_intent import build_smart_disambiguation_queries
            alternatives = build_smart_disambiguation_queries(topic)
        except ImportError:
            alternatives = []

        # Also add some generic alternatives
        topic_title = topic.strip().title()
        alternatives.extend([
            f"{topic_title} (subject)",
            f"{topic_title} science",
            f"{topic_title} technology",
            topic_title,
        ])

        for alt in alternatives:
            if alt.lower() == topic.lower():
                continue
            try:
                result = self._search_for_real_page(alt)
                if result:
                    logger.info(
                        f"Semantic fallback: '{topic}' → '{alt}' → '{result.title}'"
                    )
                    return result
            except Exception:
                continue

        return None

    def _page_to_article(self, page) -> Optional['WikiArticle']:
        """Convert a wikipediaapi Page to a WikiArticle."""
        try:
            return WikiArticle(
                title=page.title,
                summary=page.summary[:2000] if page.summary else "",
                full_text=page.text[:50000] if page.text else "",
                categories=[
                    c.replace('Category:', '')
                    for c in list(page.categories.keys())[:20]
                ] if hasattr(page, 'categories') else [],
                url=page.fullurl if hasattr(page, 'fullurl') else "",
                page_id=page.pageid if hasattr(page, 'pageid') else 0
            )
        except Exception as e:
            logger.error(f"Page conversion error: {e}")
            return None

    def _title_similarity_score(self, topic: str, candidate_title: str) -> float:
        """
        Score how closely a candidate Wikipedia title matches the search topic.
        Higher = better match. Used to rank disambiguation results so we pick
        the most relevant article rather than just the first result.

        Strategy:
          1. Exact match (case-insensitive)          → 1.0
          2. Topic is a prefix of title              → 0.8
          3. Title is exactly topic with parentheses → 0.7  (e.g. "Physics (journal)")
          4. All words of topic appear in title      → 0.5
          5. Partial word overlap                    → 0.0–0.4
        """
        t = topic.strip().lower()
        c = candidate_title.strip().lower()

        if t == c:
            return 1.0

        # Strip parenthetical qualifier from candidate: "Physics (journal)" → "physics"
        import re
        c_base = re.sub(r'\s*\([^)]*\)\s*$', '', c).strip()
        if t == c_base:
            return 0.9

        if c.startswith(t + ' ') or c_base == t:
            return 0.8

        # All topic words appear in candidate
        t_words = set(t.split())
        c_words = set(c.split())
        if t_words and t_words.issubset(c_words):
            return 0.5

        # Partial overlap
        overlap = len(t_words & c_words)
        if t_words:
            return 0.3 * overlap / len(t_words)

        return 0.0

    def _search_for_real_page(self, topic: str,
                               skip_title: str = None,
                               limit: int = 10):
        """
        Search Wikipedia for a real (non-disambiguation) article.

        FIX: Fetches multiple search results, scores them by title similarity
        to the original topic, and picks the best-matching non-disambiguation
        article. This prevents "physics" → "Cartoon physics" style mismatches.

        FIX #5: If nothing is found at all, tries alternative search strategies
        (title-cased, quoted exact phrase) before giving up.
        """
        import requests

        def _candidates_from_search(query: str, n: int = limit):
            """Run one Wikipedia API search and return (title, score) pairs."""
            try:
                resp = requests.get(
                    'https://en.wikipedia.org/w/api.php',
                    params={
                        'action': 'query',
                        'list': 'search',
                        'srsearch': query,
                        'format': 'json',
                        'srlimit': n,
                        'srnamespace': 0,
                    },
                    timeout=10,
                    headers={'User-Agent': 'NEXUS-AI/2.0'}
                )
                if resp.status_code == 200:
                    return resp.json().get('query', {}).get('search', [])
            except Exception as e:
                logger.debug(f"Search failed for '{query}': {e}")
            return []

        def _score_and_filter(results):
            """Score results, filter disambiguation, sort best-first."""
            scored = []
            for r in results:
                title = r.get('title', '')
                if not title:
                    continue
                if skip_title and title == skip_title:
                    continue
                if title.lower().endswith('(disambiguation)'):
                    continue
                score = self._title_similarity_score(topic, title)
                scored.append((score, title))
            # Sort best score first
            scored.sort(key=lambda x: x[0], reverse=True)
            return scored

        # --- Pass 1: plain search ---
        raw = _candidates_from_search(topic)
        candidates = _score_and_filter(raw)

        # --- Pass 2: if no strong match, also try title-cased query ---
        best_score = candidates[0][0] if candidates else 0
        if best_score < 0.8:
            raw2 = _candidates_from_search(topic.title())
            candidates2 = _score_and_filter(raw2)
            # Merge, dedup by title
            seen = {t for _, t in candidates}
            for sc, ti in candidates2:
                if ti not in seen:
                    candidates.append((sc, ti))
                    seen.add(ti)
            candidates.sort(key=lambda x: x[0], reverse=True)

        # --- Fetch best candidates — REQUIRE meaningful title match ---
        # A score below 0.4 means the article title barely relates to what
        # the user asked for (e.g. "Cartoon physics" for "physics" → ~0.3).
        # We reject these rather than silently returning a wrong article.
        MIN_ACCEPT_SCORE = 0.4

        for score, title in candidates:
            if score < MIN_ACCEPT_SCORE:
                logger.warning(
                    f"Disambiguation resolver: best match for '{topic}' "
                    f"is '{title}' (score={score:.2f}) — too low, skipping"
                )
                break  # Candidates are sorted best-first; no point continuing
            try:
                if self._wiki:
                    page = self._wiki.page(title)
                    if page.exists() and not _is_disambiguation(page):
                        logger.info(
                            f"Disambiguation resolver: '{topic}' → '{title}' "
                            f"(score={score:.2f})"
                        )
                        return page
            except Exception as e:
                logger.debug(f"Page fetch failed for '{title}': {e}")
                continue

        # --- Pass 3: exact-phrase search as last resort ---
        try:
            raw3 = _candidates_from_search(f'"{topic}"', n=5)
            scored3 = _score_and_filter(raw3)
            for score, title in scored3:
                if score < MIN_ACCEPT_SCORE:
                    break
                if self._wiki:
                    page = self._wiki.page(title)
                    if page.exists() and not _is_disambiguation(page):
                        logger.info(
                            f"Exact-phrase resolver: '{topic}' → '{title}' "
                            f"(score={score:.2f})"
                        )
                        return page
        except Exception as e:
            logger.debug(f"Exact-phrase search failed: {e}")

        return None

    def fetch_random_article(self) -> Optional[WikiArticle]:
        """
        Fetch a random Wikipedia article.
        Skips disambiguation pages.
        """
        if not self._wiki:
            return None

        for _ in range(5):  # Try up to 5 random articles
            try:
                import requests
                response = requests.get(
                    'https://en.wikipedia.org/api/rest_v1/page/random/summary',
                    timeout=10,
                    headers={'User-Agent': 'NEXUS-AI/2.0'}
                )

                if response.status_code == 200:
                    data = response.json()
                    title = data.get('title', '')
                    page_type = data.get('type', '')

                    # REST API marks disambiguation with type='disambiguation'
                    if page_type == 'disambiguation':
                        self._stats['disambiguation_skipped'] += 1
                        continue

                    if title:
                        article = self.learn_about(title)
                        if article:
                            return article

            except Exception as e:
                logger.debug(f"Random article fetch failed: {e}")

        return None

    def _fallback_fetch(self, topic: str) -> Optional[WikiArticle]:
        """Fallback using REST API when wikipedia-api not available."""
        try:
            import requests
            # Use the search endpoint first to get the best match
            response = requests.get(
                'https://en.wikipedia.org/api/rest_v1/page/summary/'
                + topic.replace(' ', '_'),
                timeout=10,
                headers={'User-Agent': 'NEXUS-AI/2.0'}
            )

            if response.status_code == 200:
                data = response.json()

                # Skip disambiguation pages
                if data.get('type') == 'disambiguation':
                    logger.info(
                        f"Fallback: '{topic}' is disambiguation, trying search"
                    )
                    self._stats['disambiguation_skipped'] += 1
                    return self._fallback_search(topic)

                return WikiArticle(
                    title=data.get('title', topic),
                    summary=data.get('extract', ''),
                    full_text=data.get('extract', ''),
                    url=data.get('content_urls', {}).get(
                        'desktop', {}).get('page', ''),
                    page_id=data.get('pageid', 0)
                )
        except Exception as e:
            logger.debug(f"Fallback fetch failed: {e}")

        return None

    def _fallback_search(self, topic: str) -> Optional[WikiArticle]:
        """Search-based fallback when direct page is disambiguation."""
        try:
            import requests
            response = requests.get(
                'https://en.wikipedia.org/w/api.php',
                params={
                    'action': 'query',
                    'list': 'search',
                    'srsearch': topic,
                    'format': 'json',
                    'srlimit': 5,
                    'srnamespace': 0,
                },
                timeout=10,
                headers={'User-Agent': 'NEXUS-AI/2.0'}
            )
            if response.status_code == 200:
                results = response.json().get('query', {}).get('search', [])
                for result in results:
                    title = result.get('title', '')
                    if title.lower().endswith('(disambiguation)'):
                        continue
                    # Fetch this article via REST
                    article_resp = requests.get(
                        'https://en.wikipedia.org/api/rest_v1/page/summary/'
                        + title.replace(' ', '_'),
                        timeout=10,
                        headers={'User-Agent': 'NEXUS-AI/2.0'}
                    )
                    if article_resp.status_code == 200:
                        data = article_resp.json()
                        if data.get('type') != 'disambiguation':
                            return WikiArticle(
                                title=data.get('title', title),
                                summary=data.get('extract', ''),
                                full_text=data.get('extract', ''),
                                url=data.get('content_urls', {}).get(
                                    'desktop', {}).get('page', ''),
                                page_id=data.get('pageid', 0)
                            )
        except Exception as e:
            logger.debug(f"Fallback search failed: {e}")
        return None

    # ==========================================
    # CALLBACKS
    # ==========================================

    def on_article_fetched(self, callback: Callable):
        """Register callback for when an article is fetched."""
        self._callbacks.append(callback)

    # ==========================================
    # CONTINUOUS LEARNING
    # ==========================================

    def start_continuous_learning(self):
        """Start background continuous learning loop."""
        if self._learning_active:
            return

        self._learning_active = True
        self._stats['continuous_running'] = True
        self._learning_thread = threading.Thread(
            target=self._continuous_loop,
            daemon=True,
            name="nexus-wiki-learner"
        )
        self._learning_thread.start()
        logger.info("Continuous Wikipedia learning started")

    def stop_continuous_learning(self):
        """Stop continuous learning."""
        self._learning_active = False
        self._stats['continuous_running'] = False
        if self._learning_thread:
            self._learning_thread.join(timeout=5)
        logger.info("Continuous Wikipedia learning stopped")

    def _continuous_loop(self):
        """Background thread: fetch articles continuously."""
        while self._learning_active:
            try:
                # Priority queue first
                if self._priority_queue:
                    topic = self._priority_queue.pop(0)
                    self.learn_about(topic)
                else:
                    self.fetch_random_article()

                time.sleep(self._delay)

            except Exception as e:
                logger.error(f"Continuous learning error: {e}")
                time.sleep(5)

    def prioritize_topic(self, topic: str):
        """Add a topic to the high-priority learning queue."""
        if topic not in self._priority_queue:
            self._priority_queue.insert(0, topic)
            logger.info(f"Prioritized: '{topic}'")

    # ==========================================
    # STATE & STATS
    # ==========================================

    def get_fetched_titles(self) -> List[str]:
        """Return list of all fetched article titles."""
        return list(self._fetched_titles)

    def get_stats(self) -> Dict:
        """Get client statistics."""
        return self._stats.copy()

    def save_state(self) -> Dict:
        """Save client state."""
        return {
            'fetched_titles': self._fetched_titles[-200:],
            'stats': self._stats.copy(),
            'priority_queue': list(self._priority_queue),
        }

    def load_state(self, state: Dict):
        """Restore client state."""
        self._fetched_titles = state.get('fetched_titles', [])
        for key, val in state.get('stats', {}).items():
            if key in self._stats:
                self._stats[key] = val
        self._priority_queue = state.get('priority_queue', [])
        logger.info("Wikipedia client state restored")

    def __repr__(self):
        return (
            f"<WikipediaClient: {self._stats['articles_fetched']} fetched, "
            f"{self._stats['disambiguation_skipped']} disambig skipped>"
        )