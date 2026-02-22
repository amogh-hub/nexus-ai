"""
NEXUS AI v2.0 - Core Engine
================================
THE CENTRAL BRAIN with full breakthrough integration.

Every query flows through:
1. NLP Understanding
2. Intent Classification
3. Memory Context
4. Knowledge Lookup / Reasoning
5. BREAKTHROUGH: Grounding + Verification + Calibration
6. Response Generation
7. Memory Update

v2.1 FIXES:
  - "yes"/"no" confirmation responses now correctly trigger/cancel
    pending learn requests instead of being looked up as topics
  - Multi-word subjects preserved from parser (quantum physics, etc.)
  - Disambiguation pages filtered at wikipedia_client level
"""

import time
import threading
from typing import Dict, List, Optional
from datetime import datetime

# Core
from core.knowledge_graph import KnowledgeGraph
from core.memory import Memory

# NLP
from nlp.tokenizer import NexusTokenizer
from nlp.parser import QueryParser
from nlp.intent import IntentClassifier
from nlp.embeddings import WordEmbeddings
from nlp.generator import ResponseGenerator
from nlp.semantic_intent import SemanticQueryEnhancer

# Reasoning
from reasoning.logic_engine import LogicEngine
from reasoning.inference import InferenceEngine
from reasoning.problem_solver import ProblemSolver
from reasoning.proof import ProofGenerator

# Learning
from learning.continuous_trainer import ContinuousTrainer
from learning.pattern_learner import PatternLearner
from learning.feedback_loop import FeedbackLoop
from learning.scheduler import LearningScheduler

# Breakthrough
from breakthrough.integration import BreakthroughLayer

# Storage
from storage.cache import QueryCache
from storage.persistence import PersistenceManager

# Persistent memory & Local LLM
from core.persistent_memory import PersistentMemory
from models.local_llm import LocalLLM

# Utils
from utils.logger import get_logger
from utils.config_loader import get_config
from utils.performance import PerformanceMonitor

logger = get_logger("engine")


class NexusEngine:
    """
    NEXUS AI v2.0 Central Engine.

    Full pipeline with breakthrough features:
    Understanding → Knowledge → Reasoning → Grounding → Verification → Response
    """

    def __init__(self):
        self.config = get_config()
        self._initialized = False
        self._running = False
        self._lock = threading.RLock()

        # All components start as None
        self.knowledge_graph = None
        self.memory = None
        self.tokenizer = None
        self.parser = None
        self.intent_classifier = None
        self.semantic_enhancer = None
        self.embeddings = None
        self.generator = None
        self.logic_engine = None
        self.inference_engine = None
        self.problem_solver = None
        self.proof_generator = None
        self.trainer = None
        self.pattern_learner = None
        self.feedback = None
        self.scheduler = None
        self.query_cache = None
        self.persistence = None
        self.perf = None

        # BREAKTHROUGH LAYER
        self.breakthrough = BreakthroughLayer()

        # Revolutionary additions
        self.persistent_memory = PersistentMemory()
        self.local_llm = LocalLLM()

        self._stats = {
            'queries_processed': 0,
            'avg_response_time_ms': 0,
            'total_response_time_ms': 0,
            'errors': 0,
            'start_time': None,
            'last_query_time': None,
            'breakthrough_enhancements': 0
        }

        # FIX: Pending confirmation state
        # When NEXUS says "I don't know X, want me to learn it?",
        # this stores X so that a "yes" reply knows what to learn.
        self._pending_learn_topic: Optional[str] = None

        logger.info("NEXUS Engine v2.0 created")

    # ==========================================
    # INITIALIZATION
    # ==========================================

    def initialize(self) -> bool:
        """Initialize all NEXUS components including breakthroughs."""
        start_time = time.time()
        logger.info("=" * 60)
        logger.info("  NEXUS AI v2.0 — Initializing All Systems...")
        logger.info("=" * 60)

        try:
            # Performance monitor
            self.perf = PerformanceMonitor(
                max_memory_mb=self.config.get('performance.max_memory_mb', 1024)
            )

            # Persistence
            self.persistence = PersistenceManager(
                data_dir=self.config.get('storage.data_directory', 'data/')
            )

            # Knowledge Graph
            logger.info("[1/8] Knowledge Graph...")
            self.knowledge_graph = KnowledgeGraph()

            # Memory
            logger.info("[2/8] Memory System...")
            self.memory = Memory()
            self.persistent_memory.start_session()
            logger.info(f"  Persistent memory session: {self.persistent_memory.session_id}")

            # NLP Pipeline
            logger.info("[3/8] NLP Pipeline...")
            self.tokenizer = NexusTokenizer()
            self.parser = QueryParser()
            self.intent_classifier = IntentClassifier()
            self.semantic_enhancer = SemanticQueryEnhancer()
            self.embeddings = WordEmbeddings(
                dimensions=self.config.get('nlp.embedding_dimensions', 128)
            )
            self.generator = ResponseGenerator()

            # Reasoning
            logger.info("[4/8] Reasoning Engine...")
            self.logic_engine = LogicEngine(self.knowledge_graph)
            self.inference_engine = InferenceEngine(
                self.knowledge_graph, self.logic_engine
            )
            self.problem_solver = ProblemSolver(
                self.knowledge_graph, self.logic_engine,
                self.inference_engine
            )
            self.proof_generator = ProofGenerator()

            # Learning
            logger.info("[5/8] Learning System...")
            self.trainer = ContinuousTrainer(
                self.knowledge_graph, self.embeddings
            )
            self.trainer.initialize(self.knowledge_graph, self.embeddings)
            self.pattern_learner = PatternLearner(self.knowledge_graph)
            self.feedback = FeedbackLoop(self.knowledge_graph)
            self.scheduler = LearningScheduler()

            # Cache
            logger.info("[6/8] Cache System...")
            self.query_cache = QueryCache(max_size=5000)

            # BREAKTHROUGH LAYER
            logger.info("[7/8] Breakthrough Layer...")
            if self.config.get('breakthrough.enabled', True):
                self.breakthrough.initialize(
                    knowledge_graph=self.knowledge_graph,
                    logic_engine=self.logic_engine,
                    response_generator=self.generator
                )

            # Restore state
            logger.info("[8/8] Restoring State...")
            self._restore_state()

            self._initialized = True
            self._stats['start_time'] = datetime.now().isoformat()

            elapsed = (time.time() - start_time) * 1000
            logger.info("=" * 60)
            logger.info(f"  NEXUS AI v2.0 — Ready in {elapsed:.0f}ms")
            logger.info(f"  Knowledge: {self.knowledge_graph}")
            logger.info(f"  Breakthrough: {self.breakthrough}")
            logger.info("=" * 60)

            return True

        except Exception as e:
            logger.critical(f"Initialization failed: {e}")
            import traceback
            traceback.print_exc()
            return False

    def start_learning(self):
        """Start continuous learning."""
        if not self._initialized:
            return
        self.trainer.start()
        self._running = True
        logger.info("🧠 Continuous learning ACTIVE")

    def stop_learning(self):
        """Stop continuous learning."""
        if self.trainer:
            self.trainer.stop()
        self._running = False

    def shutdown(self):
        """Graceful shutdown."""
        logger.info("NEXUS AI shutting down...")
        self.stop_learning()
        self._save_state()
        if self.embeddings:
            self.embeddings.save()
        if self.knowledge_graph:
            self.knowledge_graph.close()
        logger.info("NEXUS AI shutdown complete")

    # ==========================================
    # MAIN QUERY PROCESSING
    # ==========================================

    def process_query(self, query: str) -> Dict:
        """
        THE MAIN METHOD.

        Full pipeline:
        1. Parse query (detect confirmation words first)
        2. If pending confirmation + user said yes/no → handle it
        3. Otherwise: normal knowledge/reasoning/social flow
        4. Generate Response
        5. BREAKTHROUGH: Ground & Verify & Calibrate
        6. Record & Return
        """
        start_time = time.time()

        if not self._initialized:
            return self._error_response("NEXUS not initialized.")

        self.perf.start_timer('query')
        self._stats['queries_processed'] += 1
        self._stats['last_query_time'] = datetime.now().isoformat()

        try:
            # Parse first so we can check for confirmation before cache
            parsed = self.parser.parse(query)

            # ── FIX: Handle yes/no confirmation responses ──────────────────
            # When the user says "yes" after NEXUS offered to learn a topic,
            # we must handle it here before any cache lookup or routing,
            # otherwise "yes" gets treated as a fresh knowledge query.
            if parsed.intent == 'confirmation':
                if self._pending_learn_topic:
                    result = self._handle_confirmation(parsed)
                    elapsed = (time.time() - start_time) * 1000
                    response_text = result.get(
                        'response',
                        "Okay!" if parsed.is_affirmative else "No problem!"
                    )
                    self.memory.add_user_message(query, {
                        'intent': 'confirmation',
                        'topic': self._pending_learn_topic,
                    })
                    self.memory.add_nexus_response(response_text, {
                        'type': result.get('type'),
                        'confidence': result.get('confidence'),
                        'topic': result.get('subject'),
                    })
                    self.perf.stop_timer('query')
                    subject = result.get('subject', '')
                    return {
                        'response': response_text,
                        'type': result.get('type', 'confirmation'),
                        'confidence': result.get('confidence', 1.0),
                        'calibrated_confidence': None,
                        'trust_score': None,
                        'trust_label': None,
                        'trust_icon': None,
                        'proof': None,
                        'grounding': None,
                        'reliability': None,
                        'reliability_warning': None,
                        'caveats': [],
                        'knowledge_gaps': [],
                        'sources': result.get('sources', []),
                        'verified_claims': 0,
                        'total_claims': 0,
                        'time_ms': round(elapsed, 2),
                        'learned': result.get('learned', False),
                        'from_cache': False,
                        'why_line': f"Learned from Wikipedia: {subject}." if result.get('learned') and subject else None,
                        'suggest_followup': f"Ask me about {subject}" if result.get('learned') and subject else None,
                        'primary_source': f"Wikipedia: {subject}" if result.get('learned') and subject else None,
                        'knowledge_coverage': None,
                        'metadata': {
                            'intent': {'name': 'confirmation', 'category': 'social'},
                            'parsed_subject': subject,
                            'parsed_relation': None,
                            'query_type': 'social',
                            'enhancement_time_ms': 0,
                        }
                    }
                else:
                    # No pending offer — reply clearly so "yes" isn't treated as a topic
                    elapsed = (time.time() - start_time) * 1000
                    response_text = (
                        "Yes to what? Ask me about a topic (e.g. 'Pakistan' or 'quantum physics') "
                        "and I can try to learn it from Wikipedia."
                    )
                    self.memory.add_user_message(query, {'intent': 'confirmation', 'topic': None})
                    self.memory.add_nexus_response(response_text, {'type': 'clarification', 'topic': None})
                    self.perf.stop_timer('query')
                    return {
                        'response': response_text,
                        'type': 'clarification',
                        'confidence': 0.9,
                        'calibrated_confidence': None,
                        'trust_score': None,
                        'trust_label': None,
                        'trust_icon': None,
                        'proof': None,
                        'grounding': None,
                        'reliability': None,
                        'reliability_warning': None,
                        'caveats': [],
                        'knowledge_gaps': [],
                        'sources': [],
                        'verified_claims': 0,
                        'total_claims': 0,
                        'time_ms': round(elapsed, 2),
                        'learned': False,
                        'from_cache': False,
                        'metadata': {'intent': {'name': 'confirmation', 'category': 'social'}},
                    }
            # ──────────────────────────────────────────────────────────────

            # Normal flow — check cache
            cached = self.query_cache.get_cached_query(query)
            if cached:
                cached['from_cache'] = True
                cached['time_ms'] = round((time.time() - start_time) * 1000, 2)
                self.perf.stop_timer('query')
                return cached

            # Step 1: Intent + Context
            intent = self.intent_classifier.classify(query)
            context = self.memory.get_relevant_context(query)

            # SEMANTIC ENHANCEMENT: fills gaps in entity/intent extraction
            # Runs after the rule-based classifier to add semantic understanding
            if self.semantic_enhancer:
                enhancement = self.semantic_enhancer.enhance(
                    query,
                    existing_intent=intent.name,
                    existing_subject=parsed.subject
                )
                # If parser missed the subject, semantic extractor fills it in
                if enhancement.get('override_subject') and enhancement.get('inferred_subject'):
                    parsed.subject = enhancement['inferred_subject']
                    logger.debug(f"Semantic subject override: '{parsed.subject}'")
                # If user is correcting NEXUS, route as correction
                if enhancement.get('correction_detected'):
                    context['correction_data'] = enhancement.get('correction_data')
                    context['is_correction'] = True
                # Store disambiguation alternatives for wikipedia fallback
                context['disambiguation_alternatives'] = enhancement.get(
                    'disambiguation_alternatives', []
                )
                # Store semantic entities for richer lookup
                context['semantic_entities'] = enhancement.get('semantic_entities', [])

            # Handle follow-ups: if no subject parsed, use previous topic
            if context.get('is_followup') and not parsed.subject:
                parsed.subject = context.get('previous_topic')

            # Record in memory
            self.memory.add_user_message(query, {
                'intent': intent.name,
                'topic': parsed.subject,
                'entities': parsed.entities
            })
            # Persistent memory
            self.persistent_memory.add_user_message(query, parsed.subject or "")

            # Step 2: Route to handler
            base_result = self._route_query(query, intent, parsed, context)

            # ── FIX: Track pending learn topic ────────────────────────────
            # If the result is not_found, store the topic so the next
            # "yes" from the user knows what to learn.
            if base_result.get('type') == 'not_found' and base_result.get('subject'):
                self._pending_learn_topic = base_result['subject']
                logger.debug(f"Pending learn topic: '{self._pending_learn_topic}'")
            else:
                # Successful result — clear any pending topic
                self._pending_learn_topic = None
            # ──────────────────────────────────────────────────────────────

            # Step 3: Generate response text (LLM-enhanced if available)
            base_response = self.generator.generate(
                base_result, parsed.to_dict()
            )

            # Try LLM formatting for knowledge_bundle responses
            response_text = base_response
            if (self.local_llm.is_loaded and
                    base_result.get('type') in ('knowledge_bundle', 'factual') and
                    base_result.get('knowledge')):
                llm_response = self.local_llm.format_knowledge_response(
                    subject=base_result.get('subject', parsed.subject or ''),
                    knowledge=base_result['knowledge'],
                    question=query,
                )
                if llm_response:
                    # Keep structured metadata (header, source, coverage) but
                    # replace the body with LLM-natural language
                    response_text = llm_response
                    # Append source footer from template response if present
                    if '· Knowledge coverage' in base_response or 'Source:' in base_response:
                        for line in base_response.split('\n'):
                            if 'Source:' in line or 'Knowledge coverage' in line:
                                response_text += f'\n\n{line.strip()}'
                                break

            base_result['response'] = response_text

            # Step 4: BREAKTHROUGH ENHANCEMENT (skip for not_found for fast reply)
            enhanced = base_result
            if (self.config.get('breakthrough.enabled', True) and
                    self.breakthrough._initialized and
                    base_result.get('type') != 'not_found'):
                enhanced = self.breakthrough.enhance_response(
                    base_result, query, parsed.to_dict()
                )
                self._stats['breakthrough_enhancements'] += 1

            # Step 5: Build final result
            elapsed = (time.time() - start_time) * 1000

            # Revolutionary: one-line "Why?" and follow-up suggestion
            why_line = self._build_why_line(enhanced, base_result)
            suggest_followup = self._build_suggest_followup(enhanced, base_result)
            primary_source = (base_result.get('knowledge') or {}).get('primary_source', '')
            knowledge_coverage = (base_result.get('knowledge') or {}).get('related_count', 0)

            final = {
                'response': enhanced.get('response', response_text),
                'type': enhanced.get('type', 'unknown'),
                'confidence': enhanced.get('confidence', 0.5),
                'calibrated_confidence': enhanced.get('calibrated_confidence'),
                'trust_score': enhanced.get('trust_score'),
                'trust_label': enhanced.get('trust_label'),
                'trust_icon': enhanced.get('trust_icon'),
                'proof': enhanced.get('proof'),
                'grounding': enhanced.get('grounding'),
                'reliability': enhanced.get('reliability'),
                'reliability_warning': enhanced.get('reliability_warning'),
                'caveats': enhanced.get('caveats', []),
                'knowledge_gaps': enhanced.get('knowledge_gaps', []),
                'sources': enhanced.get('sources', []),
                'verified_claims': enhanced.get('verified_claims', 0),
                'total_claims': enhanced.get('total_claims', 0),
                'time_ms': round(elapsed, 2),
                'learned': enhanced.get('learned', False),
                'from_cache': False,
                'why_line': why_line,
                'suggest_followup': suggest_followup,
                'primary_source': primary_source or enhanced.get('primary_source'),
                'knowledge_coverage': knowledge_coverage or enhanced.get('knowledge_coverage'),
                'offer_learn': base_result.get('type') == 'not_found' and bool(base_result.get('subject')),
                'metadata': {
                    'intent': intent.to_dict(),
                    'parsed_subject': parsed.subject,
                    'parsed_relation': parsed.relation,
                    'query_type': intent.category,
                    'enhancement_time_ms': enhanced.get('enhancement_time_ms', 0)
                }
            }

            # Step 6: Record response in memory
            self.memory.add_nexus_response(response_text, {
                'type': base_result.get('type'),
                'confidence': final.get('confidence'),
                'topic': parsed.subject
            })
            # Persistent memory — survives restarts
            self.persistent_memory.add_nexus_message(
                enhanced.get('response', response_text),
                {
                    'type': final.get('type'),
                    'topic': parsed.subject or '',
                    'confidence': final.get('confidence', 0),
                    'source': final.get('primary_source', ''),
                }
            )

            # Step 7: Record for calibration
            if (self.breakthrough._initialized and
                    final.get('confidence', 0) > 0 and
                    parsed.subject):
                was_answered = final.get('type') != 'not_found'
                self.breakthrough.record_outcome(
                    final['confidence'], was_answered, parsed.subject or ''
                )

            # Step 8: Cache
            self.query_cache.cache_query(query, final)

            # Step 9: Update stats
            self._stats['total_response_time_ms'] += elapsed
            self._stats['avg_response_time_ms'] = round(
                self._stats['total_response_time_ms'] /
                self._stats['queries_processed'], 2
            )

            self.perf.stop_timer('query')
            return final

        except Exception as e:
            elapsed = (time.time() - start_time) * 1000
            logger.error(f"Query error: {e}")
            import traceback
            traceback.print_exc()
            self._stats['errors'] += 1
            self._pending_learn_topic = None  # clear on error
            return {
                'response': (
                    f"I encountered an error processing your query. "
                    f"Please try rephrasing. (Error: {str(e)[:100]})"
                ),
                'type': 'error',
                'confidence': 0,
                'calibrated_confidence': None,
                'trust_score': None,
                'trust_label': None,
                'trust_icon': None,
                'proof': None,
                'grounding': None,
                'reliability': None,
                'reliability_warning': None,
                'caveats': [],
                'knowledge_gaps': [],
                'sources': [],
                'verified_claims': 0,
                'total_claims': 0,
                'time_ms': round(elapsed, 2),
                'learned': False,
                'from_cache': False,
                'metadata': {'error': str(e)}
            }

    # ==========================================
    # QUERY ROUTING
    # ==========================================

    def _route_query(self, query, intent, parsed, context) -> Dict:
        """Route to appropriate handler."""
        category = intent.category
        name = intent.name

        # Correction routing — takes priority over normal knowledge lookup
        if context.get('is_correction'):
            return self._handle_correction(query, parsed, context)

        if category == 'social':
            return self._handle_social(name)
        if category == 'meta':
            return self._handle_meta(name, query)
        if category == 'command':
            return self._handle_command(name, parsed)
        if category == 'reasoning':
            return self._handle_reasoning(query, name, parsed, context)

        # Default: knowledge
        return self._handle_knowledge(query, name, parsed, context)

    # ==========================================
    # CORRECTION HANDLER — Learn from user fixes
    # ==========================================

    def _handle_correction(self, query: str, parsed, context) -> Dict:
        """
        Handle user corrections like:
        "Actually, Einstein was German, not Swiss"
        "That's wrong — the capital of France is Paris"

        Stores the correction in the knowledge graph AND persistent memory.
        Next time the question is asked, NEXUS gives the right answer.
        """
        correction_data = context.get('correction_data', {})
        groups = correction_data.get('groups', ())
        raw_match = correction_data.get('raw_match', query)
        subject = parsed.subject or ''

        stored = False
        response_detail = ""

        # Try to extract structured correction
        if len(groups) >= 3:
            # Pattern: "X is Y, not Z" → groups = (X, Y, Z)
            subj = groups[0].strip() if groups[0] else subject
            correct_val = groups[1].strip() if len(groups) > 1 else ''
            wrong_val = groups[2].strip() if len(groups) > 2 else ''

            if subj and correct_val and self.knowledge_graph:
                # Store correction as high-confidence fact
                rel = 'is_a' if not parsed.relation else parsed.relation
                ok = self.knowledge_graph.add_fact(
                    subject=subj,
                    relation=rel,
                    obj=correct_val,
                    confidence=0.95,
                    source='user_correction'
                )
                if ok:
                    stored = True
                    response_detail = (
                        f"Got it — I've updated my knowledge: "
                        f"**{subj}** → {rel.replace('_', ' ')} → **{correct_val}**"
                    )
                    if wrong_val:
                        response_detail += f" (replacing '{wrong_val}')"
                    # Invalidate cache for this subject
                    self.query_cache.invalidate_topic(subj)

        if not stored:
            # Generic acknowledgment — can't parse exact correction but note it
            response_detail = (
                "Thanks for the correction. I've noted it, though I wasn't able to "
                "parse the exact fact to update. Could you rephrase as: "
                "'Actually, [subject] [relation] [correct value], not [wrong value]'?"
            )

        # Also submit to feedback loop for pattern learning
        if self.feedback:
            try:
                self.feedback.submit_correction(
                    query=query,
                    original_answer='',
                    correct_answer=query,
                    subject=subject or 'unknown',
                    relation=parsed.relation or 'unknown'
                )
            except Exception:
                pass

        return {
            'type': 'correction_accepted',
            'subject': subject,
            'response': response_detail,
            'stored': stored,
            'confidence': 0.95 if stored else 0.5,
            'sources': ['user_correction'],
        }

    # ==========================================
    # CONFIRMATION HANDLER  (NEW — FIX)
    # ==========================================

    def _handle_confirmation(self, parsed) -> Dict:
        """
        Handle yes/no responses to NEXUS's pending learn offer.

        When NEXUS says "I don't have info about X. Would you like me
        to learn it from Wikipedia?" and the user replies "yes" —
        this method fires and learns X immediately.

        Without this fix: "yes" was treated as a fresh topic query,
        causing NEXUS to look up the word "yes" on Wikipedia.
        """
        topic = self._pending_learn_topic
        self._pending_learn_topic = None  # Always clear after handling

        # User said no
        if parsed.is_negative or not parsed.is_affirmative:
            return {
                'type': 'confirmation',
                'subject': topic,
                'response': (
                    f"No problem! I won't look up '{topic}' right now. "
                    f"Feel free to ask me something else."
                ),
                'confidence': 1.0,
                'learned': False,
                'sources': []
            }

        # User said yes — learn the topic now
        if not self.trainer:
            return {
                'type': 'confirmation',
                'subject': topic,
                'response': (
                    "I'd like to learn that, but my learning system "
                    "isn't active right now. Try asking me again later."
                ),
                'confidence': 0.5,
                'learned': False,
                'sources': []
            }

        logger.info(f"User confirmed learning: '{topic}'")
        result = self.trainer.learn_topic(topic)

        if result.get('status') == 'learned':
            facts_added = result.get('facts_added', 0)
            # Invalidate any cached queries that touched this topic
            # so the next query gets fresh knowledge
            if self.query_cache:
                self.query_cache.invalidate_topic(topic)
                # Also invalidate the article title (may differ in case)
                learned_title = result.get('topic', topic)
                if learned_title and learned_title.lower() != topic.lower():
                    self.query_cache.invalidate_topic(learned_title)

            # Try to retrieve knowledge - first by original topic, then by article title
            knowledge = self.knowledge_graph.get_knowledge(topic)
            if not knowledge.get('found'):
                learned_title = result.get('topic', topic)
                if learned_title and learned_title.lower() != topic.lower():
                    knowledge = self.knowledge_graph.get_knowledge(learned_title)

            # Use the actual stored concept name if found
            actual_subject = knowledge.get('concept', topic) if knowledge.get('found') else topic

            if knowledge.get('found'):
                definition = knowledge.get('definition', '')
                key_facts = knowledge.get('facts_about', [])[:3]

                facts_text = ''
                if key_facts:
                    parts = []
                    for f in key_facts:
                        rel = f.get('relation', '').replace('_', ' ')
                        tgt = f.get('target', '')
                        if rel and tgt:
                            parts.append(f"{rel} {tgt}")
                    if parts:
                        facts_text = ' Here is what I learned: ' + '; '.join(parts) + '.'

                summary = definition[:200] if definition else ''
                if summary:
                    summary = f' {summary}'

                return {
                    'type': 'knowledge_bundle',
                    'subject': actual_subject,
                    'knowledge': knowledge,
                    'response': (
                        f"✅ Done! I just learned about **{actual_subject}** "
                        f"({facts_added} facts from Wikipedia).{summary}{facts_text}"
                    ),
                    'confidence': 0.85,
                    'learned': True,
                    'sources': ['wikipedia']
                }

            # Learned but couldn't retrieve yet
            learned_title = result.get('topic', topic)
            return {
                'type': 'confirmation',
                'subject': learned_title,
                'response': (
                    f"✅ I learned about '{learned_title}' ({facts_added} facts added). "
                    f"Ask me about it now and I should be able to answer!"
                ),
                'confidence': 0.75,
                'learned': True,
                'sources': ['wikipedia']
            }

        # Learning failed — give a clear, actionable message
        return {
            'type': 'not_found',
            'subject': topic,
            'response': (
                f"I couldn't find a single clear Wikipedia article for '{topic}' "
                f"(often that means a disambiguation page). Try something more specific — "
                f"e.g. 'Pakistan', 'History of Pakistan', or 'Film' instead of 'movies' — "
                f"or I can try again later."
            ),
            'confidence': 0.2,
            'learned': False,
            'sources': []
        }

    def _build_why_line(self, enhanced: Dict, base_result: Dict) -> Optional[str]:
        """One-line explanation: why this answer (coverage/source)."""
        result_type = enhanced.get('type', '')
        knowledge = base_result.get('knowledge') or enhanced.get('knowledge') or {}
        if result_type == 'not_found':
            subject = base_result.get('subject') or enhanced.get('subject') or ''
            return f"No facts yet for '{subject}'; I'd need to learn it."
        n = knowledge.get('related_count', 0)
        src = (knowledge.get('primary_source') or '').strip()
        if n > 0 and src:
            return f"Based on {n} facts in your graph. Source: {src}."
        if n > 0:
            return f"Based on {n} facts in your graph."
        if src:
            return f"Source: {src}."
        return None

    def _build_suggest_followup(self, enhanced: Dict, base_result: Dict) -> Optional[str]:
        """After learning: suggest 'Ask me about X'."""
        if not enhanced.get('learned'):
            return None
        subject = base_result.get('subject') or enhanced.get('subject') or ''
        if subject:
            return f"Ask me about {subject}"
        return None

            # ==========================================
    # SMART SUBJECT RESOLUTION
    # ==========================================

    def _resolve_subject(self, parsed, context):
        """
        Intelligently determine the real subject of the query.
        Prevents verbs like 'invented' being treated as entities.
        """

        # 1️⃣ Primary: parser-extracted subject
        if parsed.subject:
            return parsed.subject

        # 2️⃣ If property/relation question, use last key term
        # Example: "Who invented the telephone?"
        if parsed.relation and parsed.key_terms:
            return parsed.key_terms[-1]

        # 3️⃣ Follow-up question support
        if context.get('previous_topic'):
            return context['previous_topic']

        # 4️⃣ Safe fallback: use last noun-like key term
        if parsed.key_terms:
            return parsed.key_terms[-1]

        return None

    # ==========================================
    # KNOWLEDGE HANDLER (ULTIMATE REFINED VERSION)
    # ==========================================

    def _handle_knowledge(self, query, intent_name, parsed, context) -> Dict:
        """
        Handles factual and exploratory knowledge queries.
        Fully refined to prevent verb-learning and bad entity extraction.
        """

        subject = self._resolve_subject(parsed, context)

        if not subject:
            return {
                'type': 'not_found',
                'subject': query,
                'message': "I couldn't determine the topic of your question."
            }

        # ============================================================
        # 1️⃣ PROPERTY QUESTIONS (Who/Where/When/What about X)
        # ============================================================

        if parsed.relation:
            facts = self.knowledge_graph.query(
                subject=subject,
                relation=parsed.relation
            )
            # Also try with title-cased subject if no results
            if not facts and subject.title() != subject:
                facts = self.knowledge_graph.query(
                    subject=subject.title(),
                    relation=parsed.relation
                )

            if facts:
                answers = [f.get('object') for f in facts if f.get('object')]
                if answers:
                    return {
                        'type': 'factual',
                        'subject': subject,
                        'relation': parsed.relation,
                        'answers': answers,
                        'confidence': max(
                            f.get('confidence', 0.6) for f in facts
                        ),
                        'sources': ['knowledge_graph']
                    }

            # Try reasoning engine fallback
            result = self.logic_engine.reason(
                subject,
                parsed.relation,
                parsed.object
            )

            if result.proved:
                proof = self.proof_generator.from_reasoning_result(result)
                return {
                    'type': 'factual',
                    'subject': subject,
                    'relation': parsed.relation,
                    'answers': [result.conclusion.obj],
                    'confidence': result.confidence,
                    'proof': proof.to_dict(),
                    'sources': ['reasoning_engine']
                }

            # Relation-specific query failed but we may still have
            # general knowledge about the subject — return that instead
            # of going straight to not_found
            knowledge = self.knowledge_graph.get_knowledge(subject)
            if knowledge.get('found'):
                return {
                    'type': 'knowledge_bundle',
                    'subject': subject,
                    'knowledge': knowledge,
                    'confidence': 0.7,
                    'sources': ['knowledge_graph']
                }

        # ============================================================
        # 2️⃣ DEFINITION / EXPLORATION
        # ============================================================

        if intent_name in ('definition_request', 'exploration'):
            knowledge = self.knowledge_graph.get_knowledge(subject)
            if knowledge.get('found'):
                return {
                    'type': 'knowledge_bundle',
                    'subject': knowledge.get('concept', subject),
                    'knowledge': knowledge,
                    'confidence': 0.9,
                    'sources': ['knowledge_graph']
                }
            # Try title-cased version
            subject_title = subject.title()
            if subject_title != subject:
                knowledge = self.knowledge_graph.get_knowledge(subject_title)
                if knowledge.get('found'):
                    return {
                        'type': 'knowledge_bundle',
                        'subject': knowledge.get('concept', subject_title),
                        'knowledge': knowledge,
                        'confidence': 0.9,
                        'sources': ['knowledge_graph']
                    }

        # ============================================================
        # 3️⃣ GENERAL KNOWLEDGE LOOKUP
        # ============================================================

        knowledge = self.knowledge_graph.get_knowledge(subject)
        if knowledge.get('found'):
            return {
                'type': 'knowledge_bundle',
                'subject': knowledge.get('concept', subject),  # use actual stored label
                'knowledge': knowledge,
                'confidence': 0.8,
                'sources': ['knowledge_graph']
            }

        # Try title-cased version (Wikipedia stores "Physics" not "physics")
        subject_title = subject.title()
        if subject_title != subject:
            knowledge = self.knowledge_graph.get_knowledge(subject_title)
            if knowledge.get('found'):
                return {
                    'type': 'knowledge_bundle',
                    'subject': knowledge.get('concept', subject_title),
                    'knowledge': knowledge,
                    'confidence': 0.8,
                    'sources': ['knowledge_graph']
                }

        # ============================================================
        # 4️⃣ UNKNOWN SUBJECT (SAFE)
        # ============================================================

        return self._handle_unknown(subject)

    # ==========================================
    # REASONING HANDLER
    # ==========================================

    def _handle_reasoning(self, query, intent_name, parsed, context) -> Dict:
        """Handle reasoning queries."""
        subject = parsed.subject
        obj = parsed.object

        # Comparison
        if intent_name == 'comparison' and subject and obj:
            similarities = self.knowledge_graph.find_similarities(subject, obj)
            connection = self.knowledge_graph.find_connection(subject, obj)

            multi_hop_result = None
            if self.breakthrough._initialized:
                multi_hop_result = self.breakthrough.enhance_reasoning(
                    subject, obj,
                    f"How are {subject} and {obj} connected?"
                )

            proof = self.proof_generator.generate_comparison_proof(
                subject, obj, similarities, connection
            )

            return {
                'type': 'comparison',
                'subject_a': subject,
                'subject_b': obj,
                'similarities': similarities,
                'connection_path': connection,
                'multi_hop': multi_hop_result,
                'confidence': max(similarities.get('similarity_score', 0), 0.3),
                'proof': proof.to_dict(),
                'sources': ['knowledge_graph', 'reasoning_engine']
            }

        # Relationship
        if intent_name == 'relationship_query' and subject and obj:
            connection = self.knowledge_graph.find_connection(subject, obj)

            multi_hop_result = None
            if self.breakthrough._initialized:
                multi_hop_result = self.breakthrough.enhance_reasoning(
                    subject, obj,
                    f"How are {subject} and {obj} related?"
                )

            return {
                'type': 'connection',
                'connection': connection or {
                    'connected': False,
                    'concept_a': subject,
                    'concept_b': obj
                },
                'multi_hop': multi_hop_result,
                'confidence': 0.8 if connection and connection.get('connected') else 0.0,
                'sources': ['knowledge_graph']
            }

        # Causal / explanation
        if intent_name in ('causal_query', 'explanation_request'):
            solution = self.problem_solver.solve(query, parsed.to_dict())
            proof = self.proof_generator.from_solution(solution)
            return {
                'type': 'factual' if solution.solved else 'not_found',
                'subject': subject,
                'answers': [solution.final_answer] if solution.solved else [],
                'confidence': solution.confidence,
                'proof': proof.to_dict(),
                'sources': ['reasoning_engine']
            }

        # Verification / yes-no
        if intent_name in ('fact_check', 'yes_no_question') and subject:
            rel = parsed.relation or 'is_a'
            result = self.logic_engine.deduce(subject, rel, obj)
            proof = self.proof_generator.from_reasoning_result(result)
            return {
                'type': 'verification',
                'subject': subject,
                'relation': rel,
                'object': obj,
                'verified': result.proved,
                'confidence': result.confidence,
                'proof': proof.to_dict(),
                'sources': ['reasoning_engine']
            }

        # General problem solving
        solution = self.problem_solver.solve(query, parsed.to_dict())
        if solution.solved:
            proof = self.proof_generator.from_solution(solution)
            return {
                'type': 'factual',
                'subject': subject,
                'answers': [solution.final_answer],
                'confidence': solution.confidence,
                'proof': proof.to_dict(),
                'sources': ['problem_solver']
            }

        return self._handle_unknown(subject or query)

    # ==========================================
    # SOCIAL HANDLER
    # ==========================================

    def _handle_social(self, intent_name) -> Dict:
        """Handle social interactions."""
        stats = self.knowledge_graph.graph.get_stats()
        if intent_name == 'greeting':
            return {
                'type': 'greeting',
                'fact_count': stats.get('total_edges', 0)
            }
        elif intent_name == 'gratitude':
            return {'type': 'gratitude'}
        elif intent_name == 'farewell':
            return {'type': 'farewell'}
        return {'type': 'greeting', 'fact_count': 0}

    # ==========================================
    # META HANDLER
    # ==========================================

    def _handle_meta(self, intent_name, query="") -> Dict:
        """Handle meta queries about NEXUS."""
        query_lower = query.lower()

        if any(w in query_lower for w in ['self-test', 'test yourself', 'self test']):
            if self.breakthrough._initialized:
                test_result = self.breakthrough.run_self_test(20)
                return {
                    'type': 'stats',
                    'stats': {'self_test': test_result}
                }

        if any(w in query_lower for w in ['self-aware', 'self aware', 'assess yourself',
                                            'how are you doing', 'self assessment']):
            if self.breakthrough._initialized:
                return {
                    'type': 'stats',
                    'stats': {
                        'self_assessment': self.breakthrough.get_self_assessment()
                    }
                }

        if any(w in query_lower for w in ['hypothes', 'discover', 'patterns']):
            if self.breakthrough._initialized:
                return {
                    'type': 'stats',
                    'stats': {
                        'hypotheses': self.breakthrough.generate_hypotheses(10)
                    }
                }

        if any(w in query_lower for w in ['calibrat', 'accuracy', 'how accurate']):
            if self.breakthrough._initialized:
                return {
                    'type': 'stats',
                    'stats': {
                        'calibration': self.breakthrough.get_calibration_report()
                    }
                }

        if any(w in query_lower for w in ['reliab', 'how reliable', 'trust']):
            if self.breakthrough._initialized:
                profile = self.breakthrough.get_knowledge_profile()
                return {
                    'type': 'stats',
                    'stats': {'knowledge_profile': profile}
                }

        if any(w in query_lower for w in ['what should', 'learn next', 'recommend']):
            if self.breakthrough._initialized:
                recs = self.breakthrough.what_should_i_learn(10)
                return {
                    'type': 'stats',
                    'stats': {'learning_recommendations': recs}
                }

        if intent_name == 'meta_help':
            return {'type': 'help'}

        if intent_name == 'meta_stats':
            return {
                'type': 'stats',
                'stats': self.get_stats()
            }

        if intent_name == 'meta_learning':
            return {
                'type': 'learning_status',
                'learning': self.trainer.get_stats() if self.trainer else {},
                'recent_articles': (
                    self.trainer.wiki_client.get_fetched_titles()[-10:]
                    if self.trainer and self.trainer.wiki_client else []
                )
            }

        return {'type': 'help'}

    # ==========================================
    # COMMAND HANDLER
    # ==========================================

    def _handle_command(self, intent_name, parsed) -> Dict:
        """Handle command intents."""
        if intent_name == 'learn_command' and parsed.subject:
            result = self.trainer.learn_topic(parsed.subject)
            if result.get('status') == 'learned':
                # Invalidate stale cache entries for this topic
                if self.query_cache:
                    self.query_cache.invalidate_topic(parsed.subject)
                knowledge = self.knowledge_graph.get_knowledge(parsed.subject)
                return {
                    'type': 'knowledge_bundle',
                    'subject': parsed.subject,
                    'knowledge': knowledge,
                    'learned': True,
                    'learning_result': result,
                    'confidence': 0.8,
                    'sources': ['wikipedia']
                }
            return {
                'type': 'not_found',
                'subject': parsed.subject,
                'learning_result': result
            }
        return {'type': 'help'}

    # ==========================================
    # UNKNOWN TOPIC HANDLER
    # ==========================================

    def _handle_unknown(self, subject) -> Dict:
        """
        Handle unknown topics.

        Schedules the topic for background learning and returns a
        not_found result that includes the subject — this subject
        gets stored in _pending_learn_topic so that if the user
        says "yes", we know what to learn.
        """
        if self.scheduler:
            self.scheduler.schedule_from_user_query(subject)

        # ── INSTANT RESPONSE FIX ────────────────────────────────────────────
        # Previously NEXUS fetched Wikipedia BEFORE responding (8-9 second wait).
        # Now: return immediately, let user say "yes" to trigger the fetch.
        # This makes "I don't know" responses instant (<200ms).
        # ────────────────────────────────────────────────────────────────────

        suggestions = self._get_suggestions(subject)
        return {
            'type': 'not_found',
            'subject': subject,          # ← critical: must be set for pending_learn
            'suggestions': suggestions
        }

    def _get_suggestions(self, query) -> List[str]:
        """Get similar concepts from knowledge graph."""
        results = self.knowledge_graph.search(query, limit=5)
        return [r.get('label', '') for r in results if r.get('label')]

    # ==========================================
    # PUBLIC API
    # ==========================================

    def get_stats(self) -> Dict:
        """Get comprehensive stats."""
        learning_stats = self.trainer.get_stats() if self.trainer else {}
        # Inject recent article titles for the learning page
        if self.trainer and self.trainer.wiki_client:
            wiki_st = learning_stats.get('wikipedia', {})
            titles = self.trainer.wiki_client.get_fetched_titles()
            wiki_st['recent_titles'] = titles[-30:]
            wiki_st['articles_fetched'] = len(titles)
            learning_stats['wikipedia'] = wiki_st

        stats = {
            'engine': self._stats.copy(),
            'graph': self.knowledge_graph.graph.get_stats() if self.knowledge_graph else {},
            'learning': learning_stats,
            'memory': self.memory.get_stats() if self.memory else {},
            'persistent_memory': self.persistent_memory.get_stats() if self.persistent_memory else {},
            'local_llm': self.local_llm.get_stats() if self.local_llm else {'model_loaded': False},
            'performance': self.perf.get_metrics() if self.perf else {},
        }
        if self.breakthrough._initialized:
            stats['breakthrough'] = self.breakthrough.get_stats()
        return stats

    def get_knowledge(self, concept: str) -> Dict:
        if self.knowledge_graph:
            return self.knowledge_graph.get_knowledge(concept)
        return {'found': False}

    def get_reliability(self, topic: str) -> Dict:
        """Get reliability assessment for a topic."""
        if self.breakthrough._initialized:
            return self.breakthrough.get_reliability_report(topic)
        return {'error': 'Breakthrough layer not available'}

    def submit_feedback(self, feedback_type: str, **kwargs) -> Dict:
        if not self.feedback:
            return {'status': 'error'}
        if feedback_type == 'correction':
            out = self.feedback.submit_correction(**kwargs)
            if self.breakthrough._initialized:
                topic = kwargs.get('topic') or kwargs.get('query', '')[:50]
                self.breakthrough.record_outcome(0.5, False, topic)
            return out
        elif feedback_type == 'rating':
            out = self.feedback.submit_rating(**kwargs)
            if self.breakthrough._initialized:
                rating = kwargs.get('rating', 0)
                topic = kwargs.get('topic') or kwargs.get('query', '')[:50]
                self.breakthrough.record_outcome(0.5, rating >= 4, topic)
            return out
        elif feedback_type == 'new_fact':
            return self.feedback.submit_new_fact(**kwargs)
        elif feedback_type == 'confirmation':
            out = self.feedback.submit_confirmation(**kwargs)
            if self.breakthrough._initialized:
                topic = kwargs.get('topic') or kwargs.get('query', '')[:50]
                self.breakthrough.record_outcome(0.9, True, topic)
            return out
        return {'status': 'unknown_type'}

    @property
    def is_initialized(self):
        return self._initialized

    @property
    def is_learning(self):
        return self._running

    def _error_response(self, msg):
        return {
            'response': msg, 'type': 'error', 'confidence': 0,
            'time_ms': 0, 'from_cache': False, 'metadata': {}
        }

    # ==========================================
    # STATE MANAGEMENT
    # ==========================================

    def _save_state(self):
        logger.info("Saving system state...")
        state = {
            'version': '2.1.0',
            'saved_at': datetime.now().isoformat(),
            'engine_stats': self._stats,
            'memory': self.memory.save_state() if self.memory else {},
            'trainer': self.trainer.save_state() if self.trainer else {},
            'scheduler': self.scheduler.save_state() if self.scheduler else {},
            'feedback': self.feedback.save_state() if self.feedback else {},
            'patterns': self.pattern_learner.save_state() if self.pattern_learner else {},
        }
        if self.breakthrough._initialized:
            state['breakthrough'] = self.breakthrough.save_state()

        self.persistence.save_state(state)
        self.persistence.create_backup("auto")
        logger.info("State saved ✅")

    def _restore_state(self):
        state = self.persistence.load_state()
        if not state:
            logger.info("No previous state found")
            return

        try:
            saved = state.get('engine_stats', {})
            for k in ('queries_processed', 'errors'):
                if k in saved:
                    self._stats[k] = saved[k]

            if self.memory and 'memory' in state:
                self.memory.load_state(state['memory'])
            if self.trainer and 'trainer' in state:
                self.trainer.load_state(state['trainer'])
            if self.scheduler and 'scheduler' in state:
                self.scheduler.load_state(state['scheduler'])
            if self.feedback and 'feedback' in state:
                self.feedback.load_state(state['feedback'])
            if self.pattern_learner and 'patterns' in state:
                self.pattern_learner.load_state(state['patterns'])
            if self.breakthrough._initialized and 'breakthrough' in state:
                self.breakthrough.load_state(state['breakthrough'])

            logger.info("State restored ✅")
        except Exception as e:
            logger.error(f"State restore error: {e}")

    def __repr__(self):
        if not self._initialized:
            return "<NexusEngine v2.1: NOT INITIALIZED>"
        stats = self.knowledge_graph.graph.get_stats() if self.knowledge_graph else {}
        return (
            f"<NexusEngine v2.1: {stats.get('total_nodes', 0)} concepts, "
            f"{stats.get('total_edges', 0)} facts, "
            f"breakthrough={'ON' if self.breakthrough._initialized else 'OFF'}>"
        )