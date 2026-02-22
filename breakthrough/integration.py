"""
NEXUS AI - Breakthrough Integration Layer
============================================
Integrates all breakthrough modules into the NEXUS engine.

This is the GLUE that connects:
- Grounded Generation
- Self-Awareness
- Multi-Hop Reasoning
- Self-Testing
- Hypothesis Engine
- Confidence Calibration
- Local LLM

Into the main NEXUS engine pipeline.
"""

import time
from typing import Dict, Optional

from breakthrough.grounded_generator import GroundedGenerator
from breakthrough.self_awareness import SelfAwareness
from breakthrough.multi_hop_reasoner import MultiHopReasoner
from breakthrough.self_tester import SelfTester
from breakthrough.hypothesis_engine import HypothesisEngine
from breakthrough.confidence_calibrator import ConfidenceCalibrator
from models.local_llm import LocalLLM
from models.sentence_encoder import SentenceEncoder

from utils.logger import get_logger

logger = get_logger("integration")


class BreakthroughLayer:
    """
    The breakthrough layer that sits on top of the base NEXUS engine.

    Enhances every response with:
    1. Grounded verification of all claims
    2. Self-awareness about reliability
    3. Multi-hop verified reasoning
    4. Calibrated confidence scores
    5. Optional LLM-powered fluent generation
    """

    def __init__(self):
        # Components (initialized when engine connects)
        self.grounded_gen = None
        self.self_awareness = None
        self.multi_hop = None
        self.self_tester = None
        self.hypothesis_engine = None
        self.calibrator = ConfidenceCalibrator()
        self.local_llm = None
        self.sentence_encoder = None

        self._initialized = False
        self._stats = {
            'enhanced_responses': 0,
            'grounding_applied': 0,
            'reliability_checks': 0,
            'multi_hop_chains': 0,
            'llm_generations': 0
        }

        logger.info("Breakthrough Layer created")

    def initialize(self, knowledge_graph, logic_engine=None,
                    response_generator=None):
        """Initialize all breakthrough components."""
        start_time = time.time()

        logger.info("Initializing Breakthrough Layer...")

        # Grounded Generation
        self.grounded_gen = GroundedGenerator(
            knowledge_graph=knowledge_graph,
            logic_engine=logic_engine,
            response_generator=response_generator
        )

        # Self-Awareness
        self.self_awareness = SelfAwareness(knowledge_graph)

        # Multi-Hop Reasoner
        self.multi_hop = MultiHopReasoner(knowledge_graph, logic_engine)

        # Self-Tester
        self.self_tester = SelfTester(knowledge_graph, logic_engine)

        # Hypothesis Engine
        self.hypothesis_engine = HypothesisEngine(knowledge_graph)

        # Local LLM (optional)
        try:
            self.local_llm = LocalLLM()
        except Exception as e:
            logger.info(f"Local LLM not available: {e}")
            self.local_llm = None

        # Sentence Encoder (optional)
        try:
            self.sentence_encoder = SentenceEncoder()
        except Exception as e:
            logger.info(f"Sentence encoder not available: {e}")
            self.sentence_encoder = None

        self._initialized = True

        elapsed = (time.time() - start_time) * 1000
        logger.info(
            f"Breakthrough Layer initialized in {elapsed:.0f}ms "
            f"(LLM: {'✅' if self.local_llm and self.local_llm.is_loaded else '❌'}, "
            f"Encoder: {'✅' if self.sentence_encoder and self.sentence_encoder.is_loaded else '❌'})"
        )

    # ==========================================
    # RESPONSE ENHANCEMENT
    # ==========================================

    def enhance_response(self, base_result: Dict,
                          query: str = "",
                          parsed_query: Dict = None) -> Dict:
        """
        Enhance a base NEXUS response with breakthrough features.

        Takes the raw response from the base engine and:
        1. Generates fluent text via LLM (if available)
        2. Grounds every claim in verified knowledge
        3. Checks reliability for the topic
        4. Calibrates confidence score
        5. Adds trust indicators
        """
        if not self._initialized:
            return base_result

        self._stats['enhanced_responses'] += 1
        start_time = time.time()

        enhanced = base_result.copy()

        # Step 1: Check reliability on the topic
        topic = parsed_query.get('subject') if parsed_query else None
        if topic and self.self_awareness:
            reliability = self.self_awareness.can_i_answer(topic)
            enhanced['reliability'] = reliability
            self._stats['reliability_checks'] += 1

            # If we can't reliably answer, flag it
            if not reliability.get('can_answer'):
                enhanced['reliability_warning'] = reliability.get('reason', '')

        # Step 2: Try LLM generation for more fluent response (formatter only — facts from graph)
        if (self.local_llm and self.local_llm.is_loaded and
                base_result.get('type') in ('knowledge_bundle', 'factual', 'definition')):
            knowledge = base_result.get('knowledge', {})
            if knowledge.get('found'):
                llm_response = self.local_llm.generate_grounded_response(
                    knowledge, query
                )
                if llm_response:
                    enhanced['llm_response'] = llm_response
                    enhanced['response'] = llm_response  # Use as display; grounding still verifies
                    self._stats['llm_generations'] += 1

        # Step 3: Ground the response
        response_text = enhanced.get('response', '')
        if response_text and self.grounded_gen:
            grounded = self.grounded_gen.ground_response(
                response_text, base_result
            )
            enhanced['grounding'] = grounded.to_dict()
            enhanced['trust_score'] = grounded.trust_score
            enhanced['trust_label'] = grounded.get_trust_label()
            enhanced['trust_icon'] = grounded.get_trust_icon()
            enhanced['verified_claims'] = grounded.verified_claims
            enhanced['total_claims'] = grounded.total_claims

            if grounded.caveats:
                enhanced['caveats'] = grounded.caveats

            if grounded.knowledge_gaps:
                enhanced['knowledge_gaps'] = grounded.knowledge_gaps

            self._stats['grounding_applied'] += 1

        # Step 4: Calibrate confidence
        raw_confidence = enhanced.get('confidence', 0.5)
        calibrated = self.calibrator.adjust_confidence(raw_confidence)
        enhanced['raw_confidence'] = raw_confidence
        enhanced['calibrated_confidence'] = calibrated
        enhanced['confidence'] = calibrated

        # Step 5: Add timing
        enhancement_time = (time.time() - start_time) * 1000
        enhanced['enhancement_time_ms'] = round(enhancement_time, 2)

        return enhanced

    def enhance_reasoning(self, subject: str, obj: str,
                           question: str = "") -> Dict:
        """
        Enhance reasoning with multi-hop verified chains.
        """
        if not self.multi_hop:
            return {'error': 'Multi-hop reasoner not initialized'}

        self._stats['multi_hop_chains'] += 1

        chain_result = self.multi_hop.reason_chain(
            subject, obj, question
        )

        return {
            'chain': chain_result.to_dict(),
            'explanation': chain_result.to_explanation(),
            'verified': chain_result.chain_verified,
            'confidence': chain_result.chain_confidence,
            'gaps': chain_result.knowledge_gaps,
            'alternatives': len(chain_result.alternative_chains)
        }

    # ==========================================
    # SELF-ASSESSMENT COMMANDS
    # ==========================================

    def get_self_assessment(self) -> str:
        """Get NEXUS's self-assessment."""
        if self.self_awareness:
            return self.self_awareness.how_am_i_doing()
        return "Self-awareness module not available."

    def get_reliability_report(self, topic: str) -> Dict:
        """Get reliability assessment for a topic."""
        if self.self_awareness:
            return self.self_awareness.assess_reliability(topic)
        return {'error': 'Self-awareness not available'}

    def get_knowledge_profile(self) -> Dict:
        """Get full knowledge profile."""
        if self.self_awareness:
            profile = self.self_awareness.generate_profile()
            return profile.to_dict()
        return {'error': 'Self-awareness not available'}

    def run_self_test(self, num_questions: int = 30) -> Dict:
        """Run self-test and return report."""
        if self.self_tester:
            report = self.self_tester.run_test(num_questions)
            return report.to_dict()
        return {'error': 'Self-tester not available'}

    def generate_hypotheses(self, limit: int = 10) -> Dict:
        """Generate hypotheses from knowledge patterns."""
        if self.hypothesis_engine:
            hypotheses = self.hypothesis_engine.generate_hypotheses(limit)
            tested = self.hypothesis_engine.test_all_hypotheses()
            return {
                'hypotheses': [h.to_dict() for h in tested],
                'supported': sum(1 for h in tested if h.status == 'supported'),
                'refuted': sum(1 for h in tested if h.status == 'refuted'),
                'refined': sum(1 for h in tested if h.status == 'refined')
            }
        return {'error': 'Hypothesis engine not available'}

    def get_calibration_report(self) -> Dict:
        """Get confidence calibration report."""
        return self.calibrator.calibrate()

    def record_outcome(self, confidence: float,
                        was_correct: bool, topic: str = ""):
        """Record a prediction outcome for calibration."""
        self.calibrator.record_prediction(confidence, was_correct, topic)
        if self.self_awareness:
            self.self_awareness.record_query_result(topic, was_correct)

    def what_should_i_learn(self, limit: int = 10) -> Dict:
        """Get learning recommendations."""
        recs = []
        if self.self_awareness:
            recs = self.self_awareness.what_should_i_learn(limit)
        return {'recommendations': recs}

    # ==========================================
    # STATE PERSISTENCE
    # ==========================================

    def save_state(self) -> Dict:
        """Save all breakthrough module states."""
        state = {
            'stats': self._stats.copy(),
            'calibrator': self.calibrator.save_state()
        }

        if self.self_awareness:
            state['self_awareness'] = self.self_awareness.save_state()

        if self.self_tester:
            state['self_tester'] = self.self_tester.save_state()

        if self.hypothesis_engine:
            state['hypotheses'] = self.hypothesis_engine.save_state()

        if self.multi_hop:
            state['multi_hop'] = self.multi_hop.save_state()

        return state

    def load_state(self, state: Dict):
        """Restore all breakthrough module states."""
        saved_stats = state.get('stats', {})
        for k, v in saved_stats.items():
            if k in self._stats:
                self._stats[k] = v

        if 'calibrator' in state:
            self.calibrator.load_state(state['calibrator'])

        if self.self_awareness and 'self_awareness' in state:
            self.self_awareness.load_state(state['self_awareness'])

        if self.self_tester and 'self_tester' in state:
            self.self_tester.load_state(state['self_tester'])

        if self.hypothesis_engine and 'hypotheses' in state:
            self.hypothesis_engine.load_state(state['hypotheses'])

        if self.multi_hop and 'multi_hop' in state:
            self.multi_hop.load_state(state['multi_hop'])

        logger.info("Breakthrough Layer state restored")

    # ==========================================
    # STATS
    # ==========================================

    def get_stats(self) -> Dict:
        """Get comprehensive breakthrough statistics."""
        stats = {
            'layer_stats': self._stats.copy(),
            'initialized': self._initialized,
            'calibration': self.calibrator.get_stats()
        }

        if self.grounded_gen:
            stats['grounding'] = self.grounded_gen.get_stats()

        if self.self_awareness:
            stats['self_awareness'] = self.self_awareness.get_stats()

        if self.multi_hop:
            stats['multi_hop'] = self.multi_hop.get_stats()

        if self.self_tester:
            stats['self_tester'] = self.self_tester.get_stats()

        if self.hypothesis_engine:
            stats['hypotheses'] = self.hypothesis_engine.get_stats()

        if self.local_llm:
            stats['local_llm'] = self.local_llm.get_stats()

        if self.sentence_encoder:
            stats['sentence_encoder'] = self.sentence_encoder.get_stats()

        return stats

    def __repr__(self):
        if not self._initialized:
            return "<BreakthroughLayer: NOT INITIALIZED>"
        return (
            f"<BreakthroughLayer: "
            f"{self._stats['enhanced_responses']} enhanced, "
            f"LLM={'✅' if self.local_llm and self.local_llm.is_loaded else '❌'}>"
        )