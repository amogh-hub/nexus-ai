"""
NEXUS AI - Core Reasoner
==========================
The high-level reasoning coordinator that sits between the engine
and the low-level reasoning modules (logic_engine, inference,
problem_solver, proof, analogy).

This module was originally planned to be merged into engine.py,
but is implemented here as a proper standalone coordinator so that:
  - engine.py stays focused on request routing and response assembly
  - All reasoning orchestration logic lives in one testable place
  - Other modules can import Reasoner without importing the whole engine

Query types handled:
  - "Why is X true?" → deductive proof chain
  - "What causes X?" → causal inference
  - "How are X and Y related?" → connection finding
  - "Is X a Y?" → classification reasoning
  - "What would happen if X?" → hypothetical reasoning
  - "X is like Y how?" → analogical reasoning
  - "Solve: [problem]" → problem solving
"""

import time
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field

from reasoning.logic_engine import LogicEngine
from reasoning.inference import InferenceEngine
from reasoning.problem_solver import ProblemSolver
from reasoning.proof import ProofGenerator
from reasoning.analogy import AnalogyEngine

from utils.logger import get_logger
from utils.config_loader import get_config

logger = get_logger("reasoner")


# ==========================================
# DATA STRUCTURES
# ==========================================

@dataclass
class ReasoningRequest:
    """A structured reasoning request."""
    query: str
    reasoning_type: str          # 'deductive', 'inductive', 'abductive', 'analogical', 'causal', 'problem_solving'
    subject: str = ""
    target: str = ""
    context: Dict = field(default_factory=dict)
    max_depth: int = 8
    timeout_seconds: float = 30.0


@dataclass
class ReasoningResponse:
    """The result of a reasoning operation."""
    query: str
    reasoning_type: str
    conclusion: str
    confidence: float
    steps: List[str] = field(default_factory=list)
    evidence: List[Dict] = field(default_factory=list)
    proof: Optional[str] = None
    alternatives: List[str] = field(default_factory=list)
    knowledge_gaps: List[str] = field(default_factory=list)
    elapsed_ms: float = 0.0
    success: bool = True
    error: str = ""


# ==========================================
# CORE REASONER
# ==========================================

class Reasoner:
    """
    High-level reasoning coordinator for NEXUS AI.

    Routes reasoning requests to the appropriate specialized engine
    and assembles a unified response.

    Used by: core/engine.py
    """

    REASONING_TYPES = {
        'deductive', 'inductive', 'abductive',
        'analogical', 'causal', 'problem_solving',
        'classification', 'hypothetical',
    }

    def __init__(self, knowledge_graph=None):
        """
        Initialize the Reasoner with all sub-engines.

        Args:
            knowledge_graph: NEXUS KnowledgeGraph instance.
        """
        self.kg = knowledge_graph
        self.config = get_config()
        self._initialized = False

        # Sub-engines (lazy initialized)
        self._logic_engine: Optional[LogicEngine] = None
        self._inference_engine: Optional[InferenceEngine] = None
        self._problem_solver: Optional[ProblemSolver] = None
        self._proof_generator: Optional[ProofGenerator] = None
        self._analogy_engine: Optional[AnalogyEngine] = None

        self._stats = {
            'requests_processed': 0,
            'successful': 0,
            'failed': 0,
            'avg_confidence': 0.0,
            'avg_time_ms': 0.0,
            'by_type': {t: 0 for t in self.REASONING_TYPES},
        }

    def initialize(self, knowledge_graph=None) -> bool:
        """
        Initialize all sub-engines.

        Args:
            knowledge_graph: Override the KG set in __init__.

        Returns:
            True if successful.

        Used by: core/engine.py
        """
        if knowledge_graph:
            self.kg = knowledge_graph

        try:
            logger.info("Initializing Reasoner sub-engines...")

            self._logic_engine = LogicEngine(self.kg)
            self._inference_engine = InferenceEngine(
                self.kg, self._logic_engine
            )
            self._problem_solver = ProblemSolver(
                self.kg, self._logic_engine, self._inference_engine
            )
            self._proof_generator = ProofGenerator()
            self._analogy_engine = AnalogyEngine(self.kg)

            self._initialized = True
            logger.info("Reasoner initialized — all sub-engines ready")
            return True

        except Exception as e:
            logger.error(f"Reasoner initialization failed: {e}")
            return False

    # ==========================================
    # PRIMARY INTERFACE
    # ==========================================

    def reason(self, request: ReasoningRequest) -> ReasoningResponse:
        """
        Main entry point. Route a reasoning request to the
        appropriate engine and return a unified response.

        Used by: core/engine.py
        """
        start = time.time()
        self._ensure_initialized()
        self._stats['requests_processed'] += 1
        self._stats['by_type'][request.reasoning_type] = (
            self._stats['by_type'].get(request.reasoning_type, 0) + 1
        )

        try:
            response = self._dispatch(request)
            self._stats['successful'] += 1

            # Update rolling averages
            n = self._stats['successful']
            prev_conf = self._stats['avg_confidence']
            self._stats['avg_confidence'] = (
                prev_conf + (response.confidence - prev_conf) / n
            )
            elapsed = (time.time() - start) * 1000
            prev_time = self._stats['avg_time_ms']
            self._stats['avg_time_ms'] = (
                prev_time + (elapsed - prev_time) / n
            )
            response.elapsed_ms = elapsed

            logger.reasoning(
                f"[{request.reasoning_type}] '{request.query[:60]}' → "
                f"confidence={response.confidence:.2f} in {elapsed:.0f}ms"
            )
            return response

        except Exception as e:
            self._stats['failed'] += 1
            elapsed = (time.time() - start) * 1000
            logger.error(f"Reasoning failed for '{request.query}': {e}")
            return ReasoningResponse(
                query=request.query,
                reasoning_type=request.reasoning_type,
                conclusion=f"Reasoning failed: {str(e)}",
                confidence=0.0,
                success=False,
                error=str(e),
                elapsed_ms=elapsed,
            )

    def quick_reason(self, query: str, subject: str = "",
                      target: str = "") -> ReasoningResponse:
        """
        Convenience method: auto-detect reasoning type and reason.

        Used by: core/engine.py (for queries that need reasoning)
        """
        r_type = self._detect_reasoning_type(query, subject, target)
        return self.reason(ReasoningRequest(
            query=query,
            reasoning_type=r_type,
            subject=subject,
            target=target,
        ))

    # ==========================================
    # DISPATCH
    # ==========================================

    def _dispatch(self, request: ReasoningRequest) -> ReasoningResponse:
        """Route to the appropriate sub-engine."""
        r_type = request.reasoning_type

        if r_type == 'analogical':
            return self._handle_analogical(request)
        elif r_type == 'problem_solving':
            return self._handle_problem_solving(request)
        elif r_type == 'causal':
            return self._handle_causal(request)
        elif r_type == 'classification':
            return self._handle_classification(request)
        elif r_type == 'hypothetical':
            return self._handle_hypothetical(request)
        elif r_type in ('deductive', 'inductive', 'abductive'):
            return self._handle_logical(request)
        else:
            # Default: try inference
            return self._handle_logical(request)

    # ==========================================
    # HANDLERS
    # ==========================================

    def _handle_analogical(self, request: ReasoningRequest) -> ReasoningResponse:
        """Handle analogical reasoning requests."""
        self._ensure_initialized()

        subject = request.subject or request.query
        target = request.target

        if target:
            # Evaluate specific analogy
            result = self._analogy_engine.evaluate_analogy(subject, target)
            return ReasoningResponse(
                query=request.query,
                reasoning_type='analogical',
                conclusion=result.natural_language,
                confidence=result.confidence,
                steps=result.reasoning_steps,
                evidence=[{'type': 'analogy', 'score': result.confidence}],
                proof="\n".join(result.reasoning_steps),
                alternatives=result.examples,
                success=result.confidence >= 0.3,
            )
        else:
            # Find analogies for the subject
            results = self._analogy_engine.find_analogies(subject, limit=3)
            if not results:
                return ReasoningResponse(
                    query=request.query,
                    reasoning_type='analogical',
                    conclusion=f"No strong analogies found for '{subject}'.",
                    confidence=0.0,
                    success=False,
                )
            best = results[0]
            alternatives = [r.natural_language for r in results[1:]]
            return ReasoningResponse(
                query=request.query,
                reasoning_type='analogical',
                conclusion=best.natural_language,
                confidence=best.confidence,
                steps=best.reasoning_steps,
                alternatives=alternatives,
                success=True,
            )

    def _handle_problem_solving(self, request: ReasoningRequest) -> ReasoningResponse:
        """Handle problem-solving requests."""
        self._ensure_initialized()
        try:
            # solve() returns a Solution object with .final_answer, .solved, .sub_problems
            solution = self._problem_solver.solve(request.query)

            steps = []
            if hasattr(solution, 'sub_problems'):
                for sp in solution.sub_problems:
                    desc = getattr(sp, 'description', str(sp))
                    steps.append(desc)

            answer = getattr(solution, 'final_answer', '') or 'No solution found.'
            solved = getattr(solution, 'solved', False)
            confidence = 0.8 if solved else 0.3

            return ReasoningResponse(
                query=request.query,
                reasoning_type='problem_solving',
                conclusion=answer,
                confidence=confidence,
                steps=steps,
                evidence=[],
                success=solved,
            )
        except Exception as e:
            return ReasoningResponse(
                query=request.query,
                reasoning_type='problem_solving',
                conclusion=f"Could not solve: {e}",
                confidence=0.0,
                success=False,
                error=str(e),
            )

    def _handle_causal(self, request: ReasoningRequest) -> ReasoningResponse:
        """Handle causal reasoning (what causes X? what does X cause?)."""
        self._ensure_initialized()
        subject = request.subject or request.query
        steps = []
        evidence = []
        conclusion = ""
        confidence = 0.0

        if self.kg:
            # Forward: what does subject cause?
            causes_results = self.kg.query(
                subject=subject, relation='causes'
            ) + self.kg.query(subject=subject, relation='leads_to')

            # Backward: what causes subject?
            caused_by_results = self.kg.query(
                relation='causes', obj=subject
            ) + self.kg.query(relation='caused_by', obj=subject)

            if causes_results:
                effects = [r.get('object', '') for r in causes_results]
                conclusion = (
                    f"'{subject}' causes/leads to: "
                    + ", ".join(effects[:5])
                )
                confidence = max(
                    r.get('confidence', 0.5) for r in causes_results
                )
                steps.append(
                    f"Found {len(causes_results)} effect(s) of '{subject}'"
                )
                evidence.extend(causes_results[:5])

            if caused_by_results:
                causes = [r.get('subject', '') for r in caused_by_results]
                if conclusion:
                    conclusion += f". It is caused by: {', '.join(causes[:3])}"
                else:
                    conclusion = (
                        f"'{subject}' is caused by: "
                        + ", ".join(causes[:5])
                    )
                confidence = max(
                    confidence,
                    max(r.get('confidence', 0.5) for r in caused_by_results)
                )
                steps.append(
                    f"Found {len(caused_by_results)} cause(s) of '{subject}'"
                )

        if not conclusion:
            conclusion = f"No causal relationships found for '{subject}'."
            steps.append("No causal chains in knowledge graph.")

        return ReasoningResponse(
            query=request.query,
            reasoning_type='causal',
            conclusion=conclusion,
            confidence=confidence,
            steps=steps,
            evidence=evidence,
            success=bool(evidence),
        )

    def _handle_classification(self, request: ReasoningRequest) -> ReasoningResponse:
        """Handle classification: is X a type of Y?"""
        self._ensure_initialized()
        subject = request.subject or request.query
        steps = [f"Checking if '{subject}' is classifiable..."]
        conclusion = ""
        confidence = 0.0
        evidence = []

        if self.kg:
            # Check is_a chain
            is_a_results = self.kg.query(subject=subject, relation='is_a')
            subclass_results = self.kg.query(
                subject=subject, relation='subclass_of'
            )
            all_results = is_a_results + subclass_results

            if all_results:
                classes = [r.get('object', '') for r in all_results]
                conclusion = (
                    f"'{subject}' is a type of: "
                    + ", ".join(classes[:5])
                )
                confidence = max(
                    r.get('confidence', 0.5) for r in all_results
                )
                steps.append(f"Found {len(all_results)} classification(s)")
                evidence.extend(all_results[:5])

                # Also check parent chain via is_a / subclass_of relations
                try:
                    parent_chain = []
                    current = subject
                    for _ in range(3):
                        parents = self.kg.query(subject=current, relation='is_a')
                        if not parents:
                            break
                        parent_label = parents[0].get('object', '')
                        if not parent_label or parent_label == current:
                            break
                        parent_chain.append(parent_label)
                        current = parent_label
                    if parent_chain:
                        steps.append("Hierarchy: " + subject + " → " + " → ".join(parent_chain))
                except Exception:
                    pass

        if not conclusion:
            conclusion = (
                f"No classification found for '{subject}' in the knowledge base."
            )

        return ReasoningResponse(
            query=request.query,
            reasoning_type='classification',
            conclusion=conclusion,
            confidence=confidence,
            steps=steps,
            evidence=evidence,
            success=bool(evidence),
        )

    def _handle_hypothetical(self, request: ReasoningRequest) -> ReasoningResponse:
        """Handle hypothetical reasoning: what if X?"""
        self._ensure_initialized()
        subject = request.subject or request.query
        steps = [f"Analyzing hypothetical: '{request.query}'"]
        evidence = []
        conclusions = []
        confidence = 0.5

        if self.kg:
            # Get causal chain from subject
            effects = self.kg.query(subject=subject, relation='causes')
            effects += self.kg.query(subject=subject, relation='leads_to')
            effects += self.kg.query(subject=subject, relation='enables')

            if effects:
                for e in effects[:5]:
                    obj = e.get('object', '')
                    rel = e.get('relation', 'causes').replace('_', ' ')
                    conclusions.append(f"→ {obj} (via '{rel}')")
                    evidence.append(e)

                confidence = sum(
                    e.get('confidence', 0.5) for e in effects[:5]
                ) / len(effects[:5])
                steps.append(
                    f"Found {len(effects)} downstream effect(s)"
                )
            else:
                steps.append("No causal chains found in knowledge base.")
                conclusions.append(
                    "Insufficient knowledge to reason about this hypothetical."
                )
                confidence = 0.2

        conclusion = (
            f"If '{subject}' occurs/is true:\n"
            + "\n".join(conclusions)
            if conclusions else
            f"Cannot determine consequences of '{subject}'."
        )

        return ReasoningResponse(
            query=request.query,
            reasoning_type='hypothetical',
            conclusion=conclusion,
            confidence=confidence,
            steps=steps,
            evidence=evidence,
            success=bool(evidence),
        )

    def _handle_logical(self, request: ReasoningRequest) -> ReasoningResponse:
        """Handle deductive / inductive / abductive reasoning via InferenceEngine."""
        self._ensure_initialized()
        subject = request.subject or request.query
        target = request.target
        steps = []
        evidence = []

        try:
            if target and self.kg:
                # Find connection between subject and target
                connection = self.kg.find_connection(
                    subject, target, max_depth=request.max_depth
                )
                if connection and connection.get('connected'):
                    path = connection.get('path', [])
                    steps = [
                        f"Step {i+1}: {node.get('label', '')} "
                        f"({node.get('relation', '')})"
                        for i, node in enumerate(path)
                    ]
                    conclusion = (
                        f"'{subject}' connects to '{target}' via "
                        f"{connection['path_length']} step(s):\n"
                        + connection.get('explanation', '')
                    )
                    confidence = max(
                        0.3,
                        1.0 - connection['path_length'] * 0.1
                    )
                else:
                    conclusion = (
                        f"No logical connection found between "
                        f"'{subject}' and '{target}'."
                    )
                    confidence = 0.0
            else:
                # Try inference engine - use infer() which returns a ReasoningResult
                infer_result = self._inference_engine.infer(
                    subject=subject,
                    relation=None,
                    obj=target or None,
                )
                if infer_result and getattr(infer_result, 'confidence', 0) > 0.1:
                    steps_raw = getattr(infer_result, 'steps', [])
                    steps = []
                    for s in steps_raw:
                        if hasattr(s, 'explanation'):
                            steps.append(s.explanation)
                        elif hasattr(s, 'conclusion'):
                            conc = s.conclusion
                            steps.append(
                                conc.to_natural() if hasattr(conc, 'to_natural')
                                else str(conc)
                            )
                        else:
                            steps.append(str(s))

                    conclusion_obj = getattr(infer_result, 'conclusion', None)
                    conclusion = (
                        conclusion_obj.to_natural()
                        if hasattr(conclusion_obj, 'to_natural')
                        else str(conclusion_obj) if conclusion_obj
                        else f"Inference complete for '{subject}'"
                    )
                    confidence = getattr(infer_result, 'confidence', 0.5)
                else:
                    conclusion = None
                    confidence = 0.0
                    steps = []

                if not conclusion:
                    # Fallback: knowledge lookup
                    if self.kg:
                        knowledge = self.kg.get_knowledge(subject)
                        if knowledge.get('found'):
                            facts = knowledge.get('facts_about', [])
                            conclusion = (
                                f"Known facts about '{subject}': "
                                + "; ".join(
                                    f"{f['relation'].replace('_',' ')} "
                                    f"{f['target']}"
                                    for f in facts[:5]
                                )
                            )
                            confidence = 0.7
                            evidence = facts[:5]
                        else:
                            conclusion = (
                                f"'{subject}' is not in the knowledge base."
                            )
                            confidence = 0.0
                    else:
                        conclusion = "Knowledge graph unavailable."
                        confidence = 0.0

        except Exception as e:
            logger.warning(f"Logical reasoning error: {e}")
            conclusion = f"Reasoning incomplete: {e}"
            confidence = 0.0

        return ReasoningResponse(
            query=request.query,
            reasoning_type=request.reasoning_type,
            conclusion=conclusion,
            confidence=confidence,
            steps=steps,
            evidence=evidence,
            success=confidence > 0.1,
        )

    # ==========================================
    # REASONING TYPE DETECTION
    # ==========================================

    def _detect_reasoning_type(self, query: str, subject: str,
                                 target: str) -> str:
        """Auto-detect the best reasoning type from the query."""
        q = query.lower()

        if any(w in q for w in ['like', 'similar to', 'analogous', 'compare']):
            return 'analogical'
        if any(w in q for w in ['solve', 'how do i', 'how to', 'calculate', 'find']):
            return 'problem_solving'
        if any(w in q for w in ['cause', 'why', 'because', 'reason for', 'leads to']):
            return 'causal'
        if any(w in q for w in ['is a', 'type of', 'kind of', 'category', 'classify']):
            return 'classification'
        if any(w in q for w in ['what if', 'suppose', 'hypothetically', 'would happen']):
            return 'hypothetical'
        if any(w in q for w in ['therefore', 'prove', 'deduce', 'conclude']):
            return 'deductive'
        if target:
            return 'deductive'

        return 'inductive'

    # ==========================================
    # UTILITY
    # ==========================================

    def _ensure_initialized(self):
        """Lazy initialize if not yet done."""
        if not self._initialized:
            self.initialize(self.kg)

    def get_stats(self) -> Dict:
        """
        Return reasoning statistics.

        Used by: core/engine.py, ui/app.py
        """
        return self._stats.copy()

    def get_available_types(self) -> List[str]:
        """Return supported reasoning types."""
        return sorted(self.REASONING_TYPES)

    def __repr__(self):
        return (
            f"<Reasoner: {self._stats['requests_processed']} requests, "
            f"avg_confidence={self._stats['avg_confidence']:.2f}>"
        )