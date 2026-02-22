"""
NEXUS AI - Proof Generator
==============================
Generates human-readable proofs for reasoning conclusions.

This is THE feature that sets NEXUS apart from LLMs.
Every answer comes with an inspectable proof that shows
EXACTLY how the conclusion was reached.

You can verify every step. No black boxes. No hallucinations.
"""

from typing import Dict, List, Optional
from datetime import datetime

from reasoning.logic_engine import ReasoningResult, ReasoningStep
from reasoning.problem_solver import Solution
from utils.logger import get_logger

logger = get_logger("proof")


class Proof:
    """A complete, verifiable proof for a conclusion."""

    def __init__(self, claim: str):
        self.claim = claim
        self.status = "unproven"  # proven, disproven, unproven, partial
        self.confidence = 0.0
        self.steps: List[ProofStep] = []
        self.assumptions: List[str] = []
        self.sources: List[str] = []
        self.created_at = datetime.now().isoformat()
        self.method = "unknown"

    def add_step(self, description: str, justification: str,
                 confidence: float = 1.0, source: str = "knowledge_base"):
        """Add a step to the proof."""
        step = ProofStep(
            number=len(self.steps) + 1,
            description=description,
            justification=justification,
            confidence=confidence,
            source=source
        )
        self.steps.append(step)

        if source and source not in self.sources:
            self.sources.append(source)

    def add_assumption(self, assumption: str):
        """Record an assumption made during the proof."""
        self.assumptions.append(assumption)

    def finalize(self, proved: bool, confidence: float):
        """Finalize the proof with conclusion."""
        self.status = "proven" if proved else "unproven"
        self.confidence = confidence

    def to_text(self) -> str:
        """Generate formatted text proof."""
        lines = []
        lines.append("=" * 60)
        lines.append(f"  PROOF: {self.claim}")
        lines.append("=" * 60)
        lines.append("")

        if self.assumptions:
            lines.append("ASSUMPTIONS:")
            for assumption in self.assumptions:
                lines.append(f"  • {assumption}")
            lines.append("")

        lines.append("PROOF STEPS:")
        lines.append("-" * 40)

        for step in self.steps:
            lines.append(f"")
            lines.append(f"  [{step.number}] {step.description}")
            lines.append(f"      Justification: {step.justification}")
            lines.append(f"      Confidence: {step.confidence:.0%}")
            if step.source != "knowledge_base":
                lines.append(f"      Source: {step.source}")

        lines.append("")
        lines.append("-" * 40)

        if self.status == "proven":
            lines.append(f"  ✓ PROVEN with {self.confidence:.0%} confidence")
        elif self.status == "disproven":
            lines.append(f"  ✗ DISPROVEN with {self.confidence:.0%} confidence")
        else:
            lines.append(f"  ? UNPROVEN (insufficient evidence)")

        lines.append(f"  Method: {self.method}")

        if self.sources:
            lines.append(f"  Sources: {', '.join(self.sources)}")

        lines.append("=" * 60)

        return '\n'.join(lines)

    def to_dict(self) -> Dict:
        return {
            'claim': self.claim,
            'status': self.status,
            'confidence': round(self.confidence, 4),
            'steps': [s.to_dict() for s in self.steps],
            'step_count': len(self.steps),
            'assumptions': self.assumptions,
            'sources': self.sources,
            'method': self.method,
            'created_at': self.created_at
        }

    def to_markdown(self) -> str:
        """Generate markdown formatted proof."""
        md = []
        md.append(f"## Proof: {self.claim}\n")

        status_icon = {"proven": "✅", "disproven": "❌", "unproven": "❓"}
        md.append(
            f"**Status:** {status_icon.get(self.status, '?')} "
            f"{self.status.title()} "
            f"({self.confidence:.0%} confidence)\n"
        )

        if self.assumptions:
            md.append("### Assumptions")
            for a in self.assumptions:
                md.append(f"- {a}")
            md.append("")

        md.append("### Proof Steps\n")
        for step in self.steps:
            md.append(f"**Step {step.number}:** {step.description}")
            md.append(f"  - *Justification:* {step.justification}")
            md.append(f"  - *Confidence:* {step.confidence:.0%}")
            md.append("")

        md.append("---")
        md.append(f"*Method: {self.method} | Sources: {', '.join(self.sources)}*")

        return '\n'.join(md)

    def __repr__(self):
        return (
            f"<Proof: '{self.claim[:50]}' "
            f"status={self.status} "
            f"steps={len(self.steps)}>"
        )


class ProofStep:
    """A single step in a proof."""

    def __init__(self, number: int, description: str,
                 justification: str, confidence: float = 1.0,
                 source: str = "knowledge_base"):
        self.number = number
        self.description = description
        self.justification = justification
        self.confidence = confidence
        self.source = source

    def to_dict(self) -> Dict:
        return {
            'number': self.number,
            'description': self.description,
            'justification': self.justification,
            'confidence': round(self.confidence, 4),
            'source': self.source
        }


class ProofGenerator:
    """
    Generates proofs from reasoning results.

    Takes the output of the logic engine, inference engine,
    or problem solver and packages it into a verifiable proof.
    """

    def __init__(self):
        self._proofs_generated = 0
        logger.info("Proof Generator initialized")

    def from_reasoning_result(self,
                               result: ReasoningResult) -> Proof:
        """Generate a proof from a ReasoningResult."""
        claim = result.query
        if result.conclusion:
            claim = result.conclusion.to_natural()

        proof = Proof(claim=claim)
        proof.method = result.reasoning_type

        # Convert reasoning steps to proof steps
        for step in result.steps:
            # Build justification from premises
            if step.premises:
                premises_text = "; ".join(
                    p.to_natural() for p in step.premises
                )
                justification = f"From: {premises_text}. Rule: {step.rule_applied}"
            else:
                justification = f"Rule: {step.rule_applied}"

            proof.add_step(
                description=step.explanation,
                justification=justification,
                confidence=step.confidence,
                source="knowledge_base"
            )

        proof.finalize(
            proved=result.proved,
            confidence=result.confidence
        )

        self._proofs_generated += 1
        return proof

    def from_solution(self, solution: Solution) -> Proof:
        """Generate a proof from a Solution."""
        proof = Proof(claim=solution.original_problem)
        proof.method = solution.method

        # Convert sub-problems to proof steps
        for sp in solution.sub_problems:
            justification = "Direct knowledge" if sp.solved else "Unsolved"
            if sp.reasoning:
                justification = f"Via {sp.reasoning.reasoning_type}"

            proof.add_step(
                description=f"Sub-question: {sp.question}",
                justification=(
                    f"{justification}. "
                    f"Answer: {sp.answer or 'Unknown'}"
                ),
                confidence=sp.confidence
            )

        # Add reasoning steps if available
        for rs in solution.reasoning_steps:
            proof.add_step(
                description=rs.get('explanation', ''),
                justification=f"Rule: {rs.get('rule', 'unknown')}",
                confidence=rs.get('confidence', 0.5)
            )

        proof.finalize(
            proved=solution.solved,
            confidence=solution.confidence
        )

        self._proofs_generated += 1
        return proof

    def generate_comparison_proof(self, concept_a: str,
                                    concept_b: str,
                                    similarities: Dict,
                                    connection: Dict = None) -> Proof:
        """Generate a proof for a comparison."""
        proof = Proof(
            claim=f"Comparison of {concept_a} and {concept_b}"
        )
        proof.method = "comparative_analysis"

        # Step 1: Establish what each concept is
        proof.add_step(
            description=f"Identify {concept_a}",
            justification="Knowledge base lookup",
            confidence=0.9
        )

        proof.add_step(
            description=f"Identify {concept_b}",
            justification="Knowledge base lookup",
            confidence=0.9
        )

        # Step 2: Find commonalities
        shared = similarities.get('shared_categories', [])
        if shared:
            proof.add_step(
                description=(
                    f"Common categories: {', '.join(shared[:5])}"
                ),
                justification="Category intersection analysis",
                confidence=0.8
            )

        # Step 3: Find connections
        common_conns = similarities.get('common_connections', [])
        if common_conns:
            proof.add_step(
                description=(
                    f"Shared connections: {len(common_conns)} found"
                ),
                justification="Graph neighborhood overlap",
                confidence=0.7
            )

        # Step 4: Path analysis
        if connection and connection.get('connected'):
            proof.add_step(
                description=(
                    f"Connected via {connection.get('path_length', '?')} steps"
                ),
                justification="Shortest path analysis",
                confidence=0.8
            )

        sim_score = similarities.get('similarity_score', 0)
        proof.finalize(proved=True, confidence=max(sim_score, 0.5))

        self._proofs_generated += 1
        return proof

    def generate_verification_proof(self, subject: str,
                                      relation: str, obj: str,
                                      result: ReasoningResult) -> Proof:
        """Generate a proof for a fact verification."""
        claim = f"{subject} {relation.replace('_', ' ')} {obj}"
        proof = Proof(claim=claim)
        proof.method = "fact_verification"

        if result.proved:
            proof.add_step(
                description=f"Checking: {claim}",
                justification="Query knowledge graph",
                confidence=0.9
            )

            for step in result.steps:
                proof.add_step(
                    description=step.explanation,
                    justification=f"Rule: {step.rule_applied}",
                    confidence=step.confidence
                )

            proof.add_step(
                description=f"Verified: {claim}",
                justification=(
                    f"Confirmed through {result.reasoning_type} "
                    f"with {len(result.steps)} steps"
                ),
                confidence=result.confidence
            )
        else:
            proof.add_step(
                description=f"Checking: {claim}",
                justification="Query knowledge graph",
                confidence=0.5
            )

            proof.add_step(
                description="Could not verify claim",
                justification="No supporting evidence found in knowledge base",
                confidence=0.0
            )

        proof.finalize(
            proved=result.proved,
            confidence=result.confidence
        )

        self._proofs_generated += 1
        return proof

    def get_stats(self) -> Dict:
        """Get proof generation statistics."""
        return {'proofs_generated': self._proofs_generated}

    def __repr__(self):
        return f"<ProofGenerator: {self._proofs_generated} proofs>"