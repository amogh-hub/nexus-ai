"""
NEXUS AI - Inference Chain Builder
=====================================
Builds chains of inference to connect concepts
and derive new knowledge.

An inference chain is a sequence of logical steps
that connects a question to an answer through
known facts and rules.

Example:
Q: "Can penguins fly?"
Chain:
  1. Penguin is_a bird (known)
  2. Birds can fly (known - general rule)
  3. BUT penguin has_property flightless (known - exception)
  4. Exception overrides general rule
  5. CONCLUSION: Penguins cannot fly (confidence: 0.85)
"""

import time
from typing import List, Dict, Optional, Tuple, Set
from collections import deque, defaultdict
from dataclasses import dataclass

from reasoning.logic_engine import (
    LogicEngine, LogicalStatement, ReasoningResult, ReasoningStep
)
from utils.logger import get_logger

logger = get_logger("inference")


@dataclass
class InferenceNode:
    """A node in the inference chain."""
    concept: str
    relation_from_parent: str = ""
    depth: int = 0
    confidence: float = 1.0
    is_answer: bool = False


class InferenceChain:
    """
    Represents a complete chain of inference from question to answer.
    """

    def __init__(self):
        self.nodes: List[InferenceNode] = []
        self.statements: List[LogicalStatement] = []
        self.confidence: float = 0.0
        self.is_complete: bool = False
        self.reasoning_type: str = "unknown"

    def add_step(self, node: InferenceNode,
                 statement: LogicalStatement = None):
        """Add a step to the chain."""
        self.nodes.append(node)
        if statement:
            self.statements.append(statement)
        self._update_confidence()

    def _update_confidence(self):
        """Recalculate chain confidence."""
        if not self.statements:
            self.confidence = 0.0
            return

        # Confidence is the product of all steps
        # (each step can reduce confidence)
        conf = 1.0
        for stmt in self.statements:
            conf *= stmt.confidence

        # Depth penalty (longer chains are less certain)
        depth_penalty = 0.98 ** len(self.statements)
        self.confidence = conf * depth_penalty

    def to_dict(self) -> Dict:
        return {
            'steps': [
                {
                    'concept': n.concept,
                    'relation': n.relation_from_parent,
                    'depth': n.depth,
                    'confidence': n.confidence
                }
                for n in self.nodes
            ],
            'statements': [str(s) for s in self.statements],
            'confidence': round(self.confidence, 4),
            'is_complete': self.is_complete,
            'length': len(self.nodes),
            'reasoning_type': self.reasoning_type
        }

    def to_explanation(self) -> str:
        """Generate human-readable explanation."""
        if not self.nodes:
            return "No inference chain built."

        lines = ["Inference Chain:"]
        for i, (node, stmt) in enumerate(
                zip(self.nodes, self.statements + [None] * len(self.nodes))):
            prefix = "  " + "→ " * node.depth
            if stmt:
                lines.append(
                    f"{prefix}{stmt.to_natural()} "
                    f"[{stmt.confidence:.0%}]"
                )
            else:
                lines.append(f"{prefix}{node.concept}")

        lines.append(f"\nOverall confidence: {self.confidence:.1%}")
        return '\n'.join(lines)

    def __repr__(self):
        return (
            f"<InferenceChain: {len(self.nodes)} steps, "
            f"conf={self.confidence:.2f}>"
        )


class InferenceEngine:
    """
    Builds and evaluates inference chains.

    Strategies:
    1. Forward chaining: Start from known facts, derive new ones
    2. Backward chaining: Start from goal, find supporting facts
    3. Bidirectional: Meet in the middle
    4. Best-first: Explore highest-confidence paths first
    """

    def __init__(self, knowledge_graph=None, logic_engine: LogicEngine = None):
        self.kg = knowledge_graph
        self.logic = logic_engine or LogicEngine(knowledge_graph)
        self._max_chains = 5
        self._max_depth = 8
        self._timeout = 30  # seconds
        self._stats = {
            'chains_built': 0,
            'forward_inferences': 0,
            'backward_inferences': 0,
            'total_time_ms': 0
        }
        logger.info("Inference Engine initialized")

    def set_knowledge_graph(self, kg):
        """Set/update knowledge graph reference."""
        self.kg = kg
        self.logic.set_knowledge_graph(kg)

    # ==========================================
    # FORWARD CHAINING
    # ==========================================

    def forward_chain(self, subject: str,
                      target_relation: str = None,
                      target_object: str = None,
                      max_depth: int = None) -> List[InferenceChain]:
        """
        Forward chaining: start from subject, explore outward.

        Discovers what can be inferred from a starting concept.
        """
        start_time = time.time()
        max_depth = max_depth or self._max_depth
        chains = []

        if not self.kg:
            return chains

        # Get all facts about subject
        knowledge = self.kg.get_knowledge(subject)
        if not knowledge.get('found'):
            return chains

        # BFS exploration
        visited = set()
        queue = deque()

        current_chain = InferenceChain()
        current_chain.reasoning_type = "forward_chaining"
        start_node = InferenceNode(
            concept=subject, depth=0, confidence=1.0
        )
        current_chain.add_step(start_node)

        # Add initial facts to queue
        for fact in knowledge.get('facts_about', []):
            relation = fact.get('relation', '')
            target = fact.get('target', '')
            confidence = fact.get('confidence', 0.8)

            if target and relation:
                stmt = LogicalStatement(
                    subject=subject, relation=relation,
                    obj=target, confidence=confidence
                )
                queue.append((target, relation, 1, [stmt], confidence))

        visited.add(subject.lower())

        while queue and len(chains) < self._max_chains:
            if time.time() - start_time > self._timeout:
                break

            current, rel, depth, path, path_conf = queue.popleft()

            if depth > max_depth:
                continue

            # Check if this reaches our target
            if target_object and current.lower() == target_object.lower():
                chain = InferenceChain()
                chain.reasoning_type = "forward_chaining"

                start_node = InferenceNode(
                    concept=subject, depth=0
                )
                chain.add_step(start_node)

                for i, stmt in enumerate(path):
                    node = InferenceNode(
                        concept=stmt.obj,
                        relation_from_parent=stmt.relation,
                        depth=i + 1,
                        confidence=stmt.confidence
                    )
                    chain.add_step(node, stmt)

                chain.is_complete = True
                chains.append(chain)
                continue

            if target_relation and rel == target_relation:
                chain = InferenceChain()
                chain.reasoning_type = "forward_chaining"

                for i, stmt in enumerate(path):
                    node = InferenceNode(
                        concept=stmt.obj,
                        relation_from_parent=stmt.relation,
                        depth=i,
                        confidence=stmt.confidence
                    )
                    chain.add_step(node, stmt)

                chain.is_complete = True
                chains.append(chain)

            # Continue exploring
            if current.lower() not in visited:
                visited.add(current.lower())

                next_knowledge = self.kg.get_knowledge(current)
                if next_knowledge.get('found'):
                    for fact in next_knowledge.get('facts_about', [])[:10]:
                        next_target = fact.get('target', '')
                        next_rel = fact.get('relation', '')
                        next_conf = fact.get('confidence', 0.8)

                        new_conf = path_conf * next_conf * 0.95

                        if (next_target and
                                next_target.lower() not in visited and
                                new_conf > 0.1):
                            new_stmt = LogicalStatement(
                                subject=current,
                                relation=next_rel,
                                obj=next_target,
                                confidence=next_conf
                            )
                            queue.append((
                                next_target, next_rel,
                                depth + 1,
                                path + [new_stmt],
                                new_conf
                            ))

        self._stats['forward_inferences'] += 1
        self._stats['chains_built'] += len(chains)
        self._stats['total_time_ms'] += (time.time() - start_time) * 1000

        # Sort by confidence
        chains.sort(key=lambda c: c.confidence, reverse=True)
        return chains

    # ==========================================
    # BACKWARD CHAINING
    # ==========================================

    def backward_chain(self, target_subject: str,
                       target_relation: str,
                       target_object: str = None,
                       max_depth: int = None) -> List[InferenceChain]:
        """
        Backward chaining: start from goal, find supporting evidence.

        This is goal-directed reasoning - "I want to prove X,
        what facts do I need?"
        """
        start_time = time.time()
        max_depth = max_depth or self._max_depth
        chains = []

        if not self.kg:
            return chains

        # Start with what we want to prove
        goal = LogicalStatement(
            subject=target_subject,
            relation=target_relation,
            obj=target_object or "?",
            confidence=0.0
        )

        # Step 1: Direct evidence
        direct = self.logic.deduce(
            target_subject, target_relation, target_object
        )
        if direct.proved:
            chain = InferenceChain()
            chain.reasoning_type = "backward_chaining_direct"
            chain.is_complete = True

            for step in direct.steps:
                node = InferenceNode(
                    concept=step.conclusion.obj,
                    relation_from_parent=step.conclusion.relation,
                    confidence=step.confidence
                )
                chain.add_step(node, step.conclusion)

            chains.append(chain)

        # Step 2: Find supporting paths through the graph
        if target_object:
            connection = self.kg.find_connection(
                target_subject, target_object, max_depth
            )
            if connection and connection.get('connected'):
                chain = InferenceChain()
                chain.reasoning_type = "backward_chaining_path"
                chain.is_complete = True

                path = connection.get('path', [])
                prev_concept = target_subject

                for step in path:
                    if 'relation' in step:
                        stmt = LogicalStatement(
                            subject=prev_concept,
                            relation=step.get('relation', 'related_to'),
                            obj=step.get('label', ''),
                            confidence=step.get('confidence', 0.7)
                        )
                        node = InferenceNode(
                            concept=step.get('label', ''),
                            relation_from_parent=step.get('relation', ''),
                            confidence=step.get('confidence', 0.7)
                        )
                        chain.add_step(node, stmt)
                    prev_concept = step.get('label', prev_concept)

                chains.append(chain)

        # Step 3: Try inheritance-based proof
        inherit_result = self.logic._inheritance_reasoning(
            target_subject, target_relation, target_object, max_depth
        )
        if inherit_result.proved:
            chain = InferenceChain()
            chain.reasoning_type = "backward_chaining_inheritance"
            chain.is_complete = True

            for step in inherit_result.steps:
                node = InferenceNode(
                    concept=step.conclusion.obj,
                    relation_from_parent=step.conclusion.relation,
                    confidence=step.confidence
                )
                chain.add_step(node, step.conclusion)

            chains.append(chain)

        self._stats['backward_inferences'] += 1
        self._stats['chains_built'] += len(chains)
        self._stats['total_time_ms'] += (time.time() - start_time) * 1000

        chains.sort(key=lambda c: c.confidence, reverse=True)
        return chains

    # ==========================================
    # BIDIRECTIONAL INFERENCE
    # ==========================================

    def bidirectional_infer(self, concept_a: str,
                             concept_b: str,
                             max_depth: int = None) -> List[InferenceChain]:
        """
        Bidirectional inference: search from both ends.
        Find how two concepts are inferentially connected.
        """
        start_time = time.time()
        max_depth = max_depth or self._max_depth
        half_depth = max_depth // 2

        # Forward from A
        forward_visited = {}  # concept -> (path, confidence)
        forward_queue = deque([(concept_a, [], 1.0, 0)])
        forward_visited[concept_a.lower()] = ([], 1.0)

        # Backward from B
        backward_visited = {}
        backward_queue = deque([(concept_b, [], 1.0, 0)])
        backward_visited[concept_b.lower()] = ([], 1.0)

        chains = []

        # Expand both sides alternately
        for _ in range(half_depth):
            if time.time() - start_time > self._timeout:
                break

            # Expand forward
            self._expand_frontier(
                forward_queue, forward_visited, half_depth
            )

            # Expand backward
            self._expand_frontier(
                backward_queue, backward_visited, half_depth
            )

            # Check for meeting point
            overlap = (
                set(forward_visited.keys()) &
                set(backward_visited.keys())
            )

            for meeting_point in overlap:
                if meeting_point in (concept_a.lower(), concept_b.lower()):
                    continue

                fwd_path, fwd_conf = forward_visited[meeting_point]
                bwd_path, bwd_conf = backward_visited[meeting_point]

                chain = InferenceChain()
                chain.reasoning_type = "bidirectional"
                chain.is_complete = True

                # Build chain: A → ... → meeting → ... → B
                for stmt in fwd_path:
                    node = InferenceNode(
                        concept=stmt.obj,
                        relation_from_parent=stmt.relation,
                        confidence=stmt.confidence
                    )
                    chain.add_step(node, stmt)

                for stmt in reversed(bwd_path):
                    node = InferenceNode(
                        concept=stmt.subject,
                        relation_from_parent=stmt.relation,
                        confidence=stmt.confidence
                    )
                    chain.add_step(node, stmt)

                chains.append(chain)

        self._stats['chains_built'] += len(chains)
        self._stats['total_time_ms'] += (time.time() - start_time) * 1000

        chains.sort(key=lambda c: c.confidence, reverse=True)
        return chains[:self._max_chains]

    def _expand_frontier(self, queue: deque, visited: Dict,
                          max_depth: int):
        """Expand one level of BFS frontier."""
        if not queue or not self.kg:
            return

        next_level = []
        while queue:
            current, path, conf, depth = queue.popleft()

            if depth >= max_depth:
                continue

            knowledge = self.kg.get_knowledge(current)
            if not knowledge.get('found'):
                continue

            for fact in knowledge.get('facts_about', [])[:15]:
                target = fact.get('target', '')
                relation = fact.get('relation', '')
                fact_conf = fact.get('confidence', 0.7)

                if target and target.lower() not in visited:
                    new_conf = conf * fact_conf * 0.95
                    stmt = LogicalStatement(
                        subject=current, relation=relation,
                        obj=target, confidence=fact_conf
                    )
                    new_path = path + [stmt]
                    visited[target.lower()] = (new_path, new_conf)
                    next_level.append(
                        (target, new_path, new_conf, depth + 1)
                    )

        for item in next_level:
            queue.append(item)

    # ==========================================
    # HIGH-LEVEL INFERENCE
    # ==========================================

    def infer(self, subject: str, relation: str = None,
              obj: str = None) -> ReasoningResult:
        """
        High-level inference method that tries multiple strategies.
        Returns the best result.
        """
        start_time = time.time()
        result = ReasoningResult(
            query=f"Infer: {subject} {relation or '?'} {obj or '?'}",
            reasoning_type="combined_inference"
        )

        best_chain = None
        best_confidence = 0.0

        # Strategy 1: Direct logic
        if relation:
            logic_result = self.logic.reason(subject, relation, obj)
            if logic_result.proved:
                result = logic_result
                best_confidence = logic_result.confidence

        # Strategy 2: Forward chaining
        if relation:
            forward_chains = self.forward_chain(
                subject, target_relation=relation,
                target_object=obj
            )
            for chain in forward_chains:
                if chain.confidence > best_confidence:
                    best_chain = chain
                    best_confidence = chain.confidence

        # Strategy 3: Backward chaining
        if relation and obj:
            backward_chains = self.backward_chain(
                subject, relation, obj
            )
            for chain in backward_chains:
                if chain.confidence > best_confidence:
                    best_chain = chain
                    best_confidence = chain.confidence

        # Strategy 4: Bidirectional (if we have two concepts)
        if obj and not result.proved:
            bidi_chains = self.bidirectional_infer(subject, obj)
            for chain in bidi_chains:
                if chain.confidence > best_confidence:
                    best_chain = chain
                    best_confidence = chain.confidence

        # Build result from best chain
        if best_chain and best_chain.confidence > result.confidence:
            result.proved = best_chain.is_complete
            result.confidence = best_chain.confidence
            result.reasoning_type = best_chain.reasoning_type

            if best_chain.statements:
                last_stmt = best_chain.statements[-1]
                result.conclusion = last_stmt

            for i, (node, stmt) in enumerate(
                    zip(best_chain.nodes,
                        best_chain.statements + [None] * len(best_chain.nodes))):
                if stmt:
                    result.steps.append(ReasoningStep(
                        step_number=i + 1,
                        rule_applied=best_chain.reasoning_type,
                        premises=[stmt],
                        conclusion=stmt,
                        confidence=node.confidence,
                        explanation=stmt.to_natural()
                    ))

        result.time_ms = (time.time() - start_time) * 1000
        return result

    def get_stats(self) -> Dict:
        """Get inference statistics."""
        return self._stats.copy()

    def __repr__(self):
        return (
            f"<InferenceEngine: {self._stats['chains_built']} chains, "
            f"{self._stats['total_time_ms']:.0f}ms total>"
        )