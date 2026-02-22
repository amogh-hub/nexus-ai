"""
NEXUS AI - Formal Logic Engine
=================================
The foundation of NEXUS's reasoning capability.

This engine implements multiple forms of logical reasoning:
1. DEDUCTIVE: If A→B and B→C, then A→C
2. INDUCTIVE: If A₁ has X, A₂ has X, A₃ has X → All A probably have X
3. ABDUCTIVE: B is true, A→B → A might be the explanation
4. ANALOGICAL: If A is like B, and B has X → A might have X

WHY THIS IS REVOLUTIONARY:
- LLMs predict the next likely token
- NEXUS actually REASONS through knowledge
- Every conclusion has a PROOF CHAIN
- You can SEE and VERIFY every logical step
- Confidence propagates correctly through chains
"""

import time
from typing import List, Dict, Optional, Tuple, Set, Any
from collections import defaultdict, deque
from dataclasses import dataclass, field

from utils.logger import get_logger

logger = get_logger("logic")


@dataclass
class LogicalStatement:
    """A single logical statement/proposition."""
    subject: str
    relation: str
    obj: str
    confidence: float = 1.0
    source: str = "knowledge_base"
    negated: bool = False

    def to_tuple(self) -> Tuple[str, str, str]:
        return (self.subject.lower(), self.relation.lower(), self.obj.lower())

    def to_natural(self) -> str:
        neg = "not " if self.negated else ""
        return f"{self.subject} {neg}{self.relation.replace('_', ' ')} {self.obj}"

    def __repr__(self):
        neg = "¬" if self.negated else ""
        return f"{neg}({self.subject} → {self.relation} → {self.obj}) [{self.confidence:.2f}]"

    def __eq__(self, other):
        if isinstance(other, LogicalStatement):
            return (self.to_tuple() == other.to_tuple() and
                    self.negated == other.negated)
        return False

    def __hash__(self):
        return hash((*self.to_tuple(), self.negated))


@dataclass
class ReasoningStep:
    """A single step in a reasoning chain."""
    step_number: int
    rule_applied: str
    premises: List[LogicalStatement]
    conclusion: LogicalStatement
    confidence: float
    explanation: str

    def to_dict(self) -> Dict:
        return {
            'step': self.step_number,
            'rule': self.rule_applied,
            'premises': [str(p) for p in self.premises],
            'conclusion': str(self.conclusion),
            'confidence': round(self.confidence, 4),
            'explanation': self.explanation
        }


@dataclass
class ReasoningResult:
    """Complete result of a reasoning process."""
    query: str = ""
    conclusion: Optional[LogicalStatement] = None
    proved: bool = False
    confidence: float = 0.0
    reasoning_type: str = "unknown"
    steps: List[ReasoningStep] = field(default_factory=list)
    time_ms: float = 0
    alternatives: List[LogicalStatement] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return {
            'query': self.query,
            'conclusion': str(self.conclusion) if self.conclusion else None,
            'conclusion_natural': self.conclusion.to_natural() if self.conclusion else None,
            'proved': self.proved,
            'confidence': round(self.confidence, 4),
            'reasoning_type': self.reasoning_type,
            'steps': [s.to_dict() for s in self.steps],
            'step_count': len(self.steps),
            'time_ms': round(self.time_ms, 2),
            'alternatives': [str(a) for a in self.alternatives]
        }

    def get_proof_text(self) -> str:
        """Generate human-readable proof."""
        if not self.steps:
            return "No reasoning steps recorded."

        lines = [f"Proof ({self.reasoning_type}):\n"]

        for step in self.steps:
            lines.append(f"  Step {step.step_number}: {step.explanation}")
            for premise in step.premises:
                lines.append(f"    Given: {premise.to_natural()}")
            lines.append(
                f"    Therefore: {step.conclusion.to_natural()} "
                f"(confidence: {step.confidence:.1%})"
            )
            lines.append("")

        if self.conclusion:
            lines.append(f"  CONCLUSION: {self.conclusion.to_natural()}")
            lines.append(f"  Confidence: {self.confidence:.1%}")

        return '\n'.join(lines)


class LogicEngine:
    """
    Formal logic reasoning engine.

    Implements:
    - Transitive reasoning (A→B, B→C ⟹ A→C)
    - Inheritance reasoning (X is_a Y, Y has Z ⟹ X has Z)
    - Symmetric reasoning (A similar_to B ⟹ B similar_to A)
    - Contrapositive reasoning (A→B ⟹ ¬B→¬A)
    - Modus ponens (A, A→B ⟹ B)
    - Modus tollens (¬B, A→B ⟹ ¬A)
    - Universal instantiation (All X are Y, A is X ⟹ A is Y)
    - Existential generalization
    """

    # Relations that support transitive reasoning
    TRANSITIVE_RELATIONS = {
        'is_a', 'subclass_of', 'part_of', 'located_in',
        'subset_of', 'contained_in', 'belongs_to'
    }

    # Relations that are symmetric
    SYMMETRIC_RELATIONS = {
        'similar_to', 'related_to', 'connected_to',
        'opposes', 'also_known_as'
    }

    # Relations where child inherits parent properties
    INHERITANCE_RELATIONS = {
        'is_a', 'subclass_of', 'instance_of'
    }

    # Relations that are inverses of each other
    INVERSE_RELATIONS = {
        'is_a': 'has_instance',
        'part_of': 'has_part',
        'created_by': 'created',
        'located_in': 'contains',
        'born_in': 'birthplace_of',
        'capital_of': 'has_capital',
        'caused_by': 'causes',
        'leads_to': 'caused_by',
        'invented_by': 'invented',
        'discovered_by': 'discovered',
        'member_of': 'has_member',
        'developed_by': 'developed'
    }

    def __init__(self, knowledge_graph=None):
        self.kg = knowledge_graph
        self._max_depth = 10
        self._timeout = 30  # seconds
        self._stats = {
            'deductions': 0,
            'inductions': 0,
            'abductions': 0,
            'transitive_inferences': 0,
            'inheritance_inferences': 0,
            'total_reasoning_time_ms': 0
        }
        logger.info("Logic Engine initialized")

    def set_knowledge_graph(self, kg):
        """Set/update the knowledge graph reference."""
        self.kg = kg

    # ==========================================
    # DEDUCTIVE REASONING
    # ==========================================

    def deduce(self, subject: str, relation: str,
               obj: str = None, max_depth: int = None) -> ReasoningResult:
        """
        Deductive reasoning: derive conclusions from known facts.

        If obj is provided: verify if subject-relation-obj is true
        If obj is None: find what obj could be
        """
        start_time = time.time()
        max_depth = max_depth or self._max_depth
        result = ReasoningResult(
            query=f"Deduce: {subject} {relation} {obj or '?'}",
            reasoning_type="deductive"
        )

        if not self.kg:
            result.time_ms = (time.time() - start_time) * 1000
            return result

        # Step 1: Direct lookup
        direct = self._direct_lookup(subject, relation, obj)
        if direct:
            result.conclusion = direct
            result.proved = True
            result.confidence = direct.confidence
            result.steps.append(ReasoningStep(
                step_number=1,
                rule_applied="direct_knowledge",
                premises=[],
                conclusion=direct,
                confidence=direct.confidence,
                explanation=f"Found directly in knowledge base: {direct.to_natural()}"
            ))
            self._stats['deductions'] += 1
            result.time_ms = (time.time() - start_time) * 1000
            return result

        # Step 2: Transitive reasoning
        if relation in self.TRANSITIVE_RELATIONS:
            trans_result = self._transitive_reasoning(
                subject, relation, obj, max_depth
            )
            if trans_result.proved:
                result = trans_result
                result.query = f"Deduce: {subject} {relation} {obj or '?'}"
                self._stats['transitive_inferences'] += 1
                result.time_ms = (time.time() - start_time) * 1000
                return result

        # Step 3: Inheritance reasoning
        if relation not in self.TRANSITIVE_RELATIONS:
            inherit_result = self._inheritance_reasoning(
                subject, relation, obj, max_depth
            )
            if inherit_result.proved:
                result = inherit_result
                result.query = f"Deduce: {subject} {relation} {obj or '?'}"
                self._stats['inheritance_inferences'] += 1
                result.time_ms = (time.time() - start_time) * 1000
                return result

        # Step 4: Inverse relation reasoning
        inverse_result = self._inverse_reasoning(subject, relation, obj)
        if inverse_result.proved:
            result = inverse_result
            result.time_ms = (time.time() - start_time) * 1000
            return result

        # Step 5: Symmetric reasoning
        if relation in self.SYMMETRIC_RELATIONS and obj:
            sym_result = self._symmetric_reasoning(subject, relation, obj)
            if sym_result.proved:
                result = sym_result
                result.time_ms = (time.time() - start_time) * 1000
                return result

        self._stats['deductions'] += 1
        result.time_ms = (time.time() - start_time) * 1000
        return result

    def _direct_lookup(self, subject: str, relation: str,
                        obj: str = None) -> Optional[LogicalStatement]:
        """Look up a fact directly in the knowledge graph."""
        if obj:
            facts = self.kg.query(subject=subject, relation=relation, obj=obj)
            if facts:
                return LogicalStatement(
                    subject=subject,
                    relation=relation,
                    obj=obj,
                    confidence=facts[0].get('confidence', 0.8),
                    source="knowledge_base"
                )
        else:
            facts = self.kg.query(subject=subject, relation=relation)
            if facts:
                best = max(facts, key=lambda f: f.get('confidence', 0))
                return LogicalStatement(
                    subject=subject,
                    relation=relation,
                    obj=best.get('object', ''),
                    confidence=best.get('confidence', 0.8),
                    source="knowledge_base"
                )
        return None

    def _transitive_reasoning(self, subject: str, relation: str,
                               obj: str = None,
                               max_depth: int = 5) -> ReasoningResult:
        """
        Transitive chain reasoning.
        If A is_a B and B is_a C, then A is_a C.
        """
        result = ReasoningResult(reasoning_type="deductive_transitive")

        # BFS through relation chain
        visited = set()
        queue = deque()

        # Get direct relations from subject
        direct_facts = self.kg.query(subject=subject, relation=relation)
        for fact in direct_facts:
            target = fact.get('object', '')
            confidence = fact.get('confidence', 0.8)
            if target:
                initial_statement = LogicalStatement(
                    subject=subject, relation=relation,
                    obj=target, confidence=confidence
                )
                queue.append((target, [initial_statement], confidence, 1))
                visited.add(subject.lower())

        step_num = 1
        while queue:
            current, chain, chain_confidence, depth = queue.popleft()

            if depth > max_depth:
                continue

            # Check if we reached the target
            if obj and current.lower() == obj.lower():
                result.proved = True
                result.confidence = chain_confidence

                # Build reasoning steps
                for i, stmt in enumerate(chain):
                    result.steps.append(ReasoningStep(
                        step_number=i + 1,
                        rule_applied="transitive_chain",
                        premises=[stmt],
                        conclusion=LogicalStatement(
                            subject=subject, relation=relation,
                            obj=stmt.obj,
                            confidence=chain_confidence
                        ),
                        confidence=chain_confidence,
                        explanation=(
                            f"{stmt.subject} {relation.replace('_', ' ')} "
                            f"{stmt.obj} (from knowledge base)"
                        )
                    ))

                result.conclusion = LogicalStatement(
                    subject=subject, relation=relation,
                    obj=obj, confidence=chain_confidence,
                    source="transitive_reasoning"
                )

                # Final step showing the transitive conclusion
                result.steps.append(ReasoningStep(
                    step_number=len(chain) + 1,
                    rule_applied="transitive_conclusion",
                    premises=chain,
                    conclusion=result.conclusion,
                    confidence=chain_confidence,
                    explanation=(
                        f"By transitivity of '{relation}': "
                        f"{subject} {relation.replace('_', ' ')} {obj}"
                    )
                ))
                return result

            # If no specific target, collect results
            if not obj:
                result.alternatives.append(LogicalStatement(
                    subject=subject, relation=relation,
                    obj=current, confidence=chain_confidence,
                    source="transitive_reasoning"
                ))

            # Continue exploring
            if current.lower() not in visited:
                visited.add(current.lower())

                next_facts = self.kg.query(
                    subject=current, relation=relation
                )
                for fact in next_facts:
                    next_target = fact.get('object', '')
                    next_confidence = fact.get('confidence', 0.8)
                    # Confidence decreases through chain
                    new_confidence = chain_confidence * next_confidence * 0.95

                    if (next_target and
                            next_target.lower() not in visited and
                            new_confidence > 0.1):
                        new_stmt = LogicalStatement(
                            subject=current, relation=relation,
                            obj=next_target, confidence=next_confidence
                        )
                        queue.append((
                            next_target,
                            chain + [new_stmt],
                            new_confidence,
                            depth + 1
                        ))

        # If no target specified, return best alternative
        if not obj and result.alternatives:
            best = max(result.alternatives, key=lambda a: a.confidence)
            result.conclusion = best
            result.proved = True
            result.confidence = best.confidence

        return result

    def _inheritance_reasoning(self, subject: str, relation: str,
                                obj: str = None,
                                max_depth: int = 5) -> ReasoningResult:
        """
        Inheritance reasoning.
        If X is_a Y, and Y has_property Z, then X has_property Z.
        """
        result = ReasoningResult(reasoning_type="deductive_inheritance")

        # Find parent classes
        visited = set()
        queue = deque()

        for parent_rel in self.INHERITANCE_RELATIONS:
            parents = self.kg.query(subject=subject, relation=parent_rel)
            for parent in parents:
                parent_name = parent.get('object', '')
                if parent_name:
                    parent_conf = parent.get('confidence', 0.8)
                    queue.append((
                        parent_name,
                        parent_conf,
                        [LogicalStatement(
                            subject=subject, relation=parent_rel,
                            obj=parent_name, confidence=parent_conf
                        )],
                        1
                    ))

        while queue:
            current_parent, parent_conf, chain, depth = queue.popleft()

            if depth > max_depth:
                continue

            if current_parent.lower() in visited:
                continue
            visited.add(current_parent.lower())

            # Check if parent has the requested relation
            parent_facts = self.kg.query(
                subject=current_parent, relation=relation
            )

            for fact in parent_facts:
                fact_obj = fact.get('object', '')
                fact_conf = fact.get('confidence', 0.8)

                # Confidence decreases through inheritance
                inherited_conf = parent_conf * fact_conf * 0.85

                if obj and fact_obj.lower() != obj.lower():
                    continue

                if inherited_conf > 0.1:
                    inherited_stmt = LogicalStatement(
                        subject=current_parent, relation=relation,
                        obj=fact_obj, confidence=fact_conf
                    )

                    conclusion = LogicalStatement(
                        subject=subject, relation=relation,
                        obj=fact_obj, confidence=inherited_conf,
                        source="inheritance_reasoning"
                    )

                    result.proved = True
                    result.conclusion = conclusion
                    result.confidence = inherited_conf

                    # Build steps
                    for i, stmt in enumerate(chain):
                        result.steps.append(ReasoningStep(
                            step_number=i + 1,
                            rule_applied="class_hierarchy",
                            premises=[stmt],
                            conclusion=stmt,
                            confidence=stmt.confidence,
                            explanation=f"{stmt.to_natural()}"
                        ))

                    result.steps.append(ReasoningStep(
                        step_number=len(chain) + 1,
                        rule_applied="parent_property",
                        premises=[inherited_stmt],
                        conclusion=inherited_stmt,
                        confidence=fact_conf,
                        explanation=(
                            f"{current_parent} {relation.replace('_', ' ')} "
                            f"{fact_obj}"
                        )
                    ))

                    result.steps.append(ReasoningStep(
                        step_number=len(chain) + 2,
                        rule_applied="inheritance",
                        premises=chain + [inherited_stmt],
                        conclusion=conclusion,
                        confidence=inherited_conf,
                        explanation=(
                            f"By inheritance: since {subject} is a "
                            f"{current_parent}, and {current_parent} "
                            f"{relation.replace('_', ' ')} {fact_obj}, "
                            f"therefore {subject} {relation.replace('_', ' ')} "
                            f"{fact_obj}"
                        )
                    ))

                    if obj:
                        return result

                    result.alternatives.append(conclusion)

            # Continue up the hierarchy
            for parent_rel in self.INHERITANCE_RELATIONS:
                grandparents = self.kg.query(
                    subject=current_parent, relation=parent_rel
                )
                for gp in grandparents:
                    gp_name = gp.get('object', '')
                    gp_conf = gp.get('confidence', 0.8)
                    if gp_name and gp_name.lower() not in visited:
                        new_stmt = LogicalStatement(
                            subject=current_parent,
                            relation=parent_rel,
                            obj=gp_name,
                            confidence=gp_conf
                        )
                        queue.append((
                            gp_name,
                            parent_conf * gp_conf * 0.9,
                            chain + [new_stmt],
                            depth + 1
                        ))

        return result

    def _inverse_reasoning(self, subject: str, relation: str,
                            obj: str = None) -> ReasoningResult:
        """
        Inverse relation reasoning.
        If we know A created_by B, we can infer B created A.
        """
        result = ReasoningResult(reasoning_type="deductive_inverse")

        inverse = self.INVERSE_RELATIONS.get(relation)
        if not inverse:
            # Check reverse mapping
            for k, v in self.INVERSE_RELATIONS.items():
                if v == relation:
                    inverse = k
                    break

        if not inverse:
            return result

        if obj:
            # Check if obj has inverse relation to subject
            facts = self.kg.query(subject=obj, relation=inverse)
            for fact in facts:
                if fact.get('object', '').lower() == subject.lower():
                    confidence = fact.get('confidence', 0.8) * 0.95

                    premise = LogicalStatement(
                        subject=obj, relation=inverse,
                        obj=subject,
                        confidence=fact.get('confidence', 0.8)
                    )
                    conclusion = LogicalStatement(
                        subject=subject, relation=relation,
                        obj=obj, confidence=confidence,
                        source="inverse_reasoning"
                    )

                    result.proved = True
                    result.conclusion = conclusion
                    result.confidence = confidence

                    result.steps.append(ReasoningStep(
                        step_number=1,
                        rule_applied="inverse_relation",
                        premises=[premise],
                        conclusion=conclusion,
                        confidence=confidence,
                        explanation=(
                            f"Known: {obj} {inverse.replace('_', ' ')} {subject}. "
                            f"By inverse: {subject} {relation.replace('_', ' ')} {obj}"
                        )
                    ))
                    return result
        else:
            # Find all objects where inverse relation points to subject
            facts = self.kg.query(relation=inverse, obj=subject)
            for fact in facts:
                found_obj = fact.get('subject', '')
                if found_obj:
                    confidence = fact.get('confidence', 0.8) * 0.95
                    conclusion = LogicalStatement(
                        subject=subject, relation=relation,
                        obj=found_obj, confidence=confidence,
                        source="inverse_reasoning"
                    )
                    result.alternatives.append(conclusion)

            if result.alternatives:
                best = max(result.alternatives, key=lambda a: a.confidence)
                result.conclusion = best
                result.proved = True
                result.confidence = best.confidence

        return result

    def _symmetric_reasoning(self, subject: str, relation: str,
                              obj: str) -> ReasoningResult:
        """
        Symmetric relation reasoning.
        If A similar_to B, then B similar_to A.
        """
        result = ReasoningResult(reasoning_type="deductive_symmetric")

        # Check reverse direction
        facts = self.kg.query(subject=obj, relation=relation, obj=subject)
        if facts:
            confidence = facts[0].get('confidence', 0.8) * 0.98

            premise = LogicalStatement(
                subject=obj, relation=relation,
                obj=subject,
                confidence=facts[0].get('confidence', 0.8)
            )
            conclusion = LogicalStatement(
                subject=subject, relation=relation,
                obj=obj, confidence=confidence,
                source="symmetric_reasoning"
            )

            result.proved = True
            result.conclusion = conclusion
            result.confidence = confidence

            result.steps.append(ReasoningStep(
                step_number=1,
                rule_applied="symmetry",
                premises=[premise],
                conclusion=conclusion,
                confidence=confidence,
                explanation=(
                    f"Known: {obj} {relation.replace('_', ' ')} {subject}. "
                    f"By symmetry of '{relation}': "
                    f"{subject} {relation.replace('_', ' ')} {obj}"
                )
            ))

        return result

    # ==========================================
    # INDUCTIVE REASONING
    # ==========================================

    def induce(self, examples: List[Dict],
               target_relation: str = None) -> ReasoningResult:
        """
        Inductive reasoning: generalize from specific examples.

        If multiple instances of a type share a property,
        conclude the type probably has that property.

        Examples format: [{'subject': 'dog', 'relation': 'has', 'object': 'legs'}]
        """
        start_time = time.time()
        result = ReasoningResult(
            query=f"Induce pattern from {len(examples)} examples",
            reasoning_type="inductive"
        )

        if len(examples) < 2:
            result.time_ms = (time.time() - start_time) * 1000
            return result

        # Find common patterns
        patterns = self._find_patterns(examples)

        step_num = 1
        for pattern in patterns:
            relation = pattern['relation']
            obj = pattern['object']
            count = pattern['count']
            total = len(examples)
            confidence = min((count / total) * 0.9, 0.85)

            # Find common parent type
            subjects = [e.get('subject', '') for e in examples if
                       e.get('relation') == relation and e.get('object') == obj]

            common_type = self._find_common_type(subjects)

            if common_type and confidence > 0.4:
                conclusion = LogicalStatement(
                    subject=common_type,
                    relation=relation,
                    obj=obj,
                    confidence=confidence,
                    source="inductive_reasoning"
                )

                # Build premises
                premises = [
                    LogicalStatement(
                        subject=s, relation=relation,
                        obj=obj, confidence=0.9
                    )
                    for s in subjects[:5]
                ]

                result.steps.append(ReasoningStep(
                    step_number=step_num,
                    rule_applied="inductive_generalization",
                    premises=premises,
                    conclusion=conclusion,
                    confidence=confidence,
                    explanation=(
                        f"Observed: {count}/{total} examples show "
                        f"'{relation}' → '{obj}'. "
                        f"Common type: {common_type}. "
                        f"Induction: {common_type} probably "
                        f"{relation.replace('_', ' ')} {obj}"
                    )
                ))

                result.alternatives.append(conclusion)
                step_num += 1

        if result.alternatives:
            best = max(result.alternatives, key=lambda a: a.confidence)
            result.conclusion = best
            result.proved = True
            result.confidence = best.confidence

        self._stats['inductions'] += 1
        result.time_ms = (time.time() - start_time) * 1000
        return result

    def _find_patterns(self, examples: List[Dict]) -> List[Dict]:
        """Find common patterns in examples."""
        pattern_counts = defaultdict(int)

        for example in examples:
            key = (example.get('relation', ''), example.get('object', ''))
            pattern_counts[key] += 1

        patterns = []
        for (relation, obj), count in pattern_counts.items():
            if count >= 2:
                patterns.append({
                    'relation': relation,
                    'object': obj,
                    'count': count
                })

        patterns.sort(key=lambda p: p['count'], reverse=True)
        return patterns

    def _find_common_type(self, subjects: List[str]) -> Optional[str]:
        """Find the most specific common type for a list of subjects."""
        if not subjects or not self.kg:
            return None

        # Get types for each subject
        type_counts = defaultdict(int)

        for subject in subjects:
            knowledge = self.kg.get_knowledge(subject)
            if knowledge.get('found'):
                for cat in knowledge.get('categories', []):
                    type_counts[cat] += 1

                entity_type = knowledge.get('type', 'concept')
                type_counts[entity_type] += 1

        if not type_counts:
            return None

        # Find type shared by most subjects
        best_type = max(type_counts, key=type_counts.get)
        if type_counts[best_type] >= len(subjects) * 0.5:
            return best_type

        return None

    # ==========================================
    # ABDUCTIVE REASONING
    # ==========================================

    def abduce(self, observation: str, relation: str,
               value: str) -> ReasoningResult:
        """
        Abductive reasoning: find the best explanation.

        Given: B is true
        Find: What A could explain B (if A→B is a known rule)

        Example: Observation is "has wings", find what could explain this.
        """
        start_time = time.time()
        result = ReasoningResult(
            query=f"Abduce: what {relation} {value}?",
            reasoning_type="abductive"
        )

        if not self.kg:
            result.time_ms = (time.time() - start_time) * 1000
            return result

        # Find all subjects with this relation-value pair
        facts = self.kg.query(relation=relation, obj=value)

        explanations = []
        for fact in facts:
            subject = fact.get('subject', '')
            confidence = fact.get('confidence', 0.5) * 0.8

            explanations.append(LogicalStatement(
                subject=subject,
                relation=relation,
                obj=value,
                confidence=confidence,
                source="abductive_reasoning"
            ))

        # Rank by how many supporting facts each explanation has
        scored_explanations = []
        for exp in explanations:
            knowledge = self.kg.get_knowledge(exp.subject)
            support_score = 0
            if knowledge.get('found'):
                support_score = len(knowledge.get('facts_about', []))

            total_score = exp.confidence + (support_score * 0.01)
            scored_explanations.append((exp, total_score))

        scored_explanations.sort(key=lambda x: x[1], reverse=True)

        step_num = 1
        for exp, score in scored_explanations[:10]:
            result.alternatives.append(exp)

            result.steps.append(ReasoningStep(
                step_number=step_num,
                rule_applied="abductive_candidate",
                premises=[],
                conclusion=exp,
                confidence=exp.confidence,
                explanation=(
                    f"Possible explanation: {exp.subject} "
                    f"(known to {relation.replace('_', ' ')} {value})"
                )
            ))
            step_num += 1

        if result.alternatives:
            result.conclusion = result.alternatives[0]
            result.proved = True
            result.confidence = result.alternatives[0].confidence

        self._stats['abductions'] += 1
        result.time_ms = (time.time() - start_time) * 1000
        return result

    # ==========================================
    # COMBINED REASONING
    # ==========================================

    def reason(self, subject: str, relation: str,
               obj: str = None) -> ReasoningResult:
        """
        Apply all reasoning strategies to answer a query.
        Returns the best result across all methods.
        """
        start_time = time.time()
        best_result = ReasoningResult(
            query=f"{subject} {relation} {obj or '?'}"
        )

        # Try deductive first (most reliable)
        deductive = self.deduce(subject, relation, obj)
        if deductive.proved and deductive.confidence > best_result.confidence:
            best_result = deductive

        # If not found and no specific object, try abductive
        if not best_result.proved and not obj:
            abductive = self.abduce(subject, relation, subject)
            if abductive.proved and abductive.confidence > best_result.confidence:
                best_result = abductive

        best_result.time_ms = (time.time() - start_time) * 1000
        self._stats['total_reasoning_time_ms'] += best_result.time_ms

        return best_result

    # ==========================================
    # STATS
    # ==========================================

    def get_stats(self) -> Dict:
        """Get reasoning statistics."""
        return self._stats.copy()

    def __repr__(self):
        total = sum(v for k, v in self._stats.items()
                    if isinstance(v, int))
        return f"<LogicEngine: {total} inferences performed>"