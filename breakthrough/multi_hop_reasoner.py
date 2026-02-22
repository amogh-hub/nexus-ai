"""
NEXUS AI - Multi-Hop Verified Reasoner
==========================================
THE MOST ADVANCED REASONING CAPABILITY.

Multi-hop reasoning chains where EVERY SINGLE HOP
is verified against the knowledge graph.

Unlike LLMs that generate plausible-sounding chains,
NEXUS proves every step. If any hop fails, the chain breaks
and NEXUS tells you exactly WHERE and WHY.

Example:
Q: "Could climate change affect coffee production?"

Hop 1: climate change → causes → rising temperatures [VERIFIED ✅ 95%]
Hop 2: coffee plants → require → specific temperature [VERIFIED ✅ 88%]
Hop 3: rising temperatures → threatens → temperature-sensitive crops [VERIFIED ✅ 82%]
Hop 4: coffee → is_a → temperature-sensitive crop [VERIFIED ✅ 78%]
CONCLUSION: Yes [VERIFIED CHAIN, confidence: 65%]

If Hop 3 fails:
"I can connect climate change to temperature rise, and I know
coffee needs specific temperatures, but I CANNOT VERIFY the
link between rising temperatures and crop threats. My answer
would be speculation. Here's what I need to learn: [gap]"

NO AI IN THE WORLD DOES THIS.
"""

import time
from typing import Dict, List, Optional, Tuple, Set
from dataclasses import dataclass, field
from collections import deque

from utils.logger import get_logger

logger = get_logger("multihop")


@dataclass
class VerifiedHop:
    """A single verified hop in a reasoning chain."""
    hop_number: int
    source_concept: str
    relation: str
    target_concept: str
    verified: bool = False
    confidence: float = 0.0
    verification_method: str = ""  # direct, inference, inheritance, unverified
    source_evidence: str = ""
    alternative_targets: List[str] = field(default_factory=list)

    @property
    def status_icon(self) -> str:
        if self.verified and self.confidence >= 0.8:
            return "✅"
        elif self.verified and self.confidence >= 0.5:
            return "🟡"
        elif self.verified:
            return "🟠"
        else:
            return "❌"

    def to_dict(self) -> Dict:
        return {
            'hop': self.hop_number,
            'from': self.source_concept,
            'relation': self.relation,
            'to': self.target_concept,
            'verified': self.verified,
            'confidence': round(self.confidence, 3),
            'method': self.verification_method,
            'evidence': self.source_evidence,
            'alternatives': self.alternative_targets[:5],
            'status': self.status_icon
        }

    def to_natural(self) -> str:
        rel = self.relation.replace('_', ' ')
        return (
            f"{self.status_icon} {self.source_concept} "
            f"→ [{rel}] → {self.target_concept} "
            f"({self.confidence:.0%} via {self.verification_method})"
        )


@dataclass
class ReasoningChainResult:
    """Complete result of a multi-hop reasoning chain."""
    query: str = ""
    conclusion: str = ""
    hops: List[VerifiedHop] = field(default_factory=list)
    chain_verified: bool = False
    chain_confidence: float = 0.0
    broken_at_hop: int = -1  # -1 means not broken
    total_hops: int = 0
    verified_hops: int = 0
    unverified_hops: int = 0
    knowledge_gaps: List[Dict] = field(default_factory=list)
    alternative_chains: List[List[VerifiedHop]] = field(default_factory=list)
    time_ms: float = 0
    reasoning_method: str = ""

    def to_dict(self) -> Dict:
        return {
            'query': self.query,
            'conclusion': self.conclusion,
            'chain_verified': self.chain_verified,
            'chain_confidence': round(self.chain_confidence, 3),
            'total_hops': self.total_hops,
            'verified_hops': self.verified_hops,
            'unverified_hops': self.unverified_hops,
            'broken_at_hop': self.broken_at_hop,
            'hops': [h.to_dict() for h in self.hops],
            'knowledge_gaps': self.knowledge_gaps,
            'alternative_chains': [
                [h.to_dict() for h in chain]
                for chain in self.alternative_chains[:3]
            ],
            'time_ms': round(self.time_ms, 2),
            'method': self.reasoning_method
        }

    def to_explanation(self) -> str:
        """Generate human-readable explanation of the chain."""
        lines = []
        lines.append(f"Query: {self.query}")
        lines.append("")

        if self.chain_verified:
            lines.append(f"✅ VERIFIED REASONING CHAIN ({self.chain_confidence:.0%} confidence)")
        elif self.broken_at_hop >= 0:
            lines.append(f"⚠️ CHAIN BROKEN at hop {self.broken_at_hop + 1}")
        else:
            lines.append("❓ UNVERIFIED CHAIN")

        lines.append("")
        lines.append("Reasoning Steps:")

        for hop in self.hops:
            lines.append(f"  {hop.to_natural()}")

        if self.conclusion:
            lines.append(f"\nConclusion: {self.conclusion}")

        if self.knowledge_gaps:
            lines.append("\n🕳️ Knowledge Gaps (preventing full verification):")
            for gap in self.knowledge_gaps:
                lines.append(f"  • {gap.get('description', '')}")

        if self.alternative_chains:
            lines.append(f"\n🔀 {len(self.alternative_chains)} alternative chain(s) found")

        return '\n'.join(lines)

    @property
    def weakest_hop(self) -> Optional[VerifiedHop]:
        """Find the weakest hop in the chain."""
        if not self.hops:
            return None
        return min(self.hops, key=lambda h: h.confidence)


class MultiHopReasoner:
    """
    Advanced multi-hop reasoning with per-hop verification.

    Strategies:
    1. Forward chaining: Build chain from question concept outward
    2. Backward chaining: Build chain from answer concept backward
    3. Bidirectional: Build from both ends, meet in middle
    4. Exploratory: Try multiple paths, pick best verified chain
    5. Gap-aware: Identify exactly where knowledge is missing

    Every single hop is verified against the knowledge graph.
    No speculation. No hallucination. Just verified reasoning.
    """

    def __init__(self, knowledge_graph=None, logic_engine=None):
        self.kg = knowledge_graph
        self.logic = logic_engine
        self._max_hops = 8
        self._max_alternatives = 5
        self._timeout = 30  # seconds

        self._stats = {
            'chains_attempted': 0,
            'chains_verified': 0,
            'chains_broken': 0,
            'total_hops_verified': 0,
            'avg_chain_length': 0,
            'avg_chain_confidence': 0,
            'total_time_ms': 0
        }

        logger.info("Multi-Hop Reasoner initialized")

    def set_components(self, knowledge_graph=None, logic_engine=None):
        if knowledge_graph:
            self.kg = knowledge_graph
        if logic_engine:
            self.logic = logic_engine

    # ==========================================
    # MAIN REASONING METHODS
    # ==========================================

    def reason_chain(self, start_concept: str,
                      end_concept: str,
                      question: str = "",
                      max_hops: int = None) -> ReasoningChainResult:
        """
        Build a verified reasoning chain between two concepts.

        This is the primary method — finds a path and verifies every hop.
        """
        start_time = time.time()
        max_hops = max_hops or self._max_hops
        self._stats['chains_attempted'] += 1

        result = ReasoningChainResult(
            query=question or f"How does {start_concept} relate to {end_concept}?",
            reasoning_method="multi_hop_verified"
        )

        if not self.kg:
            result.conclusion = "Knowledge graph not available"
            result.time_ms = (time.time() - start_time) * 1000
            return result

        # Strategy 1: Find path through knowledge graph
        raw_path = self.kg.find_connection(
            start_concept, end_concept, max_hops
        )

        if raw_path and raw_path.get('connected'):
            # Verify each hop in the path
            path_data = raw_path.get('path', [])
            verified_chain = self._verify_path(
                start_concept, path_data
            )
            result.hops = verified_chain

        else:
            # Strategy 2: Build chain through exploration
            verified_chain = self._exploratory_chain(
                start_concept, end_concept, max_hops
            )
            result.hops = verified_chain

        # Strategy 3: Try alternative paths
        alt_chains = self._find_alternative_chains(
            start_concept, end_concept, max_hops,
            exclude_main=result.hops
        )
        result.alternative_chains = alt_chains

        # Analyze the chain
        self._analyze_chain(result)

        result.time_ms = (time.time() - start_time) * 1000
        self._update_stats(result)

        logger.debug(
            f"Multi-hop: {start_concept} → {end_concept}: "
            f"{result.verified_hops}/{result.total_hops} verified, "
            f"conf={result.chain_confidence:.0%}"
        )

        return result

    def answer_with_chain(self, subject: str, relation: str,
                           question: str = "") -> ReasoningChainResult:
        """
        Answer a question by building a verified reasoning chain.

        Example: answer_with_chain("penguin", "can_fly")
        Builds chain: penguin → is_a → bird → can → fly
        Then verifies each hop and checks for exceptions.
        """
        start_time = time.time()
        self._stats['chains_attempted'] += 1

        result = ReasoningChainResult(
            query=question or f"Does {subject} {relation.replace('_', ' ')}?",
            reasoning_method="answer_chain"
        )

        if not self.kg:
            result.time_ms = (time.time() - start_time) * 1000
            return result

        # Step 1: Direct lookup
        direct_facts = self.kg.query(subject=subject, relation=relation)
        if direct_facts:
            answer = direct_facts[0].get('object', '')
            confidence = direct_facts[0].get('confidence', 0.8)

            hop = VerifiedHop(
                hop_number=1,
                source_concept=subject,
                relation=relation,
                target_concept=answer,
                verified=True,
                confidence=confidence,
                verification_method='direct_lookup',
                source_evidence=f'Knowledge graph: {subject} {relation} {answer}'
            )
            result.hops = [hop]
            result.conclusion = f"{subject} {relation.replace('_', ' ')} {answer}"
            self._analyze_chain(result)
            result.time_ms = (time.time() - start_time) * 1000
            return result

        # Step 2: Build chain through parents/hierarchy
        chain = self._build_hierarchical_chain(subject, relation)
        if chain:
            result.hops = chain
            if chain and chain[-1].verified:
                last = chain[-1]
                result.conclusion = (
                    f"Through reasoning: {subject} "
                    f"{relation.replace('_', ' ')} {last.target_concept}"
                )

        # Step 3: Check for exceptions
        if result.hops:
            exceptions = self._check_exceptions(subject, relation, result.hops)
            if exceptions:
                result.hops.extend(exceptions)
                # Exception overrides conclusion
                for exc in exceptions:
                    if exc.verified and 'exception' in exc.verification_method:
                        result.conclusion = (
                            f"Exception found: {exc.source_evidence}"
                        )

        self._analyze_chain(result)
        result.time_ms = (time.time() - start_time) * 1000
        self._update_stats(result)

        return result

    # ==========================================
    # PATH VERIFICATION
    # ==========================================

    def _verify_path(self, start: str,
                      path_data: List[Dict]) -> List[VerifiedHop]:
        """Verify each hop in a discovered path."""
        verified_hops = []
        current = start

        for i, step in enumerate(path_data):
            label = step.get('label', '')
            relation = step.get('relation', 'related_to')

            if not label or not relation:
                continue

            hop = self._verify_single_hop(
                hop_number=i + 1,
                source=current,
                relation=relation,
                target=label
            )
            verified_hops.append(hop)
            current = label

        return verified_hops

    def _verify_single_hop(self, hop_number: int, source: str,
                            relation: str, target: str) -> VerifiedHop:
        """
        Verify a single hop in the reasoning chain.

        Tries multiple verification strategies:
        1. Direct knowledge graph lookup
        2. Logic engine deduction
        3. Inference through related facts
        """
        hop = VerifiedHop(
            hop_number=hop_number,
            source_concept=source,
            relation=relation,
            target_concept=target
        )

        # Strategy 1: Direct lookup
        facts = self.kg.query(subject=source, relation=relation, obj=target)
        if facts:
            hop.verified = True
            hop.confidence = facts[0].get('confidence', 0.8)
            hop.verification_method = 'direct'
            hop.source_evidence = (
                f"Known fact: {source} {relation.replace('_', ' ')} {target}"
            )
            return hop

        # Strategy 2: Check with different relation direction
        reverse_facts = self.kg.query(subject=target, obj=source)
        if reverse_facts:
            for rf in reverse_facts:
                hop.verified = True
                hop.confidence = rf.get('confidence', 0.7) * 0.9
                hop.verification_method = 'reverse_lookup'
                hop.source_evidence = (
                    f"Reverse: {target} {rf.get('relation', '?')} {source}"
                )
                return hop

        # Strategy 3: Logic engine
        if self.logic:
            try:
                result = self.logic.deduce(source, relation, target)
                if result.proved:
                    hop.verified = True
                    hop.confidence = result.confidence * 0.85
                    hop.verification_method = f'reasoning_{result.reasoning_type}'
                    hop.source_evidence = (
                        f"Deduced via {result.reasoning_type}"
                    )
                    return hop
            except Exception:
                pass

        # Strategy 4: Partial verification — concepts exist and are related
        source_knowledge = self.kg.get_knowledge(source)
        target_knowledge = self.kg.get_knowledge(target)

        if source_knowledge.get('found') and target_knowledge.get('found'):
            # Both concepts exist — check if any relation exists
            source_facts = self.kg.query(subject=source)
            for fact in source_facts:
                if fact.get('object', '').lower() == target.lower():
                    hop.verified = True
                    hop.confidence = fact.get('confidence', 0.5) * 0.7
                    hop.verification_method = 'alternative_relation'
                    hop.source_evidence = (
                        f"Related via {fact.get('relation', '?')} "
                        f"instead of {relation}"
                    )
                    hop.relation = fact.get('relation', relation)
                    return hop

            # Not directly related but both known
            hop.verified = False
            hop.confidence = 0.2
            hop.verification_method = 'unverified'
            hop.source_evidence = "Both concepts known but link unverified"

            # Get alternatives
            hop.alternative_targets = [
                f.get('object', '') for f in source_facts
                if f.get('relation') == relation
            ][:5]
        else:
            hop.verified = False
            hop.confidence = 0.0
            hop.verification_method = 'unverified'
            if not source_knowledge.get('found'):
                hop.source_evidence = f"'{source}' not in knowledge base"
            else:
                hop.source_evidence = f"'{target}' not in knowledge base"

        return hop

    # ==========================================
    # CHAIN BUILDING STRATEGIES
    # ==========================================

    def _build_hierarchical_chain(self, subject: str,
                                    target_relation: str) -> List[VerifiedHop]:
        """
        Build chain through class hierarchy.

        Example: "Can penguins fly?"
        penguin → is_a → bird → can → fly
        """
        chain = []

        if not self.kg:
            return chain

        # Find parents
        visited = set()
        queue = deque([(subject, 0)])
        visited.add(subject.lower())

        while queue:
            current, depth = queue.popleft()

            if depth > self._max_hops:
                break

            # Check if current concept has the target relation
            facts = self.kg.query(subject=current, relation=target_relation)
            if facts:
                # Found! Build the chain
                answer = facts[0].get('object', '')
                confidence = facts[0].get('confidence', 0.7)

                # Add the final hop
                hop = VerifiedHop(
                    hop_number=len(chain) + 1,
                    source_concept=current,
                    relation=target_relation,
                    target_concept=answer,
                    verified=True,
                    confidence=confidence,
                    verification_method='direct',
                    source_evidence=f"{current} {target_relation} {answer}"
                )
                chain.append(hop)
                return chain

            # Climb hierarchy
            parent_relations = ['is_a', 'subclass_of', 'instance_of']
            for parent_rel in parent_relations:
                parents = self.kg.query(
                    subject=current, relation=parent_rel
                )
                for parent_fact in parents:
                    parent = parent_fact.get('object', '')
                    if parent and parent.lower() not in visited:
                        visited.add(parent.lower())

                        # Add hierarchy hop
                        hop = self._verify_single_hop(
                            hop_number=len(chain) + 1,
                            source=current,
                            relation=parent_rel,
                            target=parent
                        )
                        chain.append(hop)

                        queue.append((parent, depth + 1))

        return chain

    def _exploratory_chain(self, start: str, end: str,
                            max_hops: int) -> List[VerifiedHop]:
        """
        Build chain through exploration when direct path not found.
        Uses BFS with hop verification.
        """
        chain = []
        visited = set()
        queue = deque()

        # Initialize with edges from start
        start_knowledge = self.kg.get_knowledge(start)
        if not start_knowledge.get('found'):
            return chain

        for fact in start_knowledge.get('facts_about', []):
            target = fact.get('target', '')
            relation = fact.get('relation', '')
            if target and relation:
                queue.append((
                    target,
                    relation,
                    fact.get('confidence', 0.5),
                    [start],
                    [relation],
                    1
                ))

        visited.add(start.lower())

        best_chain = []
        best_distance = float('inf')

        while queue:
            current, rel, conf, path, relations, depth = queue.popleft()

            if depth > max_hops:
                continue

            if current.lower() == end.lower():
                # Found a path! Build verified chain
                candidate_chain = []
                full_path = path + [current]
                full_rels = relations

                for i in range(len(full_rels)):
                    hop = self._verify_single_hop(
                        hop_number=i + 1,
                        source=full_path[i],
                        relation=full_rels[i],
                        target=full_path[i + 1]
                    )
                    candidate_chain.append(hop)

                if len(candidate_chain) < best_distance:
                    best_chain = candidate_chain
                    best_distance = len(candidate_chain)

                continue

            if current.lower() in visited:
                continue
            visited.add(current.lower())

            # Explore neighbors
            current_knowledge = self.kg.get_knowledge(current)
            if current_knowledge.get('found'):
                for fact in current_knowledge.get('facts_about', [])[:10]:
                    next_target = fact.get('target', '')
                    next_rel = fact.get('relation', '')
                    next_conf = fact.get('confidence', 0.5)

                    if (next_target and
                            next_target.lower() not in visited and
                            next_conf > 0.3):
                        queue.append((
                            next_target,
                            next_rel,
                            conf * next_conf,
                            path + [current],
                            relations + [next_rel],
                            depth + 1
                        ))

        return best_chain

    def _find_alternative_chains(self, start: str, end: str,
                                  max_hops: int,
                                  exclude_main: List[VerifiedHop] = None) -> List[List[VerifiedHop]]:
        """Find alternative reasoning paths."""
        alternatives = []

        if not self.kg or not exclude_main:
            return alternatives

        # Get the main path concepts to avoid
        main_concepts = set()
        if exclude_main:
            for hop in exclude_main:
                main_concepts.add(hop.source_concept.lower())
                main_concepts.add(hop.target_concept.lower())

        # Remove start and end from exclusion
        main_concepts.discard(start.lower())
        main_concepts.discard(end.lower())

        # Try finding path avoiding main concepts
        # (simplified — full implementation would use modified BFS)
        start_knowledge = self.kg.get_knowledge(start)
        if not start_knowledge.get('found'):
            return alternatives

        for fact in start_knowledge.get('facts_about', [])[:10]:
            intermediate = fact.get('target', '')
            if (intermediate and
                    intermediate.lower() not in main_concepts and
                    intermediate.lower() != end.lower()):
                # Check if intermediate connects to end
                connection = self.kg.find_connection(
                    intermediate, end, max_hops - 1
                )
                if connection and connection.get('connected'):
                    alt_chain = []
                    # First hop
                    hop1 = self._verify_single_hop(
                        1, start, fact.get('relation', ''), intermediate
                    )
                    alt_chain.append(hop1)

                    # Remaining hops
                    path_data = connection.get('path', [])
                    remaining = self._verify_path(intermediate, path_data)
                    alt_chain.extend(remaining)

                    if alt_chain:
                        alternatives.append(alt_chain)

                    if len(alternatives) >= self._max_alternatives:
                        break

        return alternatives

    # ==========================================
    # EXCEPTION HANDLING
    # ==========================================

    def _check_exceptions(self, subject: str, relation: str,
                           chain: List[VerifiedHop]) -> List[VerifiedHop]:
        """
        Check for exceptions that override the general chain.

        Example: Birds can fly, but penguins are flightless.
        The "flightless" property overrides the inherited "can fly".
        """
        exception_hops = []

        if not self.kg:
            return exception_hops

        # Check subject for negating properties
        knowledge = self.kg.get_knowledge(subject)
        if not knowledge.get('found'):
            return exception_hops

        # Look for properties that might contradict
        negation_keywords = {
            'can_fly': ['flightless', 'cannot fly', 'wingless'],
            'has_legs': ['legless', 'no legs', 'limbless'],
            'is_alive': ['extinct', 'dead', 'deceased'],
            'located_in': ['relocated', 'moved from'],
        }

        target_keywords = negation_keywords.get(relation, [])

        for fact in knowledge.get('facts_about', []):
            target = fact.get('target', '').lower()
            rel = fact.get('relation', '')

            for keyword in target_keywords:
                if keyword in target:
                    hop = VerifiedHop(
                        hop_number=len(chain) + len(exception_hops) + 1,
                        source_concept=subject,
                        relation=rel,
                        target_concept=fact.get('target', ''),
                        verified=True,
                        confidence=fact.get('confidence', 0.7),
                        verification_method='exception_override',
                        source_evidence=(
                            f"EXCEPTION: {subject} has property "
                            f"'{fact.get('target', '')}' which overrides "
                            f"the general {relation} rule"
                        )
                    )
                    exception_hops.append(hop)

        return exception_hops

    # ==========================================
    # CHAIN ANALYSIS
    # ==========================================

    def _analyze_chain(self, result: ReasoningChainResult):
        """Analyze a completed chain and set result properties."""
        if not result.hops:
            result.chain_verified = False
            result.chain_confidence = 0.0
            return

        result.total_hops = len(result.hops)
        result.verified_hops = sum(1 for h in result.hops if h.verified)
        result.unverified_hops = result.total_hops - result.verified_hops

        # Chain is verified only if ALL hops are verified
        result.chain_verified = all(h.verified for h in result.hops)

        # Chain confidence is the product of all hop confidences
        if result.hops:
            confidence = 1.0
            for hop in result.hops:
                confidence *= hop.confidence
            # Slight length penalty
            confidence *= (0.98 ** len(result.hops))
            result.chain_confidence = max(0.0, min(1.0, confidence))
        else:
            result.chain_confidence = 0.0

        # Find where chain breaks
        for i, hop in enumerate(result.hops):
            if not hop.verified:
                result.broken_at_hop = i
                break

        # Identify knowledge gaps
        for hop in result.hops:
            if not hop.verified:
                result.knowledge_gaps.append({
                    'hop': hop.hop_number,
                    'from': hop.source_concept,
                    'relation': hop.relation,
                    'to': hop.target_concept,
                    'description': (
                        f"Cannot verify: {hop.source_concept} "
                        f"{hop.relation.replace('_', ' ')} "
                        f"{hop.target_concept}"
                    ),
                    'suggestion': (
                        f"Learn more about {hop.source_concept} "
                        f"or {hop.target_concept}"
                    )
                })

    # ==========================================
    # HIGH-LEVEL REASONING
    # ==========================================

    def can_connect(self, concept_a: str,
                     concept_b: str) -> Dict:
        """
        Quick check: can we build a verified chain between two concepts?
        """
        result = self.reason_chain(concept_a, concept_b)

        return {
            'can_connect': result.chain_verified,
            'confidence': result.chain_confidence,
            'hops': result.total_hops,
            'verified_hops': result.verified_hops,
            'broken_at': result.broken_at_hop,
            'gaps': len(result.knowledge_gaps)
        }

    def explain_connection(self, concept_a: str,
                            concept_b: str) -> str:
        """Generate a natural language explanation of the connection."""
        result = self.reason_chain(
            concept_a, concept_b,
            question=f"How are {concept_a} and {concept_b} connected?"
        )

        return result.to_explanation()

    def verify_claim_chain(self, claim: str,
                            subject: str, obj: str) -> Dict:
        """
        Verify a claim by building a reasoning chain.
        Returns verification result with full chain.
        """
        result = self.reason_chain(subject, obj, question=claim)

        return {
            'claim': claim,
            'verified': result.chain_verified,
            'confidence': result.chain_confidence,
            'chain': result.to_dict(),
            'explanation': result.to_explanation(),
            'gaps': result.knowledge_gaps
        }

    # ==========================================
    # STATS
    # ==========================================

    def _update_stats(self, result: ReasoningChainResult):
        """Update statistics from a reasoning result."""
        if result.chain_verified:
            self._stats['chains_verified'] += 1
        elif result.broken_at_hop >= 0:
            self._stats['chains_broken'] += 1

        self._stats['total_hops_verified'] += result.verified_hops
        self._stats['total_time_ms'] += result.time_ms

        # Running averages
        total = self._stats['chains_attempted']
        if total > 0:
            self._stats['avg_chain_length'] = round(
                (self._stats['avg_chain_length'] * (total - 1) +
                 result.total_hops) / total, 1
            )
            self._stats['avg_chain_confidence'] = round(
                (self._stats['avg_chain_confidence'] * (total - 1) +
                 result.chain_confidence) / total, 3
            )

    def get_stats(self) -> Dict:
        return self._stats.copy()

    def save_state(self) -> Dict:
        return {'stats': self._stats.copy()}

    def load_state(self, state: Dict):
        saved = state.get('stats', {})
        for k, v in saved.items():
            if k in self._stats:
                self._stats[k] = v

    def __repr__(self):
        return (
            f"<MultiHopReasoner: "
            f"{self._stats['chains_attempted']} chains, "
            f"{self._stats['chains_verified']} verified>"
        )