"""
NEXUS AI - Hypothesis Engine
================================
Generates and tests hypotheses from knowledge patterns.

THIS IS ARTIFICIAL SCIENTIFIC THINKING.

The engine:
1. Observes patterns in the knowledge graph
2. Generates hypotheses about unseen relationships
3. Tests hypotheses against available data
4. Assigns confidence to hypotheses
5. Suggests how to verify unconfirmed hypotheses

Example:
Observation: Dogs have 4 legs, cats have 4 legs, horses have 4 legs
All are mammals.
Hypothesis: "Most mammals have 4 legs"
Test: Check other mammals → whales don't → 
Refined: "Most land mammals have 4 legs"
"""

import time
import random
from typing import Dict, List, Optional, Tuple
from datetime import datetime
from dataclasses import dataclass, field
from collections import defaultdict, Counter

from utils.logger import get_logger

logger = get_logger("hypothesis")


@dataclass
class Hypothesis:
    """A generated hypothesis."""
    hypothesis_id: str = ""
    statement: str = ""
    subject_type: str = ""
    relation: str = ""
    object_pattern: str = ""
    supporting_examples: List[str] = field(default_factory=list)
    counter_examples: List[str] = field(default_factory=list)
    confidence: float = 0.0
    status: str = "unverified"  # unverified, supported, refuted, refined
    refined_statement: str = ""
    generated_at: str = ""
    tested_at: str = ""
    sample_size: int = 0
    support_ratio: float = 0.0

    def to_dict(self) -> Dict:
        return {
            'id': self.hypothesis_id,
            'statement': self.statement,
            'refined': self.refined_statement or self.statement,
            'subject_type': self.subject_type,
            'relation': self.relation,
            'object_pattern': self.object_pattern,
            'supporting': self.supporting_examples[:10],
            'counter': self.counter_examples[:10],
            'confidence': round(self.confidence, 3),
            'status': self.status,
            'sample_size': self.sample_size,
            'support_ratio': round(self.support_ratio, 3),
            'generated_at': self.generated_at
        }

    def to_natural(self) -> str:
        statement = self.refined_statement or self.statement
        status_icon = {
            'supported': '✅',
            'refuted': '❌',
            'refined': '🔄',
            'unverified': '❓'
        }.get(self.status, '❓')

        return (
            f"{status_icon} {statement} "
            f"(confidence: {self.confidence:.0%}, "
            f"based on {self.sample_size} examples)"
        )


class HypothesisEngine:
    """
    Generates and tests hypotheses from knowledge patterns.

    This is ARTIFICIAL SCIENTIFIC REASONING:
    Observe → Hypothesize → Test → Refine → Conclude

    Capabilities:
    1. Pattern-based hypothesis generation
    2. Statistical testing against knowledge base
    3. Counter-example search
    4. Hypothesis refinement
    5. Confidence scoring
    6. Verification suggestions
    """

    def __init__(self, knowledge_graph=None):
        self.kg = knowledge_graph
        self._hypotheses: Dict[str, Hypothesis] = {}
        self._hypothesis_counter = 0

        self._stats = {
            'hypotheses_generated': 0,
            'hypotheses_tested': 0,
            'hypotheses_supported': 0,
            'hypotheses_refuted': 0,
            'hypotheses_refined': 0
        }

        logger.info("Hypothesis Engine initialized")

    def set_knowledge_graph(self, kg):
        self.kg = kg

    # ==========================================
    # HYPOTHESIS GENERATION
    # ==========================================

    def generate_hypotheses(self, limit: int = 10) -> List[Hypothesis]:
        """
        Generate hypotheses from patterns in the knowledge graph.
        """
        if not self.kg:
            return []

        hypotheses = []

        # Strategy 1: Type-property patterns
        type_hypotheses = self._generate_from_type_patterns()
        hypotheses.extend(type_hypotheses)

        # Strategy 2: Co-occurrence patterns
        cooccurrence_hypotheses = self._generate_from_cooccurrence()
        hypotheses.extend(cooccurrence_hypotheses)

        # Strategy 3: Hierarchy patterns
        hierarchy_hypotheses = self._generate_from_hierarchy()
        hypotheses.extend(hierarchy_hypotheses)

        # Deduplicate and sort by confidence
        seen = set()
        unique = []
        for h in hypotheses:
            if h.statement not in seen:
                seen.add(h.statement)
                unique.append(h)

        unique.sort(key=lambda h: h.confidence, reverse=True)

        # Store and return
        for h in unique[:limit]:
            self._hypotheses[h.hypothesis_id] = h

        self._stats['hypotheses_generated'] += len(unique[:limit])

        logger.info(f"Generated {len(unique[:limit])} hypotheses")
        return unique[:limit]

    def _generate_from_type_patterns(self) -> List[Hypothesis]:
        """Generate hypotheses from entity type patterns."""
        hypotheses = []

        if not self.kg:
            return hypotheses

        stats = self.kg.graph.get_stats()
        node_types = stats.get('node_types', {})

        for entity_type, count in node_types.items():
            if count < 5:
                continue

            # Sample entities of this type
            nodes = self.kg.graph.search_nodes(
                "", limit=min(count, 100), node_type=entity_type
            )

            if len(nodes) < 5:
                continue

            # Count relations for this type
            relation_counts = Counter()
            relation_values = defaultdict(Counter)

            for node in nodes:
                edges = self.kg.graph.get_edges_from(node.id)
                for edge in edges:
                    rel = edge['relation']
                    target = edge.get('target_label', '')
                    relation_counts[rel] += 1
                    if target:
                        relation_values[rel][target] += 1

            # Generate hypotheses for common patterns
            for relation, rel_count in relation_counts.items():
                ratio = rel_count / len(nodes)

                if ratio >= 0.5 and rel_count >= 3:
                    # Check if there's a dominant value
                    top_values = relation_values[rel].most_common(3)

                    if top_values:
                        top_value, top_count = top_values[0]
                        value_ratio = top_count / rel_count

                        if value_ratio >= 0.5:
                            # Specific hypothesis
                            h = self._create_hypothesis(
                                statement=(
                                    f"Most {entity_type}s "
                                    f"{relation.replace('_', ' ')} "
                                    f"{top_value}"
                                ),
                                subject_type=entity_type,
                                relation=relation,
                                object_pattern=top_value,
                                examples=[
                                    n.label for n in nodes[:5]
                                    if any(e['relation'] == relation and
                                           e.get('target_label', '') == top_value
                                           for e in self.kg.graph.get_edges_from(n.id))
                                ],
                                confidence=min(ratio * value_ratio, 0.9),
                                sample_size=len(nodes)
                            )
                            hypotheses.append(h)
                        else:
                            # General hypothesis (various values)
                            h = self._create_hypothesis(
                                statement=(
                                    f"Most {entity_type}s have a "
                                    f"{relation.replace('_', ' ')} property"
                                ),
                                subject_type=entity_type,
                                relation=relation,
                                object_pattern="*",
                                examples=[n.label for n in nodes[:5]],
                                confidence=min(ratio * 0.8, 0.85),
                                sample_size=len(nodes)
                            )
                            hypotheses.append(h)

        return hypotheses

    def _generate_from_cooccurrence(self) -> List[Hypothesis]:
        """Generate hypotheses from relation co-occurrence."""
        hypotheses = []

        if not self.kg:
            return hypotheses

        nodes = self.kg.graph.search_nodes("", limit=200)
        cooccurrence = defaultdict(int)
        rel_counts = Counter()

        for node in nodes:
            edges = self.kg.graph.get_edges_from(node.id)
            relations = [e['relation'] for e in edges]
            rel_counts.update(relations)

            for i, r1 in enumerate(relations):
                for r2 in relations[i + 1:]:
                    pair = tuple(sorted([r1, r2]))
                    cooccurrence[pair] += 1

        for (r1, r2), count in cooccurrence.most_common(20):
            r1_count = max(rel_counts[r1], 1)
            r2_count = max(rel_counts[r2], 1)

            # If knowing r1 often means r2 also exists
            conditional_prob = count / min(r1_count, r2_count)

            if conditional_prob >= 0.5 and count >= 5:
                h = self._create_hypothesis(
                    statement=(
                        f"Entities that {r1.replace('_', ' ')} something "
                        f"often also {r2.replace('_', ' ')} something"
                    ),
                    subject_type="any",
                    relation=f"{r1}+{r2}",
                    object_pattern="cooccurrence",
                    confidence=min(conditional_prob * 0.8, 0.8),
                    sample_size=count
                )
                hypotheses.append(h)

        return hypotheses

    def _generate_from_hierarchy(self) -> List[Hypothesis]:
        """Generate hypotheses about hierarchical patterns."""
        hypotheses = []

        if not self.kg:
            return hypotheses

        # Find concepts with many children
        nodes = self.kg.graph.search_nodes("", limit=100)

        for node in nodes:
            children_edges = self.kg.graph.get_edges_to(node.id, 'is_a')

            if len(children_edges) >= 3:
                # Check what properties children share
                child_relations = defaultdict(list)

                for edge in children_edges[:20]:
                    child_label = edge.get('source_label', '')
                    child_node = self.kg.graph.find_node(child_label)
                    if child_node:
                        child_edges = self.kg.graph.get_edges_from(child_node.id)
                        for ce in child_edges:
                            if ce['relation'] != 'is_a':
                                child_relations[ce['relation']].append(child_label)

                for rel, children_with_rel in child_relations.items():
                    ratio = len(children_with_rel) / len(children_edges)
                    if ratio >= 0.6 and len(children_with_rel) >= 3:
                        h = self._create_hypothesis(
                            statement=(
                                f"Things that are {node.label} typically "
                                f"{rel.replace('_', ' ')} something"
                            ),
                            subject_type=node.label,
                            relation=rel,
                            object_pattern="inherited",
                            examples=children_with_rel[:5],
                            confidence=min(ratio * 0.85, 0.85),
                            sample_size=len(children_edges)
                        )
                        hypotheses.append(h)

        return hypotheses

    # ==========================================
    # HYPOTHESIS TESTING
    # ==========================================

    def test_hypothesis(self, hypothesis: Hypothesis) -> Hypothesis:
        """
        Test a hypothesis against the knowledge base.
        Updates the hypothesis with results.
        """
        self._stats['hypotheses_tested'] += 1

        if not self.kg:
            return hypothesis

        hypothesis.tested_at = datetime.now().isoformat()

        if hypothesis.object_pattern == "cooccurrence":
            return self._test_cooccurrence_hypothesis(hypothesis)

        # Get all entities of the subject type
        nodes = self.kg.graph.search_nodes(
            "", limit=200, node_type=hypothesis.subject_type
        )

        if not nodes:
            # Try treating subject_type as a concept (parent type)
            parent = self.kg.graph.find_node(hypothesis.subject_type)
            if parent:
                child_edges = self.kg.graph.get_edges_to(parent.id, 'is_a')
                for edge in child_edges:
                    child = self.kg.graph.find_node(edge.get('source_label', ''))
                    if child:
                        nodes.append(child)

        if not nodes:
            hypothesis.status = 'unverified'
            return hypothesis

        supporting = []
        countering = []

        for node in nodes:
            edges = self.kg.graph.get_edges_from(node.id)

            has_relation = False
            for edge in edges:
                if edge['relation'] == hypothesis.relation:
                    if (hypothesis.object_pattern == "*" or
                            hypothesis.object_pattern == "inherited"):
                        has_relation = True
                        break
                    elif (edge.get('target_label', '').lower() ==
                          hypothesis.object_pattern.lower()):
                        has_relation = True
                        break

            if has_relation:
                supporting.append(node.label)
            else:
                countering.append(node.label)

        # Update hypothesis
        total = len(supporting) + len(countering)
        hypothesis.supporting_examples = supporting
        hypothesis.counter_examples = countering
        hypothesis.sample_size = total

        if total > 0:
            hypothesis.support_ratio = len(supporting) / total

            if hypothesis.support_ratio >= 0.8:
                hypothesis.status = 'supported'
                hypothesis.confidence = hypothesis.support_ratio * 0.9
                self._stats['hypotheses_supported'] += 1

            elif hypothesis.support_ratio >= 0.5:
                hypothesis.status = 'refined'
                hypothesis.confidence = hypothesis.support_ratio * 0.7
                hypothesis.refined_statement = (
                    f"Many (but not all) {hypothesis.subject_type}s "
                    f"{hypothesis.relation.replace('_', ' ')} "
                    f"{hypothesis.object_pattern}"
                )
                self._stats['hypotheses_refined'] += 1

            else:
                hypothesis.status = 'refuted'
                hypothesis.confidence = hypothesis.support_ratio * 0.3
                self._stats['hypotheses_refuted'] += 1

        # Update stored hypothesis
        if hypothesis.hypothesis_id in self._hypotheses:
            self._hypotheses[hypothesis.hypothesis_id] = hypothesis

        return hypothesis

    def _test_cooccurrence_hypothesis(self,
                                       hypothesis: Hypothesis) -> Hypothesis:
        """Test a co-occurrence hypothesis."""
        relations = hypothesis.relation.split('+')
        if len(relations) != 2:
            hypothesis.status = 'unverified'
            return hypothesis

        r1, r2 = relations
        nodes = self.kg.graph.search_nodes("", limit=200)

        both = 0
        r1_only = 0
        total = 0

        for node in nodes:
            edges = self.kg.graph.get_edges_from(node.id)
            rels = {e['relation'] for e in edges}

            if r1 in rels:
                total += 1
                if r2 in rels:
                    both += 1
                else:
                    r1_only += 1

        if total > 0:
            hypothesis.support_ratio = both / total
            hypothesis.sample_size = total

            if hypothesis.support_ratio >= 0.6:
                hypothesis.status = 'supported'
                hypothesis.confidence = hypothesis.support_ratio * 0.8
            else:
                hypothesis.status = 'refuted'
                hypothesis.confidence = hypothesis.support_ratio * 0.3

        return hypothesis

    def test_all_hypotheses(self) -> List[Hypothesis]:
        """Test all stored hypotheses."""
        results = []
        for h_id, hypothesis in self._hypotheses.items():
            tested = self.test_hypothesis(hypothesis)
            results.append(tested)
        return results

    # ==========================================
    # UTILITY
    # ==========================================

    def _create_hypothesis(self, statement: str,
                            subject_type: str, relation: str,
                            object_pattern: str,
                            examples: List[str] = None,
                            confidence: float = 0.5,
                            sample_size: int = 0) -> Hypothesis:
        """Create a new hypothesis."""
        self._hypothesis_counter += 1
        return Hypothesis(
            hypothesis_id=f"h_{self._hypothesis_counter}",
            statement=statement,
            subject_type=subject_type,
            relation=relation,
            object_pattern=object_pattern,
            supporting_examples=examples or [],
            confidence=confidence,
            sample_size=sample_size,
            generated_at=datetime.now().isoformat()
        )

    def get_hypotheses(self, status: str = None) -> List[Dict]:
        """Get all hypotheses, optionally filtered by status."""
        results = []
        for h in self._hypotheses.values():
            if status is None or h.status == status:
                results.append(h.to_dict())
        return results

    def get_supported_hypotheses(self) -> List[Dict]:
        """Get only supported hypotheses (new knowledge!)."""
        return self.get_hypotheses(status='supported')

    def get_stats(self) -> Dict:
        return {
            **self._stats,
            'total_hypotheses': len(self._hypotheses),
            'status_counts': Counter(
                h.status for h in self._hypotheses.values()
            )
        }

    def save_state(self) -> Dict:
        return {
            'hypotheses': {
                k: v.to_dict() for k, v in self._hypotheses.items()
            },
            'stats': self._stats.copy()
        }

    def load_state(self, state: Dict):
        saved_stats = state.get('stats', {})
        for k, v in saved_stats.items():
            if k in self._stats:
                self._stats[k] = v

    def __repr__(self):
        return (
            f"<HypothesisEngine: {len(self._hypotheses)} hypotheses, "
            f"{self._stats['hypotheses_supported']} supported>"
        )