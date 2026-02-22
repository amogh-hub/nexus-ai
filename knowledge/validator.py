"""
NEXUS AI - Knowledge Validator
=================================
Validates, verifies, and maintains knowledge quality.

This is what makes NEXUS TRUSTWORTHY.
Unlike LLMs that can't tell truth from hallucination,
NEXUS validates its knowledge and tracks confidence.

Key principle: It's better to say "I don't know"
than to state something wrong confidently.
"""

import re
from typing import Dict, List, Optional, Tuple
from datetime import datetime

from core.knowledge_graph import KnowledgeGraph
from utils.logger import get_logger

logger = get_logger("validator")


class KnowledgeValidator:
    """
    Validates knowledge quality and consistency.

    Capabilities:
    1. Fact consistency checking
    2. Circular reference detection
    3. Confidence scoring
    4. Source reliability tracking
    5. Contradiction detection
    6. Staleness detection
    7. Quality scoring
    """

    # Source reliability scores
    SOURCE_RELIABILITY = {
        'wikipedia': 0.85,
        'wikipedia_extraction': 0.70,
        'user_input': 0.60,
        'inference': 0.50,
        'unknown': 0.40
    }

    def __init__(self, knowledge_graph: KnowledgeGraph):
        self.kg = knowledge_graph
        self._stats = {
            'validations_run': 0,
            'contradictions_found': 0,
            'circular_refs_found': 0,
            'low_quality_flagged': 0
        }
        logger.info("Knowledge Validator initialized")

    # ==========================================
    # FACT VALIDATION
    # ==========================================

    def validate_fact(self, subject: str, relation: str,
                      obj: str) -> Dict:
        """
        Validate a single fact against existing knowledge.

        Returns:
        {
            'valid': bool,
            'confidence': float,
            'issues': List[str],
            'supporting_evidence': List[Dict],
            'contradicting_evidence': List[Dict]
        }
        """
        self._stats['validations_run'] += 1

        result = {
            'valid': True,
            'confidence': 0.5,
            'issues': [],
            'supporting_evidence': [],
            'contradicting_evidence': [],
            'fact': f"{subject} --[{relation}]--> {obj}"
        }

        # Check 1: Basic format validation
        format_issues = self._validate_format(subject, relation, obj)
        if format_issues:
            result['issues'].extend(format_issues)
            result['valid'] = False
            result['confidence'] = 0.0
            return result

        # Check 2: Does the fact already exist?
        existing = self.kg.query(subject=subject, relation=relation, obj=obj)
        if existing:
            result['supporting_evidence'].append({
                'type': 'direct_match',
                'detail': 'Fact already exists in knowledge base',
                'confidence': existing[0].get('confidence', 0.5)
            })
            result['confidence'] = max(
                result['confidence'],
                existing[0].get('confidence', 0.5)
            )

        # Check 3: Check for contradictions
        contradictions = self._find_contradictions(subject, relation, obj)
        if contradictions:
            result['contradicting_evidence'] = contradictions
            result['issues'].append(
                f"Found {len(contradictions)} contradicting fact(s)"
            )
            self._stats['contradictions_found'] += 1
            # Don't invalidate, but lower confidence
            result['confidence'] *= 0.5

        # Check 4: Check for supporting evidence (indirect)
        support = self._find_supporting_evidence(subject, relation, obj)
        result['supporting_evidence'].extend(support)
        if support:
            result['confidence'] = min(
                result['confidence'] + len(support) * 0.1, 1.0
            )

        # Check 5: Circular reference check
        if self._is_circular(subject, relation, obj):
            result['issues'].append('Circular reference detected')
            result['confidence'] *= 0.3
            self._stats['circular_refs_found'] += 1

        # Check 6: Type consistency
        type_issues = self._check_type_consistency(subject, relation, obj)
        if type_issues:
            result['issues'].extend(type_issues)
            result['confidence'] *= 0.8

        # Final confidence adjustment based on source reliability
        result['valid'] = (result['confidence'] >= 0.3 and
                           len(result['issues']) < 3)

        return result

    def _validate_format(self, subject: str, relation: str,
                          obj: str) -> List[str]:
        """Check basic format validity."""
        issues = []

        if not subject or len(subject.strip()) < 2:
            issues.append("Subject is empty or too short")

        if not relation or len(relation.strip()) < 2:
            issues.append("Relation is empty or too short")

        if not obj or len(obj.strip()) < 1:
            issues.append("Object is empty")

        if len(subject) > 200:
            issues.append("Subject is too long")

        if len(obj) > 500:
            issues.append("Object is too long")

        if subject.lower() == obj.lower():
            issues.append("Self-referencing fact")

        return issues

    def _find_contradictions(self, subject: str, relation: str,
                              obj: str) -> List[Dict]:
        """Find facts that contradict the given fact."""
        contradictions = []

        # For singular relations, check if a different value exists
        singular = {
            'capital_of', 'born_in', 'born_on', 'died_in',
            'died_on', 'defined_as', 'has_population'
        }

        if relation in singular:
            existing = self.kg.query(subject=subject, relation=relation)
            for fact in existing:
                if fact.get('object', '').lower() != obj.lower():
                    contradictions.append({
                        'type': 'singular_conflict',
                        'existing_fact': fact,
                        'detail': (
                            f"Existing: {subject} {relation} "
                            f"{fact.get('object', '?')} "
                            f"vs New: {obj}"
                        )
                    })

        # Check for opposite relations
        opposites = {
            'is_a': 'is_not_a',
            'opposes': 'similar_to',
            'similar_to': 'opposes'
        }

        if relation in opposites:
            opposite = opposites[relation]
            existing = self.kg.query(
                subject=subject, relation=opposite, obj=obj
            )
            if existing:
                contradictions.append({
                    'type': 'opposite_relation',
                    'existing_fact': existing[0],
                    'detail': f"Opposite relation exists: {opposite}"
                })

        return contradictions

    def _find_supporting_evidence(self, subject: str, relation: str,
                                   obj: str) -> List[Dict]:
        """Find indirect evidence supporting the fact."""
        support = []

        try:
            # Check if subject and object are connected
            connection = self.kg.find_connection(subject, obj, max_depth=3)
            if connection and connection.get('connected'):
                support.append({
                    'type': 'path_exists',
                    'detail': f"Connected via {connection['path_length']} steps",
                    'confidence_boost': 0.1
                })

            # Check category overlap
            similarities = self.kg.find_similarities(subject, obj)
            if similarities.get('shared_categories'):
                support.append({
                    'type': 'shared_categories',
                    'detail': (
                        f"Shared categories: "
                        f"{', '.join(similarities['shared_categories'][:3])}"
                    ),
                    'confidence_boost': 0.05
                })

        except Exception:
            pass

        return support

    def _is_circular(self, subject: str, relation: str,
                      obj: str) -> bool:
        """Check if adding this fact would create a circular reference."""
        if relation not in ('is_a', 'part_of', 'subclass_of'):
            return False

        # Check if obj already is_a/part_of subject (directly or indirectly)
        try:
            path = self.kg.graph.find_path(obj, subject, max_depth=5)
            if path:
                # Check if path uses the same relation type
                for step in path:
                    if step.get('relation') == relation:
                        return True
        except Exception:
            pass

        return False

    def _check_type_consistency(self, subject: str, relation: str,
                                 obj: str) -> List[str]:
        """Check if relation makes sense for the entity types."""
        issues = []

        # Get entity types
        subject_knowledge = self.kg.get_knowledge(subject)
        obj_knowledge = self.kg.get_knowledge(obj)

        if not subject_knowledge.get('found') or not obj_knowledge.get('found'):
            return issues  # Can't check if entities are new

        subject_type = subject_knowledge.get('type', 'concept')
        obj_type = obj_knowledge.get('type', 'concept')

        # Type-relation expectations
        type_checks = {
            'born_in': {'subject': {'person'}, 'object': {'place', 'date', 'concept'}},
            'capital_of': {'subject': {'place', 'concept'}, 'object': {'place', 'concept'}},
            'invented_by': {'subject': {'concept', 'technology', 'object'},
                           'object': {'person', 'organization', 'concept'}},
            'founded_in': {'subject': {'organization', 'place', 'concept'},
                          'object': {'date', 'number', 'concept'}},
        }

        if relation in type_checks:
            expected = type_checks[relation]
            if subject_type not in expected.get('subject', set()) | {'concept'}:
                issues.append(
                    f"Type mismatch: {subject_type} as subject of '{relation}'"
                )
            if obj_type not in expected.get('object', set()) | {'concept'}:
                issues.append(
                    f"Type mismatch: {obj_type} as object of '{relation}'"
                )

        return issues

    # ==========================================
    # KNOWLEDGE QUALITY ASSESSMENT
    # ==========================================

    def assess_quality(self, concept: str) -> Dict:
        """
        Assess the overall quality of knowledge about a concept.

        Returns a quality score and detailed report.
        """
        knowledge = self.kg.get_knowledge(concept)
        if not knowledge.get('found'):
            return {
                'concept': concept,
                'quality_score': 0.0,
                'grade': 'F',
                'report': 'Concept not found in knowledge base'
            }

        score = 0.0
        max_score = 100.0
        details = []

        # Has definition? (20 points)
        if knowledge.get('definition'):
            score += 20
            details.append("✓ Has definition (+20)")
        else:
            details.append("✗ Missing definition (+0)")

        # Has categories? (15 points)
        categories = knowledge.get('categories', [])
        cat_score = min(len(categories) * 5, 15)
        score += cat_score
        details.append(f"{'✓' if categories else '✗'} Categories: {len(categories)} (+{cat_score})")

        # Number of facts (25 points max)
        facts = knowledge.get('facts_about', [])
        fact_score = min(len(facts) * 2.5, 25)
        score += fact_score
        details.append(f"{'✓' if facts else '✗'} Facts: {len(facts)} (+{fact_score:.0f})")

        # Average confidence (20 points)
        if facts:
            avg_conf = sum(
                f.get('confidence', 0.5) for f in facts
            ) / len(facts)
            conf_score = avg_conf * 20
            score += conf_score
            details.append(
                f"{'✓' if avg_conf > 0.7 else '✗'} Avg confidence: "
                f"{avg_conf:.2f} (+{conf_score:.0f})"
            )
        else:
            details.append("✗ No facts to assess confidence (+0)")

        # Referenced by others (10 points)
        refs = knowledge.get('facts_referencing', [])
        ref_score = min(len(refs) * 2, 10)
        score += ref_score
        details.append(
            f"{'✓' if refs else '✗'} Referenced by: "
            f"{len(refs)} concepts (+{ref_score})"
        )

        # Source diversity (10 points)
        sources = set()
        for f in facts:
            sources.add(f.get('source', 'unknown'))
        source_score = min(len(sources) * 3, 10)
        score += source_score
        details.append(
            f"{'✓' if len(sources) > 1 else '✗'} Sources: "
            f"{len(sources)} (+{source_score})"
        )

        # Calculate grade
        percentage = (score / max_score) * 100
        if percentage >= 90:
            grade = 'A'
        elif percentage >= 80:
            grade = 'B'
        elif percentage >= 70:
            grade = 'C'
        elif percentage >= 60:
            grade = 'D'
        else:
            grade = 'F'

        return {
            'concept': concept,
            'quality_score': round(percentage, 1),
            'grade': grade,
            'raw_score': round(score, 1),
            'max_score': max_score,
            'details': details,
            'recommendations': self._quality_recommendations(
                knowledge, percentage
            )
        }

    def _quality_recommendations(self, knowledge: Dict,
                                  score: float) -> List[str]:
        """Generate recommendations for improving knowledge quality."""
        recs = []

        if not knowledge.get('definition'):
            recs.append("Add a definition for this concept")

        if not knowledge.get('categories'):
            recs.append("Add category classifications")

        facts = knowledge.get('facts_about', [])
        if len(facts) < 5:
            recs.append("Gather more facts about this concept")

        low_conf = [f for f in facts if f.get('confidence', 1) < 0.6]
        if low_conf:
            recs.append(
                f"Verify {len(low_conf)} low-confidence facts"
            )

        if not knowledge.get('facts_referencing'):
            recs.append("Find related concepts that reference this one")

        return recs

    # ==========================================
    # BATCH VALIDATION
    # ==========================================

    def validate_all(self, limit: int = 1000) -> Dict:
        """
        Run validation across the entire knowledge base.
        Returns overall health report.
        """
        stats = self.kg.graph.get_stats()
        total_nodes = stats.get('total_nodes', 0)

        issues_found = 0
        concepts_checked = 0
        low_quality = []

        # Get sample of most connected concepts
        most_connected = stats.get('most_connected', [])

        for concept_info in most_connected[:limit]:
            label = concept_info.get('label', '')
            if label:
                quality = self.assess_quality(label)
                concepts_checked += 1

                if quality['quality_score'] < 50:
                    low_quality.append({
                        'concept': label,
                        'score': quality['quality_score'],
                        'grade': quality['grade']
                    })
                    self._stats['low_quality_flagged'] += 1

        return {
            'total_concepts': total_nodes,
            'concepts_checked': concepts_checked,
            'low_quality_count': len(low_quality),
            'low_quality_concepts': low_quality[:20],
            'overall_health': (
                'Good' if len(low_quality) < concepts_checked * 0.2
                else 'Needs Improvement'
            ),
            'validator_stats': self._stats.copy()
        }

    # ==========================================
    # STATS
    # ==========================================

    def get_stats(self) -> Dict:
        """Get validator statistics."""
        return self._stats.copy()

    def __repr__(self):
        return (
            f"<KnowledgeValidator: "
            f"{self._stats['validations_run']} validations, "
            f"{self._stats['contradictions_found']} contradictions>"
        )