"""
NEXUS AI - Pattern Learner
==============================
Discovers patterns in the knowledge graph.

Learns things like:
- "Most countries have a capital city"
- "Scientists usually have a birth date and nationality"
- "Chemical elements have atomic numbers"

These patterns help NEXUS:
1. Identify missing knowledge (gaps)
2. Predict likely facts
3. Validate incoming information
4. Generate better questions
"""

import time
from typing import Dict, List, Optional, Tuple, Set
from collections import defaultdict, Counter

from utils.logger import get_logger

logger = get_logger("patterns")


class Pattern:
    """Represents a discovered knowledge pattern."""

    def __init__(self, entity_type: str, relation: str,
                 frequency: float, examples: List[str] = None):
        self.entity_type = entity_type
        self.relation = relation
        self.frequency = frequency
        self.examples = examples or []
        self.confidence = 0.0
        self.sample_size = 0

    def to_dict(self) -> Dict:
        return {
            'entity_type': self.entity_type,
            'relation': self.relation,
            'frequency': round(self.frequency, 3),
            'confidence': round(self.confidence, 3),
            'sample_size': self.sample_size,
            'examples': self.examples[:5]
        }

    def __repr__(self):
        return (
            f"<Pattern: {self.entity_type} → {self.relation} "
            f"({self.frequency:.0%})>"
        )


class PatternLearner:
    """
    Discovers and maintains knowledge patterns.

    Analyzes the knowledge graph to find:
    1. Type-relation patterns (what relations are common for each type)
    2. Relation co-occurrence (what relations appear together)
    3. Structural patterns (common graph structures)
    4. Value patterns (common values for relations)
    """

    def __init__(self, knowledge_graph=None):
        self.kg = knowledge_graph
        self._patterns: Dict[str, List[Pattern]] = {}
        self._relation_cooccurrence: Dict[str, Counter] = defaultdict(Counter)
        self._value_patterns: Dict[str, Counter] = defaultdict(Counter)
        self._last_analysis = None
        self._min_frequency = 0.3
        self._min_sample = 3

        self._stats = {
            'patterns_discovered': 0,
            'analyses_run': 0,
            'predictions_made': 0,
            'gaps_identified': 0
        }

        logger.info("Pattern Learner initialized")

    def set_knowledge_graph(self, kg):
        """Set/update knowledge graph."""
        self.kg = kg

    # ==========================================
    # PATTERN DISCOVERY
    # ==========================================

    def analyze(self, sample_size: int = 500) -> Dict:
        """
        Analyze the knowledge graph to discover patterns.
        """
        start_time = time.time()

        if not self.kg:
            return {'status': 'error', 'message': 'No knowledge graph'}

        self._stats['analyses_run'] += 1

        graph_stats = self.kg.graph.get_stats()
        total_nodes = graph_stats.get('total_nodes', 0)

        if total_nodes == 0:
            return {'status': 'empty', 'message': 'Knowledge graph is empty'}

        type_patterns = self._analyze_type_relations(sample_size)
        cooccurrence = self._analyze_cooccurrence(sample_size)
        value_patterns = self._analyze_values(sample_size)

        elapsed = (time.time() - start_time) * 1000
        self._last_analysis = time.time()

        total_patterns = sum(len(p) for p in self._patterns.values())
        self._stats['patterns_discovered'] = total_patterns

        result = {
            'status': 'complete',
            'total_patterns': total_patterns,
            'type_patterns': {
                t: [p.to_dict() for p in patterns]
                for t, patterns in self._patterns.items()
            },
            'top_cooccurrences': dict(
                sorted(
                    [(k, dict(v.most_common(5)))
                     for k, v in self._relation_cooccurrence.items()],
                    key=lambda x: sum(x[1].values()),
                    reverse=True
                )[:10]
            ),
            'analysis_time_ms': round(elapsed, 1),
            'sample_size': sample_size,
            'graph_size': total_nodes
        }

        logger.learning(
            f"Pattern analysis complete: {total_patterns} patterns "
            f"in {elapsed:.0f}ms"
        )

        return result

    def _analyze_type_relations(self, sample_size: int) -> Dict:
        """Discover what relations are common for each entity type."""
        if not self.kg:
            return {}

        graph_stats = self.kg.graph.get_stats()
        node_types = graph_stats.get('node_types', {})

        for entity_type, count in node_types.items():
            if count < self._min_sample:
                continue

            nodes = self.kg.graph.search_nodes(
                "", limit=min(sample_size, count),
                node_type=entity_type
            )

            if len(nodes) < self._min_sample:
                continue

            relation_counts = Counter()
            for node in nodes:
                edges = self.kg.graph.get_edges_from(node.id)
                for edge in edges:
                    relation_counts[edge['relation']] += 1

            patterns = []
            for relation, rel_count in relation_counts.items():
                frequency = rel_count / len(nodes)
                if frequency >= self._min_frequency:
                    pattern = Pattern(
                        entity_type=entity_type,
                        relation=relation,
                        frequency=frequency,
                        examples=[n.label for n in nodes[:5]
                                  if any(e['relation'] == relation
                                         for e in self.kg.graph.get_edges_from(n.id))]
                    )
                    pattern.confidence = min(frequency * 1.2, 1.0)
                    pattern.sample_size = len(nodes)
                    patterns.append(pattern)

            patterns.sort(key=lambda p: p.frequency, reverse=True)
            self._patterns[entity_type] = patterns

        return self._patterns

    def _analyze_cooccurrence(self, sample_size: int) -> Dict:
        """Discover which relations tend to appear together."""
        if not self.kg:
            return {}

        self._relation_cooccurrence.clear()
        nodes = self.kg.graph.search_nodes("", limit=sample_size)

        for node in nodes:
            edges = self.kg.graph.get_edges_from(node.id)
            relations = [e['relation'] for e in edges]

            for i, rel_a in enumerate(relations):
                for rel_b in relations[i + 1:]:
                    self._relation_cooccurrence[rel_a][rel_b] += 1
                    self._relation_cooccurrence[rel_b][rel_a] += 1

        return self._relation_cooccurrence

    def _analyze_values(self, sample_size: int) -> Dict:
        """Discover common values for relations."""
        if not self.kg:
            return {}

        self._value_patterns.clear()
        nodes = self.kg.graph.search_nodes("", limit=sample_size)

        for node in nodes:
            edges = self.kg.graph.get_edges_from(node.id)
            for edge in edges:
                relation = edge['relation']
                target = edge.get('target_label', '')
                if target:
                    self._value_patterns[relation][target] += 1

        return self._value_patterns

    # ==========================================
    # PATTERN APPLICATION
    # ==========================================

    def predict_relations(self, entity: str,
                           entity_type: str = None) -> List[Dict]:
        """Predict what relations an entity should have."""
        self._stats['predictions_made'] += 1

        if not entity_type and self.kg:
            knowledge = self.kg.get_knowledge(entity)
            if knowledge.get('found'):
                entity_type = knowledge.get('type', 'concept')

        if not entity_type:
            entity_type = 'concept'

        predictions = []
        patterns = self._patterns.get(entity_type, [])

        for pattern in patterns:
            has_relation = False
            if self.kg:
                existing = self.kg.query(
                    subject=entity, relation=pattern.relation
                )
                has_relation = len(existing) > 0

            predictions.append({
                'relation': pattern.relation,
                'expected_frequency': pattern.frequency,
                'confidence': pattern.confidence,
                'already_has': has_relation,
                'is_gap': not has_relation and pattern.frequency > 0.5
            })

        predictions.sort(key=lambda p: p['confidence'], reverse=True)
        return predictions

    def identify_gaps(self, entity: str,
                       entity_type: str = None) -> List[Dict]:
        """Identify knowledge gaps for an entity."""
        predictions = self.predict_relations(entity, entity_type)
        gaps = [p for p in predictions if p.get('is_gap')]
        self._stats['gaps_identified'] += len(gaps)
        return gaps

    def suggest_learning_targets(self, limit: int = 10) -> List[Dict]:
        """Suggest what to learn next based on knowledge gaps."""
        if not self.kg:
            return []

        stats = self.kg.graph.get_stats()
        most_connected = stats.get('most_connected', [])

        suggestions = []
        for concept_info in most_connected[:50]:
            label = concept_info.get('label', '')
            if label:
                gaps = self.identify_gaps(label)
                if gaps:
                    suggestions.append({
                        'concept': label,
                        'gap_count': len(gaps),
                        'connections': concept_info.get('connections', 0),
                        'priority': len(gaps) * concept_info.get('connections', 1),
                        'missing_relations': [g['relation'] for g in gaps[:3]]
                    })

        suggestions.sort(key=lambda s: s['priority'], reverse=True)
        return suggestions[:limit]

    def get_common_values(self, relation: str,
                           limit: int = 10) -> List[Tuple[str, int]]:
        """Get most common values for a relation."""
        return self._value_patterns.get(relation, Counter()).most_common(limit)

    # ==========================================
    # STATS & PERSISTENCE
    # ==========================================

    def get_stats(self) -> Dict:
        """Get pattern learner statistics."""
        stats = self._stats.copy()
        stats['total_patterns'] = sum(
            len(p) for p in self._patterns.values()
        )
        stats['entity_types_analyzed'] = len(self._patterns)
        stats['last_analysis'] = self._last_analysis
        return stats

    def save_state(self) -> Dict:
        """Save patterns for persistence."""
        return {
            'patterns': {
                t: [p.to_dict() for p in patterns]
                for t, patterns in self._patterns.items()
            },
            'stats': self._stats.copy()
        }

    def load_state(self, state: Dict):
        """Restore patterns."""
        saved_stats = state.get('stats', {})
        for key, value in saved_stats.items():
            if key in self._stats:
                self._stats[key] = value
        logger.info("Pattern Learner state restored")

    def __repr__(self):
        total = sum(len(p) for p in self._patterns.values())
        return f"<PatternLearner: {total} patterns discovered>"