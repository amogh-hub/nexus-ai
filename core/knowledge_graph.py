"""
NEXUS AI - Knowledge Graph API
==================================
High-level API for the knowledge graph.

COMPLETE REWRITE — every method aligns perfectly with
storage/graph_db.py. Every method referenced by any module
is implemented here.

Used by: core/engine.py, reasoning/logic_engine.py,
         reasoning/inference.py, breakthrough/grounded_generator.py,
         breakthrough/self_awareness.py, breakthrough/multi_hop_reasoner.py,
         breakthrough/hypothesis_engine.py, learning/continuous_trainer.py,
         learning/pattern_learner.py, learning/feedback_loop.py,
         knowledge/indexer.py, knowledge/validator.py
"""

from typing import Dict, List, Optional, Tuple
from collections import deque

import json
from datetime import datetime

from storage.graph_db import GraphDatabase, Node
from utils.logger import get_logger
from utils.config_loader import get_config

logger = get_logger("knowledge_graph")


def _ensure_graph_methods(graph: GraphDatabase) -> None:
    """
    Guarantee graph has search_nodes and update_access_count.
    Breakthrough and learning layers call kg.graph.search_nodes() directly;
    if an old/cached GraphDatabase is loaded, patch the instance so it never fails.
    """
    if not hasattr(graph, "search_nodes") or not callable(getattr(graph, "search_nodes", None)):

        def search_nodes(query: str, limit: int = 20) -> list:
            if not query or not query.strip():
                return []
            conn = graph._get_connection()
            pattern = f"%{query.strip().lower()}%"
            rows = conn.execute(
                "SELECT * FROM nodes WHERE label_lower LIKE ? ORDER BY label LIMIT ?",
                (pattern, limit),
            ).fetchall()
            return [
                Node(
                    id=row["id"],
                    label=row["label"],
                    node_type=row["node_type"],
                    confidence=row["confidence"],
                    source=row["source"],
                    properties=json.loads(row["properties"] or "{}"),
                    access_count=row["access_count"],
                    created_at=row["created_at"],
                    updated_at=row["updated_at"],
                )
                for row in rows
            ]

        graph.search_nodes = search_nodes
        logger.info("Patched graph.search_nodes (was missing on GraphDatabase)")

    if not hasattr(graph, "update_access_count") or not callable(getattr(graph, "update_access_count", None)):

        def update_access_count(node_id: int) -> None:
            now = datetime.now().isoformat()
            with graph._write_lock:
                conn = graph._get_connection()
                conn.execute(
                    "UPDATE nodes SET access_count = access_count + 1, updated_at = ? WHERE id = ?",
                    (now, node_id),
                )
                conn.commit()

        graph.update_access_count = update_access_count
        logger.info("Patched graph.update_access_count (was missing on GraphDatabase)")


class KnowledgeGraph:
    """
    High-level knowledge graph interface.

    Wraps GraphDatabase with domain-specific methods
    for knowledge management, querying, and reasoning.

    Every method that ANY module calls on KnowledgeGraph
    is implemented below.
    """

    def __init__(self, db_path: str = None):
        self.config = get_config()
        self.graph = GraphDatabase(db_path)
        _ensure_graph_methods(self.graph)
        logger.info(f"KnowledgeGraph initialized: {self.graph}")

    # ==========================================
    # KNOWLEDGE ADDITION
    # ==========================================

    def add_fact(self, subject: str, relation: str, obj: str,
                 confidence: float = 0.8, source: str = "",
                 subject_type: str = "concept",
                 obj_type: str = "concept") -> bool:
        """
        Add a fact (triple) to the knowledge graph.

        Used by: knowledge/indexer.py, learning/feedback_loop.py,
                 core/engine.py
        """
        if not subject or not relation or not obj:
            return False

        subject = subject.strip()
        obj = obj.strip()
        relation = relation.strip().lower().replace(' ', '_')

        # Add both nodes
        source_id = self.graph.add_node(
            subject, subject_type, confidence, source
        )
        target_id = self.graph.add_node(
            obj, obj_type, confidence, source
        )

        if source_id < 0 or target_id < 0:
            return False

        # Add edge
        edge_id = self.graph.add_edge(
            source_id, target_id, relation, confidence, source
        )

        return edge_id >= 0

    def get_fact(self, subject: str, relation: str) -> Optional[Dict]:
        """
        Get the first stored fact for a subject+relation pair.
        Used for conflict detection before adding new facts.
        Returns dict with 'object' and 'confidence', or None if not found.
        """
        results = self.query(subject=subject, relation=relation)
        if results:
            r = results[0]
            return {
                'object': r.get('object', ''),
                'confidence': r.get('confidence', 0.5),
                'source': r.get('source', '')
            }
        return None

    def add_definition(self, concept: str, definition: str,
                        confidence: float = 0.9,
                        source: str = "") -> bool:
        """Add a definition for a concept."""
        return self.add_fact(
            concept, 'defined_as', definition,
            confidence, source, 'concept', 'definition'
        )

    def add_category(self, concept: str, category: str,
                      confidence: float = 0.8,
                      source: str = "") -> bool:
        """Add a category/classification for a concept."""
        return self.add_fact(
            concept, 'belongs_to', category,
            confidence, source
        )

    # ==========================================
    # QUERYING
    # ==========================================

    def query(self, subject: str = None, relation: str = None,
              obj: str = None) -> List[Dict]:
        """
        Query the knowledge graph for matching facts.

        Supports:
        - query(subject="Einstein", relation="born_in")
        - query(subject="Einstein", relation="born_in", obj="Germany")
        - query(relation="capital_of", obj="France")

        Used by: reasoning/logic_engine.py, reasoning/inference.py,
                 reasoning/problem_solver.py, core/engine.py,
                 breakthrough/grounded_generator.py
        """
        results = []

        try:
            if subject:
                node = self.graph.find_node(subject)
                if not node:
                    return results

                edges = self.graph.get_edges_from(node.id)

                for edge in edges:
                    match = True

                    if relation and edge['relation'] != relation:
                        match = False

                    if obj:
                        target_label = edge.get('target_label', '').lower()
                        if target_label != obj.lower():
                            # Try partial match
                            if obj.lower() not in target_label and target_label not in obj.lower():
                                match = False

                    if match:
                        results.append({
                            'subject': subject,
                            'relation': edge['relation'],
                            'object': edge.get('target_label', ''),
                            'confidence': edge.get('confidence', 0.5),
                            'source': edge.get('source', '')
                        })

            elif relation and obj:
                # Find subjects with this relation pointing to obj
                obj_node = self.graph.find_node(obj)
                if obj_node:
                    edges = self.graph.get_edges_to(obj_node.id, relation)
                    for edge in edges:
                        results.append({
                            'subject': edge.get('source_label', ''),
                            'relation': relation,
                            'object': obj,
                            'confidence': edge.get('confidence', 0.5),
                            'source': edge.get('source', '')
                        })

            elif relation:
                # This is expensive — search all edges with this relation
                # Limited by the graph_db implementation
                pass

        except Exception as e:
            logger.error(f"Query error: {e}")

        # Sort by confidence descending
        results.sort(key=lambda r: r.get('confidence', 0), reverse=True)
        return results

    def search(self, query: str, limit: int = 20) -> List[Dict]:
        """
        Search for concepts matching a query string.

        Used by: core/engine.py, ui/app.py
        """
        if not query:
            return []

        search_fn = getattr(self.graph, "search_nodes", None)
        if not callable(search_fn):
            logger.warning(
                "GraphDatabase.search_nodes missing; returning empty search. "
                "Restart the app after updating storage/graph_db.py."
            )
            return []
        nodes = search_fn(query, limit=limit)
        return [n.to_dict() for n in nodes]

    # ==========================================
    # KNOWLEDGE RETRIEVAL
    # ==========================================

    def get_knowledge(self, concept: str) -> Dict:
        """
        Get comprehensive knowledge about a concept.

        Returns everything NEXUS knows about a concept:
        - Definition
        - Type
        - Categories
        - All facts where concept is the subject
        - All facts where concept is the object
        - Access count

        Used by: core/engine.py, reasoning/problem_solver.py,
                 reasoning/inference.py, reasoning/logic_engine.py,
                 breakthrough/grounded_generator.py,
                 breakthrough/self_awareness.py,
                 breakthrough/multi_hop_reasoner.py,
                 learning/pattern_learner.py,
                 knowledge/validator.py
        """
        node = self.graph.find_node(concept)

        if not node:
            return {
                'found': False,
                'concept': concept
            }

        # Update access count (if method exists; added in graph_db for compatibility)
        update_count = getattr(self.graph, "update_access_count", None)
        if callable(update_count):
            update_count(node.id)

        # Get all outgoing edges
        edges_from = self.graph.get_edges_from(node.id)

        # Get all incoming edges
        edges_to = self.graph.get_edges_to(node.id)

        # Parse edges into structured knowledge
        definition = None
        categories = []
        facts_about = []

        for edge in edges_from:
            rel = edge['relation']
            target = edge.get('target_label', '')
            conf = edge.get('confidence', 0.5)

            if rel == 'defined_as' and target:
                definition = target
            elif rel == 'belongs_to' and target:
                categories.append(target)
            elif target:
                facts_about.append({
                    'relation': rel,
                    'target': target,
                    'confidence': conf,
                    'source': edge.get('source', '')
                })

        # Facts where this concept is referenced
        facts_referencing = [
            {
                'source': edge.get('source_label', ''),
                'relation': edge['relation'],
                'confidence': edge.get('confidence', 0.5)
            }
            for edge in edges_to
        ]

        return {
            'found': True,
            'concept': node.label,
            'type': node.node_type,
            'definition': definition,
            'categories': categories,
            'facts_about': facts_about,
            'facts_referencing': facts_referencing,
            'related_count': len(edges_from) + len(edges_to),
            'confidence': node.confidence,
            'access_count': node.access_count,
            'primary_source': getattr(node, 'source', '') or ''
        }

    # ==========================================
    # CONNECTION & SIMILARITY
    # ==========================================

    def find_connection(self, concept_a: str, concept_b: str,
                         max_depth: int = 5) -> Dict:
        """
        Find a path between two concepts using BFS.

        Used by: core/engine.py, reasoning/inference.py,
                 reasoning/problem_solver.py,
                 breakthrough/multi_hop_reasoner.py
        """
        node_a = self.graph.find_node(concept_a)
        node_b = self.graph.find_node(concept_b)

        if not node_a or not node_b:
            return {
                'connected': False,
                'concept_a': concept_a,
                'concept_b': concept_b,
                'reason': 'One or both concepts not found'
            }

        if node_a.id == node_b.id:
            return {
                'connected': True,
                'concept_a': concept_a,
                'concept_b': concept_b,
                'path': [],
                'path_length': 0,
                'explanation': f"{concept_a} is the same as {concept_b}"
            }

        # BFS
        visited = set()
        queue = deque()
        queue.append((node_a.id, []))
        visited.add(node_a.id)

        while queue:
            current_id, path = queue.popleft()

            if len(path) >= max_depth:
                continue

            edges = self.graph.get_edges_from(current_id)

            for edge in edges:
                target_id = edge['target_id']

                if target_id == node_b.id:
                    # Found connection
                    final_path = path + [{
                        'label': edge.get('target_label', ''),
                        'relation': edge['relation'],
                        'confidence': edge.get('confidence', 0.5)
                    }]

                    explanation_parts = [concept_a]
                    for step in final_path:
                        rel = step['relation'].replace('_', ' ')
                        explanation_parts.append(
                            f"--[{rel}]--> {step['label']}"
                        )

                    return {
                        'connected': True,
                        'concept_a': concept_a,
                        'concept_b': concept_b,
                        'path': final_path,
                        'path_length': len(final_path),
                        'explanation': ' '.join(explanation_parts)
                    }

                if target_id not in visited:
                    visited.add(target_id)
                    new_path = path + [{
                        'label': edge.get('target_label', ''),
                        'relation': edge['relation'],
                        'confidence': edge.get('confidence', 0.5)
                    }]
                    queue.append((target_id, new_path))

            # Also check incoming edges (bidirectional search)
            incoming = self.graph.get_edges_to(current_id)
            for edge in incoming:
                source_id = edge['source_id']
                if source_id == node_b.id:
                    final_path = path + [{
                        'label': edge.get('source_label', ''),
                        'relation': edge['relation'],
                        'confidence': edge.get('confidence', 0.5)
                    }]
                    return {
                        'connected': True,
                        'concept_a': concept_a,
                        'concept_b': concept_b,
                        'path': final_path,
                        'path_length': len(final_path),
                        'explanation': f"Connected via {len(final_path)} steps"
                    }

                if source_id not in visited:
                    visited.add(source_id)
                    new_path = path + [{
                        'label': edge.get('source_label', ''),
                        'relation': edge['relation'],
                        'confidence': edge.get('confidence', 0.5)
                    }]
                    queue.append((source_id, new_path))

        return {
            'connected': False,
            'concept_a': concept_a,
            'concept_b': concept_b,
            'reason': f'No path found within {max_depth} hops'
        }

    def find_similarities(self, concept_a: str,
                           concept_b: str) -> Dict:
        """
        Find similarities between two concepts.

        Used by: core/engine.py, reasoning/proof.py
        """
        ka = self.get_knowledge(concept_a)
        kb = self.get_knowledge(concept_b)

        if not ka.get('found') or not kb.get('found'):
            return {
                'similarity_score': 0.0,
                'shared_categories': [],
                'common_connections': [],
                'concept_a': concept_a,
                'concept_b': concept_b
            }

        # Shared categories
        cats_a = set(ka.get('categories', []))
        cats_b = set(kb.get('categories', []))
        shared_cats = sorted(cats_a & cats_b)

        # Shared targets (things both concepts relate to)
        targets_a = set(
            f.get('target', '') for f in ka.get('facts_about', [])
            if f.get('target')
        )
        targets_b = set(
            f.get('target', '') for f in kb.get('facts_about', [])
            if f.get('target')
        )
        common_targets = sorted(targets_a & targets_b)

        # Shared relations (same relation types)
        rels_a = set(
            f.get('relation', '') for f in ka.get('facts_about', [])
        )
        rels_b = set(
            f.get('relation', '') for f in kb.get('facts_about', [])
        )
        shared_rels = sorted(rels_a & rels_b)

        # Calculate similarity score
        all_items = (
            cats_a | cats_b | targets_a | targets_b | rels_a | rels_b
        )
        shared_items = (
            (cats_a & cats_b) | (targets_a & targets_b) | (rels_a & rels_b)
        )

        score = len(shared_items) / max(len(all_items), 1)

        return {
            'similarity_score': round(min(score, 1.0), 3),
            'shared_categories': shared_cats,
            'common_connections': [{'label': t} for t in common_targets],
            'shared_relations': shared_rels,
            'concept_a': concept_a,
            'concept_b': concept_b,
            'facts_a': len(ka.get('facts_about', [])),
            'facts_b': len(kb.get('facts_about', []))
        }

    # ==========================================
    # KNOWLEDGE GAPS
    # ==========================================

    def get_knowledge_gaps(self, concept: str) -> Dict:
        """
        Identify knowledge gaps for a concept.

        Used by: breakthrough/self_awareness.py
        """
        knowledge = self.get_knowledge(concept)

        if not knowledge.get('found'):
            return {
                'concept': concept,
                'gaps': [f"'{concept}' not found in knowledge base"],
                'completeness': 0.0
            }

        gaps = []
        has_relations = set(
            f.get('relation', '') for f in knowledge.get('facts_about', [])
        )

        # Expected relations based on entity type
        type_expectations = {
            'person': [
                'born_in', 'born_on', 'is_a', 'known_for',
                'nationality', 'occupation'
            ],
            'place': [
                'located_in', 'is_a', 'has_population',
                'part_of', 'known_for'
            ],
            'organization': [
                'founded_in', 'located_in', 'is_a',
                'known_for', 'type_of'
            ],
            'concept': [
                'defined_as', 'is_a', 'related_to', 'part_of'
            ],
            'event': [
                'occurred_in', 'located_in', 'caused_by', 'is_a'
            ]
        }

        node_type = knowledge.get('type', 'concept')
        expected = type_expectations.get(
            node_type, type_expectations['concept']
        )

        for rel in expected:
            if rel not in has_relations:
                gaps.append(f"Missing: {rel.replace('_', ' ')}")

        if not knowledge.get('definition'):
            gaps.append("Missing: definition")

        if not knowledge.get('categories'):
            gaps.append("Missing: categories/classification")

        total_expected = len(expected) + 2  # +2 for definition and categories
        total_has = len(has_relations) + (
            1 if knowledge.get('definition') else 0
        ) + (1 if knowledge.get('categories') else 0)

        completeness = round(
            total_has / max(total_expected, 1), 2
        )

        return {
            'concept': concept,
            'type': node_type,
            'gaps': gaps,
            'completeness': min(completeness, 1.0),
            'total_facts': len(knowledge.get('facts_about', []))
        }

    # ==========================================
    # RELATED CONCEPTS
    # ==========================================

    def get_related_concepts(self, concept: str,
                              limit: int = 20) -> List[Dict]:
        """
        Get concepts related to the given concept.

        Used by: reasoning/problem_solver.py
        """
        node = self.graph.find_node(concept)
        if not node:
            return []

        related = []
        seen = set()

        # Outgoing edges
        edges_from = self.graph.get_edges_from(node.id)
        for edge in edges_from:
            label = edge.get('target_label', '')
            if label and label.lower() not in seen:
                seen.add(label.lower())
                related.append({
                    'label': label,
                    'relation': edge['relation'],
                    'direction': 'outgoing',
                    'confidence': edge.get('confidence', 0.5)
                })

        # Incoming edges
        edges_to = self.graph.get_edges_to(node.id)
        for edge in edges_to:
            label = edge.get('source_label', '')
            if label and label.lower() not in seen:
                seen.add(label.lower())
                related.append({
                    'label': label,
                    'relation': edge['relation'],
                    'direction': 'incoming',
                    'confidence': edge.get('confidence', 0.5)
                })

        related.sort(key=lambda r: r['confidence'], reverse=True)
        return related[:limit]

    # ==========================================
    # UTILITIES
    # ==========================================

    def get_stats(self) -> Dict:
        """Get knowledge graph statistics."""
        return self.graph.get_stats()

    def close(self):
        """Close the knowledge graph."""
        self.graph.close()

    def __repr__(self):
        stats = self.graph.get_stats()
        return (
            f"<KnowledgeGraph: {stats['total_nodes']} concepts, "
            f"{stats['total_edges']} facts>"
        )