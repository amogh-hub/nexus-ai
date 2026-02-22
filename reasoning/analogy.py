"""
NEXUS AI - Analogical Reasoning Engine
=========================================
Finds structural similarities between concepts and domains
to transfer knowledge and generate insights.

Analogical reasoning is what allows humans to say:
  "The atom is like a solar system"
  "A CEO is like a ship's captain"
  "Democracy is like a marketplace of ideas"

NEXUS uses this to:
1. Explain unknown concepts via known ones
2. Transfer problem-solving strategies across domains
3. Generate hypotheses by structural mapping
4. Find deep connections between seemingly unrelated ideas

Example:
  Source: Heart → pumps → blood → through → veins
  Target: Pump  → moves → fluid → through → pipes
  Analogy: "The heart is like a pump" (structural match 0.91)
"""

import time
from typing import List, Dict, Optional, Tuple, Set
from dataclasses import dataclass, field

from utils.logger import get_logger

logger = get_logger("analogy")


# ==========================================
# DATA STRUCTURES
# ==========================================

@dataclass
class AnalogyMapping:
    """
    Represents a structural mapping between source and target domains.
    Each entry maps a source concept/relation to a target concept/relation.
    """
    source_domain: str
    target_domain: str
    concept_mappings: Dict[str, str] = field(default_factory=dict)   # source_concept -> target_concept
    relation_mappings: Dict[str, str] = field(default_factory=dict)  # source_relation -> target_relation
    structural_score: float = 0.0      # How well the structure maps (0-1)
    semantic_score: float = 0.0        # How semantically related they are (0-1)
    overall_score: float = 0.0
    explanation: str = ""
    is_valid: bool = False


@dataclass
class AnalogyResult:
    """Complete result of an analogy search or evaluation."""
    query: str
    source: str
    target: str
    mapping: AnalogyMapping
    natural_language: str       # Human-readable analogy statement
    confidence: float = 0.0
    reasoning_steps: List[str] = field(default_factory=list)
    examples: List[str] = field(default_factory=list)
    elapsed_ms: float = 0.0


# ==========================================
# ANALOGY ENGINE
# ==========================================

class AnalogyEngine:
    """
    Finds and evaluates analogies between concepts using
    structural mapping over the NEXUS knowledge graph.

    Approach:
    - Structure Mapping Theory (Gentner, 1983): analogies are
      about relational structure, not surface features.
    - Higher-order relations (relations between relations)
      score higher than first-order attribute matches.
    """

    # Relations that are most structurally significant for analogies
    STRUCTURAL_RELATIONS = {
        'causes', 'caused_by', 'leads_to', 'enables',
        'part_of', 'has_part', 'contains',
        'controls', 'regulated_by',
        'is_a', 'subclass_of',
        'similar_to', 'opposes',
        'created_by', 'used_for',
        'flows_through', 'transfers',
    }

    # Surface relations (less important for analogy strength)
    SURFACE_RELATIONS = {
        'has_property', 'has_color', 'has_size',
        'located_in', 'born_in', 'founded_in',
    }

    # Known strong analogies (curated seed library)
    ANALOGY_SEEDS = [
        ("heart", "pump", "The heart pumps blood like a pump moves fluid"),
        ("atom", "solar system", "Electrons orbit the nucleus like planets orbit the sun"),
        ("brain", "computer", "The brain processes information like a computer processes data"),
        ("blood", "river", "Blood flows through veins like water flows through a river"),
        ("economy", "ecosystem", "Businesses compete in an economy like organisms compete in an ecosystem"),
        ("democracy", "marketplace", "Ideas compete in democracy like goods compete in a marketplace"),
        ("gene", "blueprint", "Genes encode life like blueprints encode buildings"),
        ("memory", "library", "Memory stores knowledge like a library stores books"),
        ("immune system", "army", "The immune system defends the body like an army defends a nation"),
        ("language", "tool", "Language shapes thought like tools shape matter"),
        ("teacher", "gardener", "A teacher nurtures students like a gardener nurtures plants"),
        ("law", "grammar", "Laws govern behavior like grammar governs language"),
    ]

    def __init__(self, knowledge_graph=None):
        """
        Initialize the analogy engine.

        Args:
            knowledge_graph: The NEXUS KnowledgeGraph instance.
                             If None, operates in seed-only mode.
        """
        self.kg = knowledge_graph
        self._cache: Dict[str, AnalogyResult] = {}
        self._stats = {
            'analogies_found': 0,
            'analogies_evaluated': 0,
            'cache_hits': 0,
            'avg_score': 0.0,
            'total_time_ms': 0.0,
        }

        # Build seed index for fast lookup
        self._seed_index = self._build_seed_index()
        logger.info("AnalogyEngine initialized")

    def _build_seed_index(self) -> Dict[str, List[Tuple[str, str, str]]]:
        """Index seeds by both source and target for bidirectional lookup."""
        index = {}
        for src, tgt, desc in self.ANALOGY_SEEDS:
            for key in [src, tgt]:
                if key not in index:
                    index[key] = []
                index[key].append((src, tgt, desc))
        return index

    # ==========================================
    # PUBLIC API
    # ==========================================

    def find_analogies(self, concept: str, limit: int = 5) -> List[AnalogyResult]:
        """
        Find concepts that are analogous to the given concept.

        Args:
            concept: The source concept to find analogies for.
            limit:   Max number of analogies to return.

        Returns:
            List of AnalogyResult, sorted by score descending.

        Used by: core/engine.py (reasoning handler)
        """
        start = time.time()
        concept_lower = concept.lower().strip()
        results = []

        # 1. Check seed library first (fast)
        seed_results = self._search_seeds(concept_lower)
        results.extend(seed_results)

        # 2. Search knowledge graph structurally (if available)
        if self.kg and len(results) < limit:
            kg_results = self._search_kg_analogies(concept_lower, limit)
            results.extend(kg_results)

        # Deduplicate and sort
        seen_targets = set()
        unique_results = []
        for r in sorted(results, key=lambda x: x.confidence, reverse=True):
            if r.target not in seen_targets:
                seen_targets.add(r.target)
                unique_results.append(r)
            if len(unique_results) >= limit:
                break

        elapsed = (time.time() - start) * 1000
        for r in unique_results:
            r.elapsed_ms = elapsed

        self._stats['analogies_found'] += len(unique_results)
        self._stats['total_time_ms'] += elapsed

        logger.info(
            f"Found {len(unique_results)} analogies for '{concept}' "
            f"in {elapsed:.1f}ms"
        )
        return unique_results

    def evaluate_analogy(self, source: str, target: str) -> AnalogyResult:
        """
        Evaluate how strong the analogy is between source and target.

        Args:
            source: The source concept (e.g., "heart")
            target: The target concept (e.g., "pump")

        Returns:
            AnalogyResult with scoring and explanation.

        Used by: core/engine.py, reasoning/inference.py
        """
        start = time.time()
        cache_key = f"{source.lower()}::{target.lower()}"

        if cache_key in self._cache:
            self._stats['cache_hits'] += 1
            return self._cache[cache_key]

        self._stats['analogies_evaluated'] += 1

        # Build the mapping
        mapping = self._build_mapping(source.lower(), target.lower())

        # Generate natural language
        nl = self._generate_natural_language(source, target, mapping)

        # Build reasoning steps
        steps = self._build_reasoning_steps(source, target, mapping)

        result = AnalogyResult(
            query=f"How is '{source}' analogous to '{target}'?",
            source=source,
            target=target,
            mapping=mapping,
            natural_language=nl,
            confidence=mapping.overall_score,
            reasoning_steps=steps,
            examples=self._find_examples(source, target),
            elapsed_ms=(time.time() - start) * 1000,
        )

        self._cache[cache_key] = result

        # Update rolling average
        n = self._stats['analogies_evaluated']
        prev_avg = self._stats['avg_score']
        self._stats['avg_score'] = prev_avg + (mapping.overall_score - prev_avg) / n

        return result

    def explain_via_analogy(self, unknown_concept: str,
                             known_concept: str) -> str:
        """
        Explain an unknown concept by mapping it to a known concept.

        This is the pedagogical use of analogy:
          "I don't know what a 'transistor' is"
          "But I know what a 'switch' is"
          → Explain transistor in terms of a switch.

        Used by: nlp/generator.py
        """
        result = self.evaluate_analogy(unknown_concept, known_concept)

        if result.confidence < 0.3:
            return (
                f"'{unknown_concept}' and '{known_concept}' don't share "
                f"enough structural similarity to draw a clear analogy "
                f"(score: {result.confidence:.2f})."
            )

        lines = [result.natural_language, ""]

        if result.mapping.concept_mappings:
            lines.append("Structural correspondences:")
            for src_c, tgt_c in result.mapping.concept_mappings.items():
                lines.append(f"  • {src_c} ↔ {tgt_c}")

        if result.mapping.relation_mappings:
            lines.append("\nRelational correspondences:")
            for src_r, tgt_r in result.mapping.relation_mappings.items():
                lines.append(
                    f"  • '{src_r.replace('_', ' ')}' ↔ "
                    f"'{tgt_r.replace('_', ' ')}'"
                )

        if result.examples:
            lines.append(f"\nFor example: {result.examples[0]}")

        return "\n".join(lines)

    def find_analogical_solution(self, problem_domain: str,
                                  known_solution_domain: str) -> Dict:
        """
        Transfer a problem-solving strategy from one domain to another.

        Example:
          problem_domain = "controlling inflation"
          known_solution_domain = "controlling fire"
          → Fire is controlled by cutting off oxygen (fuel source).
          → Inflation might be controlled by cutting off its fuel (money supply).

        Used by: reasoning/problem_solver.py
        """
        result = self.evaluate_analogy(problem_domain, known_solution_domain)

        transfer = {
            'problem_domain': problem_domain,
            'solution_domain': known_solution_domain,
            'analogy_score': result.confidence,
            'analogy': result.natural_language,
            'transferred_strategies': [],
            'caveats': [],
        }

        if result.confidence < 0.25:
            transfer['caveats'].append(
                "Low analogy score — transferred strategies may not apply well."
            )

        # Get known strategies from the solution domain via KG
        if self.kg:
            kg_knowledge = self.kg.get_knowledge(known_solution_domain)
            for fact in kg_knowledge.get('facts_about', []):
                rel = fact.get('relation', '')
                if rel in ('used_for', 'enables', 'causes', 'leads_to'):
                    target_fact = fact.get('target', '')
                    # Map to the problem domain via concept mappings
                    mapped = result.mapping.concept_mappings.get(
                        target_fact, target_fact
                    )
                    transfer['transferred_strategies'].append({
                        'strategy': f"{rel.replace('_', ' ')} {target_fact}",
                        'transferred_as': f"{rel.replace('_', ' ')} {mapped}",
                        'confidence': result.confidence * fact.get('confidence', 0.8),
                    })

        if not transfer['transferred_strategies']:
            transfer['transferred_strategies'].append({
                'strategy': f"Identify the '{known_solution_domain}' mechanism",
                'transferred_as': f"Apply equivalent mechanism in '{problem_domain}'",
                'confidence': result.confidence * 0.6,
            })

        return transfer

    # ==========================================
    # INTERNAL - SEED SEARCH
    # ==========================================

    def _search_seeds(self, concept: str) -> List[AnalogyResult]:
        """Fast lookup in the curated seed library."""
        results = []
        seeds = self._seed_index.get(concept, [])

        for src, tgt, description in seeds:
            other = tgt if src == concept else src
            mapping = AnalogyMapping(
                source_domain=concept,
                target_domain=other,
                structural_score=0.85,
                semantic_score=0.80,
                overall_score=0.82,
                explanation=description,
                is_valid=True,
            )
            results.append(AnalogyResult(
                query=f"Analogies for '{concept}'",
                source=concept,
                target=other,
                mapping=mapping,
                natural_language=description,
                confidence=0.82,
                reasoning_steps=[
                    f"Found curated analogy: {description}",
                    "This analogy is structurally validated.",
                ],
            ))
        return results

    # ==========================================
    # INTERNAL - KNOWLEDGE GRAPH SEARCH
    # ==========================================

    def _search_kg_analogies(self, concept: str, limit: int) -> List[AnalogyResult]:
        """Find analogies by searching structural patterns in the KG."""
        if not self.kg:
            return []

        results = []
        try:
            # Get the concept's relational signature
            source_sig = self._get_relational_signature(concept)
            if not source_sig:
                return []

            # Find other concepts with similar signatures
            candidates = self._find_structural_candidates(concept, source_sig)

            for candidate, score in candidates[:limit * 2]:
                if candidate == concept:
                    continue
                mapping = self._build_mapping(concept, candidate)
                if mapping.overall_score >= 0.3:
                    nl = self._generate_natural_language(
                        concept, candidate, mapping
                    )
                    results.append(AnalogyResult(
                        query=f"Analogies for '{concept}'",
                        source=concept,
                        target=candidate,
                        mapping=mapping,
                        natural_language=nl,
                        confidence=mapping.overall_score,
                        reasoning_steps=self._build_reasoning_steps(
                            concept, candidate, mapping
                        ),
                    ))
        except Exception as e:
            logger.warning(f"KG analogy search error: {e}")

        return results

    def _get_relational_signature(self, concept: str) -> Dict[str, List[str]]:
        """
        Get the relational profile of a concept.
        Returns a dict of relation -> [target concepts].
        """
        if not self.kg:
            return {}

        knowledge = self.kg.get_knowledge(concept)
        if not knowledge.get('found'):
            return {}

        sig = {}
        for fact in knowledge.get('facts_about', []):
            rel = fact.get('relation', '')
            tgt = fact.get('target', '')
            if rel and tgt:
                if rel not in sig:
                    sig[rel] = []
                sig[rel].append(tgt)

        return sig

    def _find_structural_candidates(self, concept: str,
                                     source_sig: Dict) -> List[Tuple[str, float]]:
        """Find concepts that have similar relational structure."""
        if not self.kg or not source_sig:
            return []

        source_relations = set(source_sig.keys()) & self.STRUCTURAL_RELATIONS
        if not source_relations:
            return []

        # Search for concepts that share structural relations
        candidates = {}
        for relation in source_relations:
            try:
                nodes = self.kg.search(f"{concept} {relation}", limit=10)
                for node in nodes:
                    label = node.get('label', '')
                    if label and label != concept:
                        candidates[label] = candidates.get(label, 0) + 1
            except Exception:
                pass

        # Score by structural overlap
        scored = []
        for candidate, count in candidates.items():
            score = count / max(len(source_relations), 1)
            scored.append((candidate, min(score, 1.0)))

        return sorted(scored, key=lambda x: x[1], reverse=True)

    # ==========================================
    # INTERNAL - MAPPING BUILDER
    # ==========================================

    def _build_mapping(self, source: str, target: str) -> AnalogyMapping:
        """Build a structural mapping between source and target."""
        mapping = AnalogyMapping(
            source_domain=source,
            target_domain=target,
        )

        # Check seed library first
        cache_key_fwd = f"{source}::{target}"
        cache_key_rev = f"{target}::{source}"

        for key in [cache_key_fwd, cache_key_rev]:
            src_seed, tgt_seed = key.split("::")
            for s, t, desc in self.ANALOGY_SEEDS:
                if (s == src_seed and t == tgt_seed) or \
                   (s == tgt_seed and t == src_seed):
                    mapping.structural_score = 0.88
                    mapping.semantic_score = 0.82
                    mapping.overall_score = 0.85
                    mapping.explanation = desc
                    mapping.is_valid = True
                    return mapping

        if not self.kg:
            # Heuristic: if names are in the same category, moderate analogy
            mapping.structural_score = 0.3
            mapping.semantic_score = 0.3
            mapping.overall_score = 0.3
            mapping.explanation = (
                f"Potential structural similarity between '{source}' and '{target}'"
            )
            mapping.is_valid = False
            return mapping

        # KG-based structural mapping
        src_sig = self._get_relational_signature(source)
        tgt_sig = self._get_relational_signature(target)

        if not src_sig or not tgt_sig:
            mapping.structural_score = 0.2
            mapping.overall_score = 0.2
            mapping.is_valid = False
            return mapping

        # Compare relational structures
        src_rels = set(src_sig.keys())
        tgt_rels = set(tgt_sig.keys())

        shared_rels = src_rels & tgt_rels
        structural_rels = shared_rels & self.STRUCTURAL_RELATIONS
        surface_rels = shared_rels & self.SURFACE_RELATIONS

        # Structural score: weight structural relations heavily
        total_unique = len(src_rels | tgt_rels)
        if total_unique > 0:
            structural_overlap = (
                len(structural_rels) * 2.0 + len(surface_rels) * 0.5
            ) / (total_unique * 1.5)
            mapping.structural_score = min(structural_overlap, 1.0)
        else:
            mapping.structural_score = 0.0

        # Build concept mappings (align targets of same relations)
        for rel in structural_rels:
            src_targets = src_sig.get(rel, [])
            tgt_targets = tgt_sig.get(rel, [])
            for i, st in enumerate(src_targets):
                if i < len(tgt_targets):
                    mapping.concept_mappings[st] = tgt_targets[i]
            mapping.relation_mappings[rel] = rel  # Same relation maps to itself

        # Semantic score: from KG similarity
        try:
            sim = self.kg.find_similarities(source, target)
            mapping.semantic_score = sim.get('similarity_score', 0.3)
        except Exception:
            mapping.semantic_score = 0.3

        # Overall score: structural matters more than semantic
        mapping.overall_score = round(
            mapping.structural_score * 0.7 + mapping.semantic_score * 0.3, 3
        )
        mapping.is_valid = mapping.overall_score >= 0.35
        mapping.explanation = (
            f"'{source}' and '{target}' share {len(structural_rels)} structural "
            f"relation(s): {', '.join(list(structural_rels)[:3])}"
            if structural_rels else
            f"'{source}' and '{target}' have limited structural overlap"
        )

        return mapping

    # ==========================================
    # INTERNAL - LANGUAGE GENERATION
    # ==========================================

    def _generate_natural_language(self, source: str, target: str,
                                    mapping: AnalogyMapping) -> str:
        """Generate a natural language analogy statement."""
        score = mapping.overall_score

        if mapping.explanation and len(mapping.explanation) > 20:
            return mapping.explanation

        if score >= 0.8:
            qualifier = "strongly analogous to"
        elif score >= 0.6:
            qualifier = "similar in structure to"
        elif score >= 0.4:
            qualifier = "somewhat like"
        else:
            qualifier = "loosely comparable to"

        base = f"'{source.title()}' is {qualifier} '{target.title()}'."

        if mapping.relation_mappings:
            shared = list(mapping.relation_mappings.keys())[:2]
            rel_text = " and ".join(
                f'"{r.replace("_", " ")}"' for r in shared
            )
            base += f" Both share the {rel_text} relationship."

        return base

    def _build_reasoning_steps(self, source: str, target: str,
                                mapping: AnalogyMapping) -> List[str]:
        """Build transparent reasoning steps for the analogy."""
        steps = [
            f"Step 1: Analyze relational structure of '{source}'",
            f"Step 2: Analyze relational structure of '{target}'",
        ]

        if mapping.relation_mappings:
            shared = list(mapping.relation_mappings.keys())
            steps.append(
                f"Step 3: Found {len(shared)} shared structural relation(s): "
                + ", ".join(f"'{r}'" for r in shared[:4])
            )
        else:
            steps.append("Step 3: No direct structural relation overlap found")

        if mapping.concept_mappings:
            steps.append(
                f"Step 4: Mapped {len(mapping.concept_mappings)} concept pair(s)"
            )
        else:
            steps.append("Step 4: No direct concept mappings available")

        steps.append(
            f"Step 5: Structural score = {mapping.structural_score:.2f}, "
            f"Semantic score = {mapping.semantic_score:.2f}"
        )
        steps.append(
            f"Step 6: Overall analogy strength = {mapping.overall_score:.2f} "
            f"({'strong' if mapping.overall_score >= 0.7 else 'moderate' if mapping.overall_score >= 0.4 else 'weak'})"
        )

        return steps

    def _find_examples(self, source: str, target: str) -> List[str]:
        """Find concrete examples of the analogy in action."""
        examples = []

        # Check seed library for examples
        for s, t, desc in self.ANALOGY_SEEDS:
            if (source in [s, t]) or (target in [s, t]):
                examples.append(desc)

        if not examples:
            examples.append(
                f"Just as '{target}' performs its function through "
                f"its characteristic structure, so too does '{source}'."
            )

        return examples[:3]

    # ==========================================
    # STATE & STATS
    # ==========================================

    def get_stats(self) -> Dict:
        """
        Return engine statistics.

        Used by: core/engine.py, ui/app.py
        """
        return self._stats.copy()

    def get_seed_count(self) -> int:
        """Return the number of curated analogy seeds."""
        return len(self.ANALOGY_SEEDS)

    def add_analogy_seed(self, source: str, target: str,
                          description: str):
        """
        Add a new curated analogy to the seed library.

        Used by: learning/feedback_loop.py (user-confirmed analogies)
        """
        seed = (source.lower(), target.lower(), description)
        self.ANALOGY_SEEDS.append(seed)
        # Update index
        for key in [source.lower(), target.lower()]:
            if key not in self._seed_index:
                self._seed_index[key] = []
            self._seed_index[key].append(seed)
        logger.info(f"Added analogy seed: {source} ↔ {target}")

    def __repr__(self):
        return (
            f"<AnalogyEngine: {len(self.ANALOGY_SEEDS)} seeds, "
            f"{self._stats['analogies_found']} found, "
            f"{self._stats['analogies_evaluated']} evaluated>"
        )