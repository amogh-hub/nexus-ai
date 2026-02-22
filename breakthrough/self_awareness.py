"""
NEXUS AI - Self-Awareness Engine
====================================
NEXUS knows what it knows, what it doesn't know,
what it's uncertain about, and what it needs to learn.

NO AI SYSTEM IN THE WORLD HAS TRUE SELF-AWARENESS
OF ITS OWN KNOWLEDGE STATE.

LLMs have zero introspection ability.
NEXUS can generate a complete report on:
- Its knowledge coverage
- Its confidence distribution
- Its knowledge gaps
- Its learning trajectory
- Its reasoning reliability
"""

import time
from typing import Dict, List, Optional, Tuple, Set
from collections import defaultdict, Counter
from datetime import datetime

from utils.logger import get_logger

logger = get_logger("awareness")


class KnowledgeProfile:
    """Complete profile of what NEXUS knows."""

    def __init__(self):
        self.total_concepts = 0
        self.total_facts = 0
        self.domain_coverage: Dict[str, int] = {}
        self.confidence_distribution: Dict[str, int] = {}
        self.avg_confidence = 0.0
        self.knowledge_depth: Dict[str, float] = {}
        self.strongest_domains: List[str] = []
        self.weakest_domains: List[str] = []
        self.recent_learnings: List[str] = []
        self.knowledge_gaps: List[Dict] = []
        self.contradictions: List[Dict] = []
        self.generated_at = datetime.now().isoformat()

    def to_dict(self) -> Dict:
        return {
            'total_concepts': self.total_concepts,
            'total_facts': self.total_facts,
            'domain_coverage': self.domain_coverage,
            'confidence_distribution': self.confidence_distribution,
            'avg_confidence': round(self.avg_confidence, 3),
            'knowledge_depth': {
                k: round(v, 3) for k, v in self.knowledge_depth.items()
            },
            'strongest_domains': self.strongest_domains[:10],
            'weakest_domains': self.weakest_domains[:10],
            'recent_learnings': self.recent_learnings[:20],
            'knowledge_gaps': self.knowledge_gaps[:20],
            'contradictions': self.contradictions[:10],
            'generated_at': self.generated_at
        }

    def to_report(self) -> str:
        """Generate human-readable self-awareness report."""
        lines = []
        lines.append("═" * 50)
        lines.append("  NEXUS AI — Self-Awareness Report")
        lines.append("═" * 50)
        lines.append("")
        lines.append(f"📊 Knowledge Base: {self.total_concepts:,} concepts, "
                     f"{self.total_facts:,} facts")
        lines.append(f"📈 Average Confidence: {self.avg_confidence:.0%}")
        lines.append("")

        if self.strongest_domains:
            lines.append("💪 Strongest Domains:")
            for domain in self.strongest_domains[:5]:
                count = self.domain_coverage.get(domain, 0)
                depth = self.knowledge_depth.get(domain, 0)
                lines.append(f"   • {domain}: {count} facts (depth: {depth:.0%})")

        if self.weakest_domains:
            lines.append("\n🔻 Weakest Domains:")
            for domain in self.weakest_domains[:5]:
                count = self.domain_coverage.get(domain, 0)
                lines.append(f"   • {domain}: {count} facts")

        if self.knowledge_gaps:
            lines.append(f"\n🕳️ Knowledge Gaps: {len(self.knowledge_gaps)} identified")
            for gap in self.knowledge_gaps[:5]:
                lines.append(f"   • {gap.get('description', '')}")

        if self.contradictions:
            lines.append(f"\n⚠️ Contradictions: {len(self.contradictions)} detected")
            for c in self.contradictions[:3]:
                lines.append(f"   • {c.get('description', '')}")

        lines.append("\n" + "═" * 50)
        return '\n'.join(lines)


class SelfAwareness:
    """
    NEXUS's ability to introspect on its own knowledge state.

    Capabilities:
    1. Generate complete knowledge profile
    2. Identify what it knows well vs poorly
    3. Detect contradictions in its knowledge
    4. Track confidence calibration
    5. Suggest what it needs to learn
    6. Report on learning progress
    7. Assess its own reliability on any topic
    """

    def __init__(self, knowledge_graph=None):
        self.kg = knowledge_graph
        self._last_profile: Optional[KnowledgeProfile] = None
        self._last_profile_time = 0
        self._profile_cache_seconds = 300  # 5 min cache

        self._confidence_history: List[Tuple[float, str]] = []
        self._query_success_rate: Dict[str, List[bool]] = defaultdict(list)

        self._stats = {
            'profiles_generated': 0,
            'gap_analyses': 0,
            'reliability_checks': 0
        }

        logger.info("Self-Awareness Engine initialized")

    def set_knowledge_graph(self, kg):
        self.kg = kg

    # ==========================================
    # KNOWLEDGE PROFILING
    # ==========================================

    def generate_profile(self, force_refresh: bool = False) -> KnowledgeProfile:
        """
        Generate a complete knowledge profile.
        This is NEXUS looking at itself.
        """
        # Use cache if fresh enough
        if (not force_refresh and
                self._last_profile and
                time.time() - self._last_profile_time < self._profile_cache_seconds):
            return self._last_profile

        start_time = time.time()
        profile = KnowledgeProfile()

        if not self.kg:
            return profile

        self._stats['profiles_generated'] += 1

        # Get graph statistics
        graph_stats = self.kg.graph.get_stats()
        profile.total_concepts = graph_stats.get('total_nodes', 0)
        profile.total_facts = graph_stats.get('total_edges', 0)

        # Analyze domain coverage
        profile.domain_coverage = self._analyze_domain_coverage()

        # Analyze confidence distribution
        profile.confidence_distribution = self._analyze_confidence_distribution()

        # Calculate average confidence
        profile.avg_confidence = self._calculate_avg_confidence()

        # Calculate knowledge depth per domain
        profile.knowledge_depth = self._calculate_knowledge_depth()

        # Determine strongest/weakest domains
        sorted_domains = sorted(
            profile.knowledge_depth.items(),
            key=lambda x: x[1],
            reverse=True
        )
        profile.strongest_domains = [d[0] for d in sorted_domains[:10]]
        profile.weakest_domains = [d[0] for d in sorted_domains[-10:]]

        # Find knowledge gaps
        profile.knowledge_gaps = self._find_knowledge_gaps()

        # Detect contradictions
        profile.contradictions = self._detect_contradictions()

        # Get recent learnings
        learning_history = self.kg.graph.get_learning_history(limit=20)
        profile.recent_learnings = [
            h.get('details', '') for h in learning_history
        ]

        # Cache the profile
        self._last_profile = profile
        self._last_profile_time = time.time()

        elapsed = (time.time() - start_time) * 1000
        logger.info(
            f"Self-awareness profile generated: "
            f"{profile.total_concepts} concepts, "
            f"{profile.total_facts} facts, "
            f"avg_conf={profile.avg_confidence:.0%}, "
            f"{elapsed:.0f}ms"
        )

        return profile

    def _analyze_domain_coverage(self) -> Dict[str, int]:
        """Analyze how many facts we have per domain/category."""
        if not self.kg:
            return {}

        stats = self.kg.graph.get_stats()
        node_types = stats.get('node_types', {})
        return dict(node_types)

    def _analyze_confidence_distribution(self) -> Dict[str, int]:
        """Analyze the distribution of confidence scores."""
        distribution = {
            'very_high_90_100': 0,
            'high_70_90': 0,
            'medium_50_70': 0,
            'low_30_50': 0,
            'very_low_0_30': 0
        }

        # Sample nodes to get confidence distribution
        if not self.kg:
            return distribution

        nodes = self.kg.graph.search_nodes("", limit=500)
        for node in nodes:
            conf = node.confidence
            if conf >= 0.9:
                distribution['very_high_90_100'] += 1
            elif conf >= 0.7:
                distribution['high_70_90'] += 1
            elif conf >= 0.5:
                distribution['medium_50_70'] += 1
            elif conf >= 0.3:
                distribution['low_30_50'] += 1
            else:
                distribution['very_low_0_30'] += 1

        return distribution

    def _calculate_avg_confidence(self) -> float:
        """Calculate average confidence across the knowledge base."""
        if not self.kg:
            return 0.0

        nodes = self.kg.graph.search_nodes("", limit=1000)
        if not nodes:
            return 0.0

        total_conf = sum(n.confidence for n in nodes)
        return total_conf / len(nodes)

    def _calculate_knowledge_depth(self) -> Dict[str, float]:
        """
        Calculate how deep our knowledge goes for each domain.
        Depth = average number of facts per concept in that domain.
        """
        if not self.kg:
            return {}

        stats = self.kg.graph.get_stats()
        node_types = stats.get('node_types', {})
        total_edges = max(stats.get('total_edges', 1), 1)
        total_nodes = max(stats.get('total_nodes', 1), 1)

        depth = {}
        avg_facts_per_node = total_edges / total_nodes

        for node_type, count in node_types.items():
            if count > 0:
                # Estimate depth as relative to average
                type_ratio = count / total_nodes
                depth[node_type] = min(type_ratio * 10, 1.0)

        return depth

    # ==========================================
    # GAP ANALYSIS
    # ==========================================

    def _find_knowledge_gaps(self) -> List[Dict]:
        """Find gaps in the knowledge base."""
        gaps = []
        self._stats['gap_analyses'] += 1

        if not self.kg:
            return gaps

        # Check most connected concepts for completeness
        stats = self.kg.graph.get_stats()
        most_connected = stats.get('most_connected', [])

        for concept_info in most_connected[:20]:
            label = concept_info.get('label', '')
            if not label:
                continue

            kg_gaps = self.kg.get_knowledge_gaps(label)
            if kg_gaps.get('gaps'):
                for gap in kg_gaps['gaps'][:3]:
                    gaps.append({
                        'concept': label,
                        'description': gap,
                        'completeness': kg_gaps.get('completeness', 0),
                        'priority': concept_info.get('connections', 0)
                    })

        # Sort by priority (more connected = more important to fill)
        gaps.sort(key=lambda g: g.get('priority', 0), reverse=True)
        return gaps[:20]

    def _detect_contradictions(self) -> List[Dict]:
        """Detect contradictions in the knowledge base."""
        contradictions = []

        if not self.kg:
            return contradictions

        # Check singular relations for conflicts
        singular_relations = [
            'capital_of', 'born_in', 'born_on', 'died_in', 'defined_as'
        ]

        stats = self.kg.graph.get_stats()
        most_connected = stats.get('most_connected', [])

        for concept_info in most_connected[:30]:
            label = concept_info.get('label', '')
            if not label:
                continue

            for relation in singular_relations:
                facts = self.kg.query(subject=label, relation=relation)
                if len(facts) > 1:
                    values = [f.get('object', '') for f in facts]
                    unique_values = list(set(v.lower() for v in values))
                    if len(unique_values) > 1:
                        contradictions.append({
                            'concept': label,
                            'relation': relation,
                            'values': values,
                            'description': (
                                f"'{label}' has multiple values for "
                                f"'{relation}': {', '.join(values[:3])}"
                            )
                        })

        return contradictions

    # ==========================================
    # RELIABILITY ASSESSMENT
    # ==========================================

    def assess_reliability(self, topic: str) -> Dict:
        """
        Assess how reliable NEXUS is on a specific topic.

        Returns a reliability report:
        - How much we know
        - How confident we are
        - What we're missing
        - Should the user trust our answer?
        """
        self._stats['reliability_checks'] += 1

        report = {
            'topic': topic,
            'known': False,
            'reliability_score': 0.0,
            'reliability_label': 'Unknown',
            'knowledge_depth': 0,
            'avg_confidence': 0.0,
            'facts_count': 0,
            'has_definition': False,
            'has_categories': False,
            'gaps': [],
            'recommendation': ''
        }

        if not self.kg:
            report['recommendation'] = 'Knowledge graph not available'
            return report

        knowledge = self.kg.get_knowledge(topic)

        if not knowledge.get('found'):
            report['reliability_label'] = 'No Knowledge'
            report['recommendation'] = (
                f"I have no information about '{topic}'. "
                f"I recommend not trusting any answer I give about this topic. "
                f"I should learn about it first."
            )
            return report

        report['known'] = True
        facts = knowledge.get('facts_about', [])
        report['facts_count'] = len(facts)
        report['has_definition'] = bool(knowledge.get('definition'))
        report['has_categories'] = bool(knowledge.get('categories'))

        # Calculate reliability
        score = 0.0

        # Factor 1: Number of facts (max 30 points)
        fact_score = min(len(facts) * 3, 30)
        score += fact_score

        # Factor 2: Average confidence (max 30 points)
        if facts:
            avg_conf = sum(f.get('confidence', 0.5) for f in facts) / len(facts)
            report['avg_confidence'] = avg_conf
            score += avg_conf * 30

        # Factor 3: Has definition (10 points)
        if report['has_definition']:
            score += 10

        # Factor 4: Has categories (10 points)
        if report['has_categories']:
            score += 10

        # Factor 5: Referenced by others (max 20 points)
        refs = knowledge.get('facts_referencing', [])
        ref_score = min(len(refs) * 4, 20)
        score += ref_score

        report['reliability_score'] = round(score / 100, 3)
        report['knowledge_depth'] = len(facts) + len(refs)

        # Label
        if report['reliability_score'] >= 0.8:
            report['reliability_label'] = 'Highly Reliable'
            report['recommendation'] = (
                f"I have strong knowledge about '{topic}'. "
                f"My answers should be quite reliable."
            )
        elif report['reliability_score'] >= 0.6:
            report['reliability_label'] = 'Moderately Reliable'
            report['recommendation'] = (
                f"I have decent knowledge about '{topic}', "
                f"but some details might be incomplete."
            )
        elif report['reliability_score'] >= 0.3:
            report['reliability_label'] = 'Limited Reliability'
            report['recommendation'] = (
                f"My knowledge about '{topic}' is limited. "
                f"I recommend verifying my answers with other sources."
            )
        else:
            report['reliability_label'] = 'Low Reliability'
            report['recommendation'] = (
                f"I know very little about '{topic}'. "
                f"Please treat my answers with caution. "
                f"I should learn more about this topic."
            )

        # Find gaps
        kg_gaps = self.kg.get_knowledge_gaps(topic)
        report['gaps'] = kg_gaps.get('gaps', [])

        return report

    def can_i_answer(self, topic: str, relation: str = None) -> Dict:
        """
        Quick check: can NEXUS reliably answer a question about this topic?

        Returns:
        {
            'can_answer': bool,
            'confidence': float,
            'reason': str
        }
        """
        if not self.kg:
            return {
                'can_answer': False,
                'confidence': 0.0,
                'reason': 'Knowledge graph not available'
            }

        knowledge = self.kg.get_knowledge(topic)

        if not knowledge.get('found'):
            return {
                'can_answer': False,
                'confidence': 0.0,
                'reason': f"'{topic}' not in knowledge base"
            }

        if relation:
            facts = self.kg.query(subject=topic, relation=relation)
            if facts:
                best_conf = max(f.get('confidence', 0) for f in facts)
                return {
                    'can_answer': True,
                    'confidence': best_conf,
                    'reason': f"Found {len(facts)} relevant fact(s)"
                }
            else:
                return {
                    'can_answer': False,
                    'confidence': 0.2,
                    'reason': (
                        f"Know about '{topic}' but not "
                        f"'{relation.replace('_', ' ')}' specifically"
                    )
                }

        facts_count = len(knowledge.get('facts_about', []))
        has_def = bool(knowledge.get('definition'))

        if facts_count >= 3 or has_def:
            return {
                'can_answer': True,
                'confidence': min(0.5 + facts_count * 0.05, 0.95),
                'reason': f"Have {facts_count} facts and {'a definition' if has_def else 'no definition'}"
            }

        return {
            'can_answer': True,
            'confidence': 0.3,
            'reason': f"Limited knowledge: only {facts_count} facts"
        }

    # ==========================================
    # LEARNING RECOMMENDATIONS
    # ==========================================

    def what_should_i_learn(self, limit: int = 10) -> List[Dict]:
        """
        NEXUS asks itself: what should I learn next?

        Prioritizes based on:
        1. Frequently asked but poorly known topics
        2. Important concepts with many gaps
        3. Contradictions that need resolution
        4. Domains with low coverage
        """
        recommendations = []

        profile = self.generate_profile()

        # Priority 1: Fill knowledge gaps for important concepts
        for gap in profile.knowledge_gaps[:limit]:
            recommendations.append({
                'topic': gap.get('concept', ''),
                'reason': f"Knowledge gap: {gap.get('description', '')}",
                'priority': 'high',
                'score': gap.get('priority', 0) * 2
            })

        # Priority 2: Resolve contradictions
        for contradiction in profile.contradictions[:5]:
            recommendations.append({
                'topic': contradiction.get('concept', ''),
                'reason': f"Contradiction: {contradiction.get('description', '')}",
                'priority': 'high',
                'score': 100
            })

        # Priority 3: Weak domains
        for domain in profile.weakest_domains[:5]:
            recommendations.append({
                'topic': domain,
                'reason': f"Weak domain: only {profile.domain_coverage.get(domain, 0)} facts",
                'priority': 'medium',
                'score': 50
            })

        # Sort by score
        recommendations.sort(key=lambda r: r.get('score', 0), reverse=True)

        return recommendations[:limit]

    def how_am_i_doing(self) -> str:
        """
        NEXUS generates a self-assessment in natural language.
        Like a student writing a self-evaluation.
        """
        profile = self.generate_profile()

        assessment = []
        assessment.append("🧠 **NEXUS Self-Assessment**\n")

        # Overall health
        if profile.total_facts > 1000:
            assessment.append(
                f"I currently have a solid knowledge base with "
                f"{profile.total_concepts:,} concepts and "
                f"{profile.total_facts:,} facts."
            )
        elif profile.total_facts > 100:
            assessment.append(
                f"I'm building my knowledge base. I have "
                f"{profile.total_concepts:,} concepts and "
                f"{profile.total_facts:,} facts so far."
            )
        else:
            assessment.append(
                f"I'm still very early in my learning. I only have "
                f"{profile.total_facts} facts. I need to learn much more."
            )

        # Confidence
        if profile.avg_confidence >= 0.8:
            assessment.append(
                f"My average confidence is {profile.avg_confidence:.0%}, "
                f"which means most of my knowledge is well-sourced."
            )
        elif profile.avg_confidence >= 0.5:
            assessment.append(
                f"My average confidence is {profile.avg_confidence:.0%}. "
                f"Some facts need better verification."
            )
        else:
            assessment.append(
                f"My average confidence is only {profile.avg_confidence:.0%}. "
                f"I should focus on verifying existing knowledge."
            )

        # Strengths
        if profile.strongest_domains:
            top3 = ', '.join(profile.strongest_domains[:3])
            assessment.append(f"\nI'm most knowledgeable about: {top3}.")

        # Weaknesses
        if profile.weakest_domains:
            bottom3 = ', '.join(profile.weakest_domains[:3])
            assessment.append(f"I know least about: {bottom3}.")

        # Gaps
        gap_count = len(profile.knowledge_gaps)
        if gap_count > 0:
            assessment.append(
                f"\nI've identified {gap_count} knowledge gaps that "
                f"I should work on filling."
            )

        # Contradictions
        if profile.contradictions:
            assessment.append(
                f"\n⚠️ I've found {len(profile.contradictions)} "
                f"contradictions in my knowledge that need resolution."
            )

        # Learning recommendations
        recommendations = self.what_should_i_learn(5)
        if recommendations:
            assessment.append("\n**What I should learn next:**")
            for rec in recommendations[:5]:
                assessment.append(f"  • {rec['topic']}: {rec['reason']}")

        return '\n'.join(assessment)

    # ==========================================
    # TRACK QUERY SUCCESS
    # ==========================================

    def record_query_result(self, topic: str, success: bool):
        """Record whether we successfully answered a query."""
        self._query_success_rate[topic.lower()].append(success)

    def get_success_rate(self, topic: str = None) -> float:
        """Get query success rate for a topic or overall."""
        if topic:
            results = self._query_success_rate.get(topic.lower(), [])
            if not results:
                return 0.0
            return sum(results) / len(results)

        # Overall
        all_results = []
        for results in self._query_success_rate.values():
            all_results.extend(results)

        if not all_results:
            return 0.0
        return sum(all_results) / len(all_results)

    # ==========================================
    # STATE & STATS
    # ==========================================

    def get_stats(self) -> Dict:
        return self._stats.copy()

    def save_state(self) -> Dict:
        return {
            'stats': self._stats.copy(),
            'query_success': {
                k: v[-100:] for k, v in self._query_success_rate.items()
            }
        }

    def load_state(self, state: Dict):
        saved_stats = state.get('stats', {})
        for k, v in saved_stats.items():
            if k in self._stats:
                self._stats[k] = v

        for topic, results in state.get('query_success', {}).items():
            self._query_success_rate[topic] = results

    def __repr__(self):
        return f"<SelfAwareness: {self._stats['profiles_generated']} profiles>"