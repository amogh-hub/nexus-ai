"""
NEXUS AI - Natural Language Response Generator v3.0 (REVOLUTIONARY)
======================================================================
Generates rich, transparent, human-readable responses from knowledge graph results.

Every response:
- Shows WHAT it knows and HOW it knows it
- Filters noise (Wikipedia meta-categories removed)
- Produces natural sentences, not raw lists
- Includes confidence and source context
"""

import random
from typing import Dict, List, Optional, Any
from datetime import datetime

from utils.logger import get_logger

logger = get_logger("generator")

# Wikipedia internal categories that are noise (not actual knowledge categories)
WIKI_META_CATEGORY_PATTERNS = {
    'all articles', 'wikipedia articles', 'articles with', 'webarchive',
    'cs1 ', 'use dmy', 'use mdy', 'short description', 'pages using',
    'commons category', 'wikidata', 'infobox', 'articles lacking',
    'articles needing', 'articles to be', 'dead external links',
    'all orphaned', 'orphaned articles', 'articles with dead',
    'articles with permanently', 'articles containing',
    'articles with unsourced', 'articles with disputed',
    'good articles', 'featured articles', 'all stub',
    'year of birth', 'year of death', 'living people',
    'english-language', 'british english', 'american english',
    'potentially dated', 'potentially biased', 'vague or ambiguous',
    'date of birth', 'disambiguation'
}


def _filter_categories(categories: List[str]) -> List[str]:
    """Filter out Wikipedia internal meta-categories, keeping real ones."""
    cleaned = []
    for cat in categories:
        cat_lower = cat.lower()
        if any(pat in cat_lower for pat in WIKI_META_CATEGORY_PATTERNS):
            continue
        # Also skip very long/complex categories (likely meta)
        if len(cat) > 80:
            continue
        # Skip categories with many digits (year-based meta cats)
        if sum(c.isdigit() for c in cat) > 6:
            continue
        cleaned.append(cat)
    return cleaned[:6]  # Max 6 categories


def _natural_relation(rel: str) -> str:
    """Convert relation key to natural language."""
    NATURAL = {
        'is_a': 'is a',
        'part_of': 'is part of',
        'has_part': 'contains',
        'subclass_of': 'is a type of',
        'instance_of': 'is an instance of',
        'located_in': 'is located in',
        'born_in': 'was born in',
        'born_on': 'was born on',
        'died_in': 'died in',
        'died_on': 'died on',
        'capital_of': 'is the capital of',
        'created_by': 'was created by',
        'discovered_by': 'was discovered by',
        'invented_by': 'was invented by',
        'developed_by': 'was developed by',
        'founded_in': 'was founded in',
        'founded_by': 'was founded by',
        'used_for': 'is used for',
        'caused_by': 'is caused by',
        'leads_to': 'leads to',
        'related_to': 'is related to',
        'defined_as': 'is defined as',
        'has_property': 'has the property',
        'has_population': 'has a population of',
        'has_area': 'has an area of',
        'has_height': 'has a height of',
        'belongs_to': 'belongs to',
        'also_known_as': 'is also known as',
        'member_of': 'is a member of',
        'similar_to': 'is similar to',
        'opposes': 'opposes',
        'requires': 'requires',
        'spoken_in': 'is spoken in',
        'occurred_in': 'occurred in',
        'example_of': 'is an example of',
        'nationality': 'has nationality',
        'occupation': 'works as',
        'known_for': 'is known for',
        'type_of': 'is a type of',
    }
    return NATURAL.get(rel, rel.replace('_', ' '))


class ResponseGenerator:
    """
    Generates natural language responses from structured data.
    Revolutionary: transparent, grounded, never fabricates.
    """

    def __init__(self):
        self._response_count = 0
        logger.info("Response Generator v3.0 initialized")

    def generate(self, query_result: Dict, parsed_query: Dict = None) -> str:
        """Main response generation method."""
        self._response_count += 1
        result_type = query_result.get('type', 'unknown')

        try:
            if result_type == 'definition':
                return self._generate_definition(query_result)
            elif result_type == 'factual':
                return self._generate_factual(query_result)
            elif result_type == 'knowledge_bundle':
                return self._generate_knowledge_bundle(query_result)
            elif result_type == 'comparison':
                return self._generate_comparison(query_result)
            elif result_type == 'connection':
                return self._generate_connection(query_result)
            elif result_type == 'list':
                return self._generate_list(query_result)
            elif result_type == 'not_found':
                return self._generate_not_found(query_result)
            elif result_type == 'greeting':
                return self._generate_greeting(query_result)
            elif result_type == 'gratitude':
                return "You're welcome! What else would you like to know?"
            elif result_type == 'farewell':
                return "Goodbye! I'll keep learning while you're away."
            elif result_type == 'help':
                return self._generate_help()
            elif result_type == 'stats':
                return self._generate_stats(query_result)
            elif result_type == 'learning_status':
                return self._generate_learning_status(query_result)
            elif result_type == 'verification':
                return self._generate_verification(query_result)
            elif result_type == 'error':
                return "I had trouble processing that. Could you rephrase?"
            elif result_type == 'confirmation':
                return query_result.get('response', 'Got it!')
            else:
                return self._generate_generic(query_result)
        except Exception as e:
            logger.error(f"Response generation error: {e}")
            return "I had trouble formulating a response. Please try again."

    # ==========================================
    # KNOWLEDGE BUNDLE — The main response type
    # ==========================================

    def _generate_knowledge_bundle(self, result: Dict) -> str:
        """Generate a rich, informative knowledge response."""
        subject = result.get('subject', 'Unknown')
        knowledge = result.get('knowledge', {})

        if not knowledge.get('found'):
            return self._generate_not_found(result)

        parts = []

        # Header: subject as title
        parts.append(f"**{subject}**")

        # Definition — lead with it if available
        definition = knowledge.get('definition', '')
        facts = knowledge.get('facts_about', [])

        if definition:
            # Clean up definition
            defn = definition.strip()
            # Truncate very long definitions for display
            if len(defn) > 400:
                defn = defn[:400].rsplit(' ', 1)[0] + '...'
            if not defn.endswith('.') and not defn.endswith('...'):
                defn += '.'
            parts.append(defn)
        elif facts:
            # No definition stored — synthesize a brief summary from top facts
            is_a_facts = [f for f in facts if f.get('relation') in ('is_a', 'type_of', 'instance_of')]
            if is_a_facts:
                top = is_a_facts[0]
                parts.append(f"{subject.title()} is {top.get('target', 'a known concept')}.")

        # Type context
        entity_type = knowledge.get('type', 'concept')
        if entity_type not in ('concept', 'person') and entity_type:
            parts.append(f"**Type:** {entity_type.title()}")

        # Categories — filtered (no Wikipedia meta-categories)
        raw_categories = knowledge.get('categories', [])
        categories = _filter_categories(raw_categories)
        if categories:
            parts.append(f"**Categories:** {', '.join(categories)}")

        # Key facts — group by relation, show meaningfully
        facts = knowledge.get('facts_about', [])
        # Filter out facts that are too long (likely sentences misextracted as facts)
        useful_facts = [
            f for f in facts
            if f.get('relation') not in ('defined_as', 'belongs_to')
            and f.get('target', '')
            and len(f.get('target', '')) < 120
        ]

        if useful_facts:
            parts.append("**Key Facts:**")
            # Group by relation for cleaner display
            grouped: Dict[str, list] = {}
            for fact in useful_facts:
                rel = fact.get('relation', 'related_to')
                grouped.setdefault(rel, []).append(fact)

            shown = 0
            for rel, rel_facts in grouped.items():
                if shown >= 8:
                    break
                rel_nat = _natural_relation(rel)
                for fact in rel_facts[:2]:
                    if shown >= 8:
                        break
                    obj = fact.get('target', fact.get('object', ''))
                    conf = fact.get('confidence', 0.8)
                    conf_str = f" _{int(conf * 100)}%_" if conf < 0.75 else ""
                    parts.append(f"• {subject} {rel_nat} **{obj}**{conf_str}")
                    shown += 1

        # Coverage + Source footer
        total = knowledge.get('related_count', 0)
        primary_source = knowledge.get('primary_source', '').strip()
        overall_confidence = result.get('confidence', knowledge.get('confidence', 0.8))

        footer_parts = []
        if primary_source:
            readable_src = primary_source.replace('wikipedia_continuous', 'Wikipedia')
            readable_src = readable_src.replace('wikipedia:', 'Wikipedia: ')
            readable_src = readable_src.replace('user_correction', '✏️ User correction')
            footer_parts.append(f"Source: {readable_src}")
        if total:
            footer_parts.append(f"{total} related facts")

        # Confidence badge
        if overall_confidence >= 0.9:
            conf_badge = "🟢 High confidence"
        elif overall_confidence >= 0.7:
            conf_badge = "🟡 Medium confidence"
        else:
            conf_badge = "🔴 Low confidence"
        footer_parts.append(conf_badge)

        if footer_parts:
            parts.append("---")
            parts.append("_" + " · ".join(footer_parts) + "_")

        return '\n'.join(parts)

    # ==========================================
    # FACTUAL RESPONSE
    # ==========================================

    def _generate_factual(self, result: Dict) -> str:
        """Generate a direct factual answer."""
        subject = result.get('subject', '')
        relation = result.get('relation', '')
        answers = result.get('answers', [])
        confidence = result.get('confidence', 0.8)

        if not answers:
            return self._generate_not_found(result)

        rel_nat = _natural_relation(relation) if relation else 'is related to'
        answer = answers[0]

        if len(answers) == 1:
            response = f"**{subject}** {rel_nat} **{answer}**."
        else:
            answer_list = ', '.join(f"**{a}**" for a in answers[:5])
            response = f"**{subject}** {rel_nat} {answer_list}."

        # Append proof steps if available
        proof = result.get('proof', {})
        if proof and proof.get('steps'):
            steps = proof['steps']
            if steps:
                response += f"\n\n_Derived from {len(steps)} reasoning step(s)._"

        return response

    # ==========================================
    # DEFINITION RESPONSE
    # ==========================================

    def _generate_definition(self, result: Dict) -> str:
        subject = result.get('subject', 'Unknown')
        definition = result.get('definition')
        categories = _filter_categories(result.get('categories', []))
        confidence = result.get('confidence', 1.0)

        if definition:
            response = f"**{subject}** is {definition}"
            if not response.endswith('.'):
                response += '.'
        elif result.get('facts'):
            facts = result['facts']
            response = f"Here's what I know about **{subject}**:\n"
            for fact in facts[:5]:
                rel = _natural_relation(fact.get('relation', 'related_to'))
                obj = fact.get('object', fact.get('target', ''))
                response += f"• {rel.capitalize()} **{obj}**\n"
        else:
            return self._generate_not_found(result)

        if categories:
            response += f"\n\n_Classified as: {', '.join(categories)}_"

        return response

    # ==========================================
    # NOT FOUND RESPONSE
    # ==========================================

    def _generate_not_found(self, result: Dict) -> str:
        subject = result.get('subject', 'that topic')
        suggestions = result.get('suggestions', [])
        message = result.get('message', '')

        response = f"I don't have information about **{subject}** yet."
        if message:
            response = message

        response += f"\n\nI can try to learn about it from Wikipedia. Would you like me to look it up?"

        if suggestions:
            response += "\n\n**Did you mean:**"
            for s in suggestions[:3]:
                response += f"\n• {s}"

        return response

    # ==========================================
    # COMPARISON RESPONSE
    # ==========================================

    def _generate_comparison(self, result: Dict) -> str:
        subject_a = result.get('subject_a', '')
        subject_b = result.get('subject_b', '')
        similarities = result.get('similarities', {})
        path = result.get('connection_path')

        response = f"## Comparing {subject_a} and {subject_b}\n\n"

        shared_cats = similarities.get('shared_categories', [])
        filtered_cats = _filter_categories(shared_cats)
        if filtered_cats:
            response += "**In Common:**\n"
            for cat in filtered_cats[:5]:
                response += f"• Both relate to **{cat}**\n"
            response += "\n"

        common = similarities.get('common_connections', [])
        if common:
            response += "**Shared Connections:**\n"
            for conn in common[:5]:
                response += f"• Both connected to **{conn.get('label', 'unknown')}**\n"
            response += "\n"

        if path and path.get('connected'):
            response += "**Connection Path:**\n"
            response += path.get('explanation', 'Connected through knowledge graph')
            response += "\n\n"

        score = similarities.get('similarity_score', 0)
        if score > 0.7:
            response += f"_These concepts are **highly related** (similarity: {score:.0%})_"
        elif score > 0.3:
            response += f"_These concepts have **moderate** similarity ({score:.0%})_"
        else:
            response += f"_These concepts have **limited** direct connection ({score:.0%})_"

        if not shared_cats and not common:
            response += "\n\nI don't have enough information to compare these in detail yet. I can try to learn about them."

        return response

    # ==========================================
    # CONNECTION RESPONSE
    # ==========================================

    def _generate_connection(self, result: Dict) -> str:
        connection = result.get('connection', {})

        if not connection.get('connected'):
            ca = connection.get('concept_a', '?')
            cb = connection.get('concept_b', '?')
            return (f"I couldn't find a direct connection between **{ca}** and **{cb}** "
                    f"within {connection.get('reason', 'my current knowledge')}.")

        response = (
            f"## {connection.get('concept_a')} ↔ "
            f"{connection.get('concept_b')}\n\n"
        )
        response += f"**Path ({connection.get('path_length', '?')} steps):**\n"

        path = connection.get('path', [])
        if path:
            for step in path:
                rel = _natural_relation(step.get('relation', 'related_to'))
                response += f"→ {rel} **{step.get('label', '?')}**\n"

        explanation = connection.get('explanation', '')
        if explanation:
            response += f"\n_{explanation}_"

        return response

    # ==========================================
    # LIST RESPONSE
    # ==========================================

    def _generate_list(self, result: Dict) -> str:
        subject = result.get('subject', 'items')
        items = result.get('items', [])

        if not items:
            return self._generate_not_found(result)

        response = f"**{subject.title()}:**\n"
        for i, item in enumerate(items[:15], 1):
            if isinstance(item, dict):
                label = item.get('label', item.get('name', str(item)))
            else:
                label = str(item)
            response += f"{i}. {label}\n"

        if len(items) > 15:
            response += f"_...and {len(items) - 15} more_"

        return response

    # ==========================================
    # GREETING
    # ==========================================

    def _generate_greeting(self, result: Dict) -> str:
        fact_count = result.get('fact_count', 0)
        fact_str = f" I currently know **{fact_count:,}** facts." if fact_count else ""

        return (
            f"Hello! I'm **NEXUS AI**, a self-learning knowledge engine that continuously learns from Wikipedia.{fact_str}\n\n"
            f"I reason over structured knowledge — I never make things up.\n\n"
            f"You can ask me:\n"
            f"• Questions about any topic (\"What is quantum physics?\")\n"
            f"• To explain concepts (\"Explain DNA\")\n"
            f"• To compare things (\"Compare DNA and RNA\")\n"
            f"• To find connections between ideas (\"How are Einstein and quantum physics related?\")\n"
            f"• About my learning progress (\"Show stats\")"
        )

    # ==========================================
    # HELP
    # ==========================================

    def _generate_help(self) -> str:
        return (
            "## What I Can Do\n\n"
            "I'm **NEXUS AI** — a transparent knowledge engine that shows its work.\n\n"
            "**Ask me anything:**\n"
            "• \"What is [topic]?\" — Get a knowledge summary\n"
            "• \"Who invented [thing]?\" — Factual lookup\n"
            "• \"Compare [A] and [B]\" — Find similarities & differences\n"
            "• \"How are [A] and [B] related?\" — Find connections\n"
            "• \"Show stats\" — See what I know\n\n"
            "**I'm different because:**\n"
            "• Every answer is grounded in facts, not guesses\n"
            "• I show confidence levels and sources\n"
            "• I learn continuously from Wikipedia\n"
            "• I run locally — your data never leaves your machine"
        )

    # ==========================================
    # STATS
    # ==========================================

    def _generate_stats(self, result: Dict) -> str:
        stats = result.get('stats', {})

        # Self-assessment
        if 'self_assessment' in stats:
            sa = stats['self_assessment']
            return (
                f"## Self-Assessment\n\n"
                f"**Overall Health:** {sa.get('overall_health', 'N/A')}\n"
                f"**Knowledge Depth:** {sa.get('knowledge_depth', 'N/A')}\n"
                f"**Confidence Calibration:** {sa.get('calibration', 'N/A')}\n\n"
                f"_{sa.get('summary', '')}_"
            )

        # Hypotheses
        if 'hypotheses' in stats:
            hyps = stats['hypotheses']
            if hyps:
                response = "## Discovered Patterns\n\n"
                for h in hyps[:5]:
                    response += f"• **{h.get('hypothesis', '')}** "
                    response += f"_(confidence: {h.get('confidence', 0):.0%})_\n"
                return response

        # Regular stats
        graph = stats.get('graph', {})
        learning = stats.get('learning', {})
        engine = stats.get('engine', {})

        nodes = graph.get('total_nodes', 0)
        edges = graph.get('total_edges', 0)
        queries = engine.get('queries_processed', 0)

        response = "## NEXUS Knowledge Stats\n\n"
        response += f"**Knowledge Graph:**\n"
        response += f"• Concepts: **{nodes:,}**\n"
        response += f"• Facts: **{edges:,}**\n\n"

        if queries:
            response += f"**Session:** {queries:,} queries processed\n\n"

        wiki_stats = learning.get('wikipedia', {})
        if wiki_stats:
            fetched = wiki_stats.get('articles_fetched', 0)
            response += f"**Learning:** {fetched:,} Wikipedia articles studied\n"

        response += "\n_Computed locally. No data sent to the cloud._"
        return response

    # ==========================================
    # LEARNING STATUS
    # ==========================================

    def _generate_learning_status(self, result: Dict) -> str:
        learning = result.get('learning', {})
        articles = result.get('recent_articles', [])

        response = "## Learning Status\n\n"

        status = learning.get('status', 'unknown')
        response += f"**Status:** {'🟢 Active' if status == 'active' else '⭕ Inactive'}\n"

        wiki = learning.get('wikipedia', {})
        if wiki:
            response += f"**Articles studied:** {wiki.get('articles_fetched', 0):,}\n"
            response += f"**Facts extracted:** {wiki.get('facts_extracted', 0):,}\n"

        if articles:
            response += "\n**Recent learning:**\n"
            for article in articles[-8:]:
                response += f"• {article}\n"

        return response

    # ==========================================
    # VERIFICATION
    # ==========================================

    def _generate_verification(self, result: Dict) -> str:
        subject = result.get('subject', '')
        relation = result.get('relation', '')
        obj = result.get('object', '')
        verified = result.get('verified', False)
        confidence = result.get('confidence', 0.5)

        rel_nat = _natural_relation(relation) if relation else 'relates to'

        if verified:
            response = f"✅ **Confirmed:** **{subject}** {rel_nat} **{obj}**."
        else:
            response = f"❓ I cannot confirm that **{subject}** {rel_nat} **{obj}**."

        response += f"\n_Confidence: {confidence:.0%}_"

        proof = result.get('proof', {})
        if proof and proof.get('steps'):
            response += f"\n_Based on {len(proof['steps'])} reasoning steps._"

        return response

    # ==========================================
    # GENERIC FALLBACK
    # ==========================================

    def _generate_generic(self, result: Dict) -> str:
        response = result.get('response', '')
        if response:
            return response

        subject = result.get('subject', '')
        if subject:
            return f"I have limited information about **{subject}**."

        return "I wasn't sure how to answer that. Try asking \"What is [topic]?\" or \"Who invented [thing]?\""

    def get_stats(self) -> Dict:
        return {'responses_generated': self._response_count}

    def __repr__(self):
        return f"<ResponseGenerator v3.0: {self._response_count} generated>"
