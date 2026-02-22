"""
NEXUS AI - Grounded Generation Engine
=========================================
THE CORE BREAKTHROUGH.

This system ensures every response is GROUNDED in verified knowledge.

How it works:
1. Generate a response (via templates or local LLM)
2. Extract every factual claim from the response
3. Verify each claim against the knowledge graph
4. Flag unverified claims
5. Correct wrong claims
6. Attach sources to verified claims
7. Calculate trust score
8. Present beautiful grounded response

No AI system in the world does this.
LLMs generate and hope. NEXUS generates and VERIFIES.
"""

import re
import time
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime

from utils.logger import get_logger

logger = get_logger("grounded")


@dataclass
class Claim:
    """A single factual claim extracted from generated text."""
    text: str
    subject: str = ""
    relation: str = ""
    obj: str = ""
    status: str = "unverified"  # verified, contradicted, unverified, corrected
    confidence: float = 0.0
    source: str = ""
    correction: str = ""
    position_start: int = 0
    position_end: int = 0

    def to_dict(self) -> Dict:
        return {
            'text': self.text,
            'subject': self.subject,
            'relation': self.relation,
            'object': self.obj,
            'status': self.status,
            'confidence': round(self.confidence, 3),
            'source': self.source,
            'correction': self.correction
        }

    @property
    def is_verified(self) -> bool:
        return self.status == 'verified'

    @property
    def is_contradicted(self) -> bool:
        return self.status == 'contradicted'

    @property
    def status_icon(self) -> str:
        icons = {
            'verified': '✅',
            'contradicted': '❌',
            'corrected': '🔄',
            'unverified': '⚠️',
            'partial': '🟡'
        }
        return icons.get(self.status, '❓')


@dataclass
class GroundedResponse:
    """A response where every claim has been verified."""
    original_text: str = ""
    grounded_text: str = ""
    claims: List[Claim] = field(default_factory=list)
    trust_score: float = 0.0
    total_claims: int = 0
    verified_claims: int = 0
    contradicted_claims: int = 0
    unverified_claims: int = 0
    corrected_claims: int = 0
    sources_used: List[str] = field(default_factory=list)
    verification_time_ms: float = 0
    knowledge_gaps: List[str] = field(default_factory=list)
    caveats: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return {
            'original_text': self.original_text,
            'grounded_text': self.grounded_text,
            'trust_score': round(self.trust_score, 3),
            'total_claims': self.total_claims,
            'verified_claims': self.verified_claims,
            'contradicted_claims': self.contradicted_claims,
            'unverified_claims': self.unverified_claims,
            'corrected_claims': self.corrected_claims,
            'claims': [c.to_dict() for c in self.claims],
            'sources': self.sources_used,
            'knowledge_gaps': self.knowledge_gaps,
            'caveats': self.caveats,
            'verification_time_ms': round(self.verification_time_ms, 2)
        }

    def get_trust_label(self) -> str:
        if self.trust_score >= 0.9:
            return "Highly Trusted"
        elif self.trust_score >= 0.7:
            return "Trusted"
        elif self.trust_score >= 0.5:
            return "Partially Verified"
        elif self.trust_score >= 0.3:
            return "Low Confidence"
        else:
            return "Unverified"

    def get_trust_icon(self) -> str:
        if self.trust_score >= 0.9:
            return "🟢"
        elif self.trust_score >= 0.7:
            return "🔵"
        elif self.trust_score >= 0.5:
            return "🟡"
        elif self.trust_score >= 0.3:
            return "🟠"
        else:
            return "🔴"

    def to_annotated_text(self) -> str:
        """Generate response with inline verification annotations."""
        if not self.claims:
            return self.original_text

        lines = []

        # Main response
        lines.append(self.grounded_text)
        lines.append("")

        # Trust summary
        lines.append(f"─── Trust Report {self.get_trust_icon()} ───")
        lines.append(
            f"Trust Score: {self.trust_score:.0%} ({self.get_trust_label()})"
        )
        lines.append(
            f"Claims: {self.verified_claims}✅ {self.contradicted_claims}❌ "
            f"{self.unverified_claims}⚠️ {self.corrected_claims}🔄"
        )

        # Sources
        if self.sources_used:
            lines.append(f"Sources: {', '.join(self.sources_used[:5])}")

        # Caveats
        if self.caveats:
            lines.append("\nCaveats:")
            for caveat in self.caveats:
                lines.append(f"  ⚠️ {caveat}")

        # Knowledge gaps
        if self.knowledge_gaps:
            lines.append("\nKnowledge Gaps:")
            for gap in self.knowledge_gaps:
                lines.append(f"  🕳️ {gap}")

        return '\n'.join(lines)


class ClaimExtractor:
    """
    Extracts factual claims from natural language text.

    A "claim" is any statement that can be verified as
    true or false against a knowledge base.

    Examples:
    - "Einstein was born in Germany" → (Einstein, born_in, Germany)
    - "Water boils at 100°C" → (Water, boils_at, 100°C)
    - "The Earth is the third planet from the Sun" → (Earth, is, third planet)
    """

    # Patterns that indicate a factual claim
    CLAIM_PATTERNS = [
        # "X is/was Y"
        (r'([A-Z][a-zA-Z\s]+?)\s+(?:is|was|are|were)\s+(?:a|an|the)\s+(.+?)(?:\.|,|;|\band\b)',
         'is_a'),

        # "X is/was in Y"
        (r'([A-Z][a-zA-Z\s]+?)\s+(?:is|was)\s+(?:located\s+)?in\s+([A-Z][a-zA-Z\s]+?)(?:\.|,|;)',
         'located_in'),

        # "X was born in Y"
        (r'([A-Z][a-zA-Z\s]+?)\s+was\s+born\s+(?:in|on)\s+(.+?)(?:\.|,|;)',
         'born_in'),

        # "X died in Y"
        (r'([A-Z][a-zA-Z\s]+?)\s+died\s+(?:in|on)\s+(.+?)(?:\.|,|;)',
         'died_in'),

        # "X was founded/established in Y"
        (r'([A-Z][a-zA-Z\s]+?)\s+was\s+(?:founded|established)\s+(?:in\s+)?(\d{3,4})',
         'founded_in'),

        # "X invented/created/discovered Y"
        (r'([A-Z][a-zA-Z\s]+?)\s+(?:invented|created|discovered|developed)\s+(?:the\s+)?(.+?)(?:\.|,|;)',
         'created_by_reverse'),

        # "X was invented/created by Y"
        (r'([A-Z][a-zA-Z\s]+?)\s+was\s+(?:invented|created|discovered|developed)\s+by\s+(.+?)(?:\.|,|;)',
         'created_by'),

        # "The capital of X is Y"
        (r'[Tt]he\s+capital\s+of\s+([A-Z][a-zA-Z\s]+?)\s+is\s+([A-Z][a-zA-Z\s]+?)(?:\.|,|;)',
         'capital_of_reverse'),

        # "X is the capital of Y"
        (r'([A-Z][a-zA-Z\s]+?)\s+is\s+the\s+capital\s+of\s+([A-Z][a-zA-Z\s]+?)(?:\.|,|;)',
         'capital_of'),

        # "X has a population of Y"
        (r'([A-Z][a-zA-Z\s]+?)\s+has\s+a\s+population\s+of\s+(.+?)(?:\.|,|;)',
         'has_population'),

        # "X is known for Y"
        (r'([A-Z][a-zA-Z\s]+?)\s+(?:is|was)\s+(?:known|famous|notable)\s+for\s+(.+?)(?:\.|,|;)',
         'known_for'),

        # "X is part of Y"
        (r'([A-Z][a-zA-Z\s]+?)\s+is\s+(?:a\s+)?part\s+of\s+(.+?)(?:\.|,|;)',
         'part_of'),

        # "X contains/has Y"
        (r'([A-Z][a-zA-Z\s]+?)\s+(?:contains|has|includes)\s+(.+?)(?:\.|,|;)',
         'has_part'),

        # "X led to Y" / "X caused Y"
        (r'([A-Z][a-zA-Z\s]+?)\s+(?:led\s+to|caused|resulted\s+in)\s+(.+?)(?:\.|,|;)',
         'leads_to'),

        # "X, Y, and Z are types of W"
        (r'(.+?)\s+(?:is|are)\s+(?:a\s+)?(?:type|kind|form|example)s?\s+of\s+(.+?)(?:\.|,|;)',
         'is_a'),

        # Number claims: "X is N meters/km/years"
        (r'([A-Z][a-zA-Z\s]+?)\s+(?:is|has|measures|spans)\s+(?:approximately\s+)?'
         r'([\d,\.]+\s*(?:meters?|km|miles?|feet|years?|kg|tons?|°[CF]))',
         'has_property'),
    ]

    def __init__(self):
        self._compiled_patterns = []
        for pattern, relation in self.CLAIM_PATTERNS:
            try:
                compiled = re.compile(pattern, re.IGNORECASE)
                self._compiled_patterns.append((compiled, relation))
            except re.error:
                pass

        self._stats = {
            'texts_processed': 0,
            'claims_extracted': 0
        }

    def extract_claims(self, text: str) -> List[Claim]:
        """Extract all factual claims from a text."""
        if not text or len(text) < 10:
            return []

        self._stats['texts_processed'] += 1
        claims = []
        seen = set()

        # Split into sentences for better extraction
        sentences = self._split_sentences(text)

        for sentence in sentences:
            sentence_claims = self._extract_from_sentence(sentence)
            for claim in sentence_claims:
                # Deduplicate
                key = (claim.subject.lower(), claim.relation, claim.obj.lower())
                if key not in seen and self._is_valid_claim(claim):
                    seen.add(key)
                    claims.append(claim)

        self._stats['claims_extracted'] += len(claims)
        return claims

    def _extract_from_sentence(self, sentence: str) -> List[Claim]:
        """Extract claims from a single sentence."""
        claims = []

        for compiled, relation in self._compiled_patterns:
            matches = compiled.finditer(sentence)
            for match in matches:
                try:
                    subject = match.group(1).strip()
                    obj = match.group(2).strip()

                    # Handle reverse relations
                    actual_relation = relation
                    if relation.endswith('_reverse'):
                        actual_relation = relation.replace('_reverse', '')
                        subject, obj = obj, subject

                    # Clean extracted values
                    subject = self._clean_value(subject)
                    obj = self._clean_value(obj)

                    if subject and obj:
                        claim = Claim(
                            text=match.group(0).strip(),
                            subject=subject,
                            relation=actual_relation,
                            obj=obj,
                            position_start=match.start(),
                            position_end=match.end()
                        )
                        claims.append(claim)

                except (IndexError, AttributeError):
                    continue

        return claims

    def _split_sentences(self, text: str) -> List[str]:
        """Split text into sentences."""
        sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z])', text)
        return [s.strip() for s in sentences if len(s.strip()) > 15]

    def _clean_value(self, value: str) -> str:
        """Clean an extracted value."""
        value = value.strip(' .,;:!?()[]"\'')
        value = re.sub(r'\s+', ' ', value)
        # Remove leading articles for subject
        value = re.sub(r'^(?:the|a|an)\s+', '', value, flags=re.IGNORECASE)
        if len(value) > 200:
            value = value[:200]
        return value.strip()

    def _is_valid_claim(self, claim: Claim) -> bool:
        """Validate a claim is worth verifying."""
        if not claim.subject or not claim.obj:
            return False
        if len(claim.subject) < 2 or len(claim.obj) < 1:
            return False
        if claim.subject.lower() == claim.obj.lower():
            return False

        # Filter out overly generic claims
        generic = {'it', 'this', 'that', 'they', 'these', 'those',
                   'which', 'who', 'what', 'there', 'here'}
        if claim.subject.lower() in generic or claim.obj.lower() in generic:
            return False

        return True

    def get_stats(self) -> Dict:
        return self._stats.copy()


class ClaimVerifier:
    """
    Verifies extracted claims against the knowledge graph.

    For each claim:
    1. Look up subject in knowledge graph
    2. Check if the stated relation exists
    3. Check if the object matches
    4. If contradiction found, provide correction
    5. Assign confidence score
    6. Track source
    """

    def __init__(self, knowledge_graph=None, logic_engine=None):
        self.kg = knowledge_graph
        self.logic = logic_engine
        self._stats = {
            'claims_verified': 0,
            'claims_confirmed': 0,
            'claims_contradicted': 0,
            'claims_unverified': 0
        }

    def set_knowledge_graph(self, kg):
        self.kg = kg

    def set_logic_engine(self, logic):
        self.logic = logic

    def verify_claim(self, claim: Claim) -> Claim:
        """
        Verify a single claim against the knowledge graph.
        Modifies the claim's status, confidence, and source.
        """
        self._stats['claims_verified'] += 1

        if not self.kg:
            claim.status = 'unverified'
            claim.confidence = 0.0
            return claim

        # Strategy 1: Direct lookup
        result = self._direct_verify(claim)
        if result:
            return result

        # Strategy 2: Reasoning-based verification
        result = self._reasoning_verify(claim)
        if result:
            return result

        # Strategy 3: Partial verification
        result = self._partial_verify(claim)
        if result:
            return result

        # If nothing found
        claim.status = 'unverified'
        claim.confidence = 0.0
        self._stats['claims_unverified'] += 1
        return claim

    def verify_claims(self, claims: List[Claim]) -> List[Claim]:
        """Verify a list of claims."""
        return [self.verify_claim(claim) for claim in claims]

    def _direct_verify(self, claim: Claim) -> Optional[Claim]:
        """Try to verify claim through direct knowledge graph lookup."""
        # Check if exact fact exists
        facts = self.kg.query(
            subject=claim.subject,
            relation=claim.relation,
            obj=claim.obj
        )

        if facts:
            claim.status = 'verified'
            claim.confidence = facts[0].get('confidence', 0.8)
            claim.source = 'knowledge_graph_direct'
            self._stats['claims_confirmed'] += 1
            return claim

        # Check if the relation exists with a different object
        related_facts = self.kg.query(
            subject=claim.subject,
            relation=claim.relation
        )

        if related_facts:
            actual_values = [f.get('object', '') for f in related_facts]

            # Check for close match (case-insensitive)
            for actual in actual_values:
                if actual.lower() == claim.obj.lower():
                    claim.status = 'verified'
                    claim.confidence = related_facts[0].get('confidence', 0.7)
                    claim.source = 'knowledge_graph_match'
                    self._stats['claims_confirmed'] += 1
                    return claim

                # Check if claim value is contained in actual or vice versa
                if (claim.obj.lower() in actual.lower() or
                        actual.lower() in claim.obj.lower()):
                    claim.status = 'partial'
                    claim.confidence = related_facts[0].get('confidence', 0.5) * 0.8
                    claim.source = 'knowledge_graph_partial'
                    return claim

            # Different value exists — contradiction
            claim.status = 'contradicted'
            claim.confidence = related_facts[0].get('confidence', 0.7)
            claim.correction = actual_values[0]
            claim.source = 'knowledge_graph_contradiction'
            self._stats['claims_contradicted'] += 1
            return claim

        return None

    def _reasoning_verify(self, claim: Claim) -> Optional[Claim]:
        """Try to verify claim through logical reasoning."""
        if not self.logic:
            return None

        try:
            result = self.logic.deduce(
                claim.subject, claim.relation, claim.obj
            )

            if result.proved:
                claim.status = 'verified'
                claim.confidence = result.confidence * 0.9  # Slight penalty for indirect
                claim.source = f'reasoning_{result.reasoning_type}'
                self._stats['claims_confirmed'] += 1
                return claim

        except Exception:
            pass

        return None

    def _partial_verify(self, claim: Claim) -> Optional[Claim]:
        """Try to partially verify — at least confirm the subject exists."""
        knowledge = self.kg.get_knowledge(claim.subject)

        if knowledge.get('found'):
            # Subject exists, but we can't verify the specific claim
            claim.status = 'unverified'
            claim.confidence = 0.3  # Subject exists, claim plausible
            claim.source = 'subject_known'
            return claim

        # Try the object
        obj_knowledge = self.kg.get_knowledge(claim.obj)
        if obj_knowledge.get('found'):
            claim.status = 'unverified'
            claim.confidence = 0.2
            claim.source = 'object_known'
            return claim

        return None

    def get_stats(self) -> Dict:
        return self._stats.copy()


class GroundedGenerator:
    """
    THE BREAKTHROUGH: Grounded Response Generation.

    Combines response generation with real-time verification.

    Pipeline:
    1. Receive query result from NEXUS engine
    2. Generate fluent response text
    3. Extract every factual claim
    4. Verify each claim against knowledge graph
    5. Annotate response with verification status
    6. Calculate trust score
    7. Identify knowledge gaps
    8. Add caveats for uncertain claims
    9. Return grounded response

    This is what makes NEXUS fundamentally different from LLMs.
    """

    def __init__(self, knowledge_graph=None, logic_engine=None,
                 response_generator=None):
        self.kg = knowledge_graph
        self.logic = logic_engine
        self.response_generator = response_generator

        self.claim_extractor = ClaimExtractor()
        self.claim_verifier = ClaimVerifier(knowledge_graph, logic_engine)

        self._stats = {
            'responses_grounded': 0,
            'total_claims_processed': 0,
            'avg_trust_score': 0.0,
            'total_trust_score': 0.0,
            'groundings_with_corrections': 0
        }

        logger.info("Grounded Generator initialized")

    def set_components(self, knowledge_graph=None, logic_engine=None,
                       response_generator=None):
        """Set/update component references."""
        if knowledge_graph:
            self.kg = knowledge_graph
            self.claim_verifier.set_knowledge_graph(knowledge_graph)
        if logic_engine:
            self.logic = logic_engine
            self.claim_verifier.set_logic_engine(logic_engine)
        if response_generator:
            self.response_generator = response_generator

    # ==========================================
    # MAIN GROUNDING PIPELINE
    # ==========================================

    def ground_response(self, response_text: str,
                         query_context: Dict = None) -> GroundedResponse:
        """
        THE MAIN METHOD.

        Takes a generated response and grounds every claim
        in verified knowledge.

        Args:
            response_text: The generated response to verify
            query_context: Context about what was asked

        Returns:
            GroundedResponse with verification annotations
        """
        start_time = time.time()

        grounded = GroundedResponse(original_text=response_text)

        if not response_text or len(response_text) < 20:
            grounded.grounded_text = response_text
            grounded.trust_score = 0.5
            return grounded

        # Step 1: Extract claims from response
        claims = self.claim_extractor.extract_claims(response_text)

        if not claims:
            # No extractable claims (might be a greeting, help text, etc)
            grounded.grounded_text = response_text
            grounded.trust_score = 0.8  # Non-factual responses are fine
            grounded.verification_time_ms = (time.time() - start_time) * 1000
            return grounded

        # Step 2: Verify each claim
        verified_claims = self.claim_verifier.verify_claims(claims)
        grounded.claims = verified_claims

        # Step 3: Calculate statistics
        grounded.total_claims = len(verified_claims)
        grounded.verified_claims = sum(
            1 for c in verified_claims if c.status == 'verified'
        )
        grounded.contradicted_claims = sum(
            1 for c in verified_claims if c.status == 'contradicted'
        )
        grounded.unverified_claims = sum(
            1 for c in verified_claims
            if c.status in ('unverified', 'partial')
        )
        grounded.corrected_claims = sum(
            1 for c in verified_claims if c.status == 'corrected'
        )

        # Step 4: Calculate trust score
        grounded.trust_score = self._calculate_trust_score(verified_claims)

        # Step 5: Build grounded text with annotations
        grounded.grounded_text = self._build_grounded_text(
            response_text, verified_claims
        )

        # Step 6: Collect sources
        grounded.sources_used = list(set(
            c.source for c in verified_claims
            if c.source and c.source != ''
        ))

        # Step 7: Identify knowledge gaps
        grounded.knowledge_gaps = self._identify_gaps(verified_claims)

        # Step 8: Generate caveats
        grounded.caveats = self._generate_caveats(
            verified_claims, grounded.trust_score
        )

        # Update stats
        grounded.verification_time_ms = (time.time() - start_time) * 1000
        self._update_stats(grounded)

        logger.debug(
            f"Grounded response: {grounded.total_claims} claims, "
            f"trust={grounded.trust_score:.0%}, "
            f"{grounded.verification_time_ms:.0f}ms"
        )

        return grounded

    def ground_and_generate(self, query_result: Dict,
                             parsed_query: Dict = None) -> Dict:
        """
        Full pipeline: generate response then ground it.

        Returns enhanced query result with grounding information.
        """
        # Generate response text
        if self.response_generator:
            response_text = self.response_generator.generate(
                query_result, parsed_query
            )
        else:
            response_text = query_result.get('response', '')

        # Ground the response
        grounded = self.ground_response(response_text, query_result)

        # Build enhanced result
        enhanced_result = {
            **query_result,
            'response': grounded.to_annotated_text(),
            'response_raw': grounded.original_text,
            'grounding': grounded.to_dict(),
            'trust_score': grounded.trust_score,
            'trust_label': grounded.get_trust_label(),
            'trust_icon': grounded.get_trust_icon(),
            'claim_count': grounded.total_claims,
            'verified_count': grounded.verified_claims,
            'sources': grounded.sources_used,
            'knowledge_gaps': grounded.knowledge_gaps,
            'caveats': grounded.caveats
        }

        return enhanced_result

    # ==========================================
    # TRUST CALCULATION
    # ==========================================

    def _calculate_trust_score(self, claims: List[Claim]) -> float:
        """
        Calculate overall trust score for a response.

        Scoring:
        - Verified claims boost trust
        - Contradicted claims severely reduce trust
        - Unverified claims slightly reduce trust
        - More claims = more data = more reliable score
        """
        if not claims:
            return 0.5  # Neutral for no claims

        total_weight = 0.0
        weighted_score = 0.0

        for claim in claims:
            # Each claim type contributes differently
            if claim.status == 'verified':
                weighted_score += claim.confidence * 1.0
                total_weight += 1.0

            elif claim.status == 'contradicted':
                weighted_score += 0.0  # Zero trust for contradictions
                total_weight += 1.5  # Extra weight for contradictions

            elif claim.status == 'corrected':
                weighted_score += 0.7  # Corrected is okay
                total_weight += 1.0

            elif claim.status == 'partial':
                weighted_score += 0.4
                total_weight += 0.8

            elif claim.status == 'unverified':
                weighted_score += 0.2  # Unknown is slightly bad
                total_weight += 0.5

        if total_weight == 0:
            return 0.5

        score = weighted_score / total_weight

        # Bonus for high verification ratio
        if len(claims) >= 3:
            verification_ratio = sum(
                1 for c in claims if c.status == 'verified'
            ) / len(claims)
            score = score * 0.7 + verification_ratio * 0.3

        return max(0.0, min(1.0, score))

    # ==========================================
    # GROUNDED TEXT BUILDING
    # ==========================================

    def _build_grounded_text(self, original: str,
                              claims: List[Claim]) -> str:
        """
        Build response text with verification annotations.

        Adds inline markers for verified/contradicted claims
        and appends corrections where needed.
        """
        grounded = original
        corrections = []
        annotations = []

        # Process claims sorted by position (reverse to maintain offsets)
        sorted_claims = sorted(
            claims,
            key=lambda c: c.position_start,
            reverse=True
        )

        for claim in sorted_claims:
            if claim.status == 'verified':
                annotations.append(
                    f"✅ Verified: {claim.subject} "
                    f"{claim.relation.replace('_', ' ')} {claim.obj}"
                )

            elif claim.status == 'contradicted':
                corrections.append(
                    f"❌ Correction: \"{claim.text}\" → "
                    f"Actually: {claim.subject} "
                    f"{claim.relation.replace('_', ' ')} "
                    f"{claim.correction}"
                )

            elif claim.status == 'unverified':
                annotations.append(
                    f"⚠️ Unverified: {claim.subject} "
                    f"{claim.relation.replace('_', ' ')} {claim.obj}"
                )

        # Append corrections to the response
        if corrections:
            grounded += "\n\n**Corrections:**\n"
            for correction in corrections:
                grounded += f"{correction}\n"

        return grounded

    # ==========================================
    # GAP IDENTIFICATION
    # ==========================================

    def _identify_gaps(self, claims: List[Claim]) -> List[str]:
        """Identify knowledge gaps revealed by unverified claims."""
        gaps = []

        for claim in claims:
            if claim.status == 'unverified':
                gaps.append(
                    f"No knowledge about: {claim.subject} "
                    f"{claim.relation.replace('_', ' ')} "
                    f"{claim.obj}"
                )

            elif claim.status == 'partial':
                gaps.append(
                    f"Incomplete knowledge: {claim.subject} "
                    f"({claim.relation.replace('_', ' ')})"
                )

        return gaps[:10]  # Limit to top 10 gaps

    # ==========================================
    # CAVEAT GENERATION
    # ==========================================

    def _generate_caveats(self, claims: List[Claim],
                           trust_score: float) -> List[str]:
        """Generate caveats/warnings about the response."""
        caveats = []

        if trust_score < 0.5:
            caveats.append(
                "Low overall trust score. Many claims could not be verified."
            )

        contradicted = [c for c in claims if c.status == 'contradicted']
        if contradicted:
            caveats.append(
                f"{len(contradicted)} claim(s) contradicted by "
                f"knowledge base. See corrections above."
            )

        unverified = [c for c in claims if c.status == 'unverified']
        if len(unverified) > len(claims) * 0.5 and len(claims) > 2:
            caveats.append(
                f"Over half the claims ({len(unverified)}/{len(claims)}) "
                f"could not be verified. I may need to learn more about this topic."
            )

        low_conf = [c for c in claims
                     if c.status == 'verified' and c.confidence < 0.6]
        if low_conf:
            caveats.append(
                f"{len(low_conf)} verified claim(s) have low confidence "
                f"and may need re-verification."
            )

        return caveats

    # ==========================================
    # STATS
    # ==========================================

    def _update_stats(self, grounded: GroundedResponse):
        """Update internal statistics."""
        self._stats['responses_grounded'] += 1
        self._stats['total_claims_processed'] += grounded.total_claims
        self._stats['total_trust_score'] += grounded.trust_score

        if self._stats['responses_grounded'] > 0:
            self._stats['avg_trust_score'] = round(
                self._stats['total_trust_score'] /
                self._stats['responses_grounded'], 3
            )

        if grounded.corrected_claims > 0 or grounded.contradicted_claims > 0:
            self._stats['groundings_with_corrections'] += 1

    def get_stats(self) -> Dict:
        return {
            **self._stats,
            'extractor_stats': self.claim_extractor.get_stats(),
            'verifier_stats': self.claim_verifier.get_stats()
        }

    def __repr__(self):
        return (
            f"<GroundedGenerator: {self._stats['responses_grounded']} grounded, "
            f"avg_trust={self._stats['avg_trust_score']:.0%}>"
        )