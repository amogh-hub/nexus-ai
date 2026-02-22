"""
NEXUS AI - Knowledge Extractor
=================================
Extracts structured knowledge (entities, relations, facts)
from raw Wikipedia text.

This is the PARSER that turns natural language into
knowledge graph triples that NEXUS can reason over.

Unlike LLMs that treat text as token sequences,
we extract MEANING and STRUCTURE.
"""

import re
from typing import List, Dict, Tuple, Optional, Set
from collections import defaultdict

from utils.logger import get_logger

logger = get_logger("extractor")


class ExtractedEntity:
    """An extracted entity from text."""

    __slots__ = ['name', 'entity_type', 'confidence', 'context', 'positions']

    def __init__(self, name: str, entity_type: str = "concept",
                 confidence: float = 0.8, context: str = "",
                 positions: List[int] = None):
        self.name = name.strip()
        self.entity_type = entity_type
        self.confidence = confidence
        self.context = context
        self.positions = positions or []

    def to_dict(self) -> Dict:
        return {
            'name': self.name,
            'type': self.entity_type,
            'confidence': self.confidence,
            'context': self.context[:200]
        }

    def __repr__(self):
        return f"<Entity: {self.name} [{self.entity_type}] ({self.confidence:.2f})>"

    def __eq__(self, other):
        if isinstance(other, ExtractedEntity):
            return self.name.lower() == other.name.lower()
        return False

    def __hash__(self):
        return hash(self.name.lower())


class ExtractedRelation:
    """An extracted relation between two entities."""

    __slots__ = ['subject', 'relation', 'obj', 'confidence',
                 'source_sentence', 'subject_type', 'object_type']

    def __init__(self, subject: str, relation: str, obj: str,
                 confidence: float = 0.7, source_sentence: str = "",
                 subject_type: str = "concept", object_type: str = "concept"):
        self.subject = subject.strip()
        self.relation = relation.strip()
        self.obj = obj.strip()
        self.confidence = confidence
        self.source_sentence = source_sentence
        self.subject_type = subject_type
        self.object_type = object_type

    def to_dict(self) -> Dict:
        return {
            'subject': self.subject,
            'relation': self.relation,
            'object': self.obj,
            'confidence': self.confidence,
            'subject_type': self.subject_type,
            'object_type': self.object_type,
            'source': self.source_sentence[:200]
        }

    def to_fact(self) -> Dict:
        """Convert to knowledge graph fact format."""
        return {
            'subject': self.subject,
            'relation': self.relation,
            'object': self.obj,
            'subject_type': self.subject_type,
            'object_type': self.object_type,
            'confidence': self.confidence,
            'source': 'wikipedia_extraction'
        }

    def __repr__(self):
        return (f"<Relation: {self.subject} "
                f"--[{self.relation}]--> {self.obj}>")


class KnowledgeExtractor:
    """
    Extracts structured knowledge from natural language text.

    Methods:
    1. Pattern-based extraction (fast, reliable)
    2. Sentence structure analysis
    3. Definition extraction
    4. Category extraction
    5. Numerical fact extraction
    6. Temporal fact extraction
    7. Geographical fact extraction
    """

    # Patterns for entity type detection
    PERSON_INDICATORS = {
        'born', 'died', 'married', 'president', 'king', 'queen',
        'minister', 'scientist', 'artist', 'writer', 'author',
        'politician', 'leader', 'philosopher', 'inventor', 'musician',
        'actor', 'actress', 'singer', 'composer', 'poet', 'painter',
        'professor', 'doctor', 'engineer', 'general', 'emperor',
        'director', 'founder', 'pioneer', 'explorer', 'astronaut'
    }

    PLACE_INDICATORS = {
        'city', 'country', 'state', 'province', 'region', 'continent',
        'ocean', 'sea', 'river', 'mountain', 'island', 'lake',
        'capital', 'town', 'village', 'district', 'territory',
        'peninsula', 'valley', 'desert', 'forest', 'bay', 'gulf'
    }

    ORG_INDICATORS = {
        'company', 'corporation', 'organization', 'university',
        'institute', 'association', 'foundation', 'agency', 'party',
        'government', 'military', 'church', 'team', 'group', 'band',
        'league', 'council', 'committee', 'department', 'ministry'
    }

    # Relation extraction patterns
    # Format: (regex_pattern, relation_name, subject_group, object_group)
    RELATION_PATTERNS = [
        # IS-A patterns
        (r'(.+?)\s+is\s+(?:a|an|the)\s+(.+?)(?:\.|,|\s+that|\s+which)',
         'is_a', 1, 2),
        (r'(.+?)\s+(?:is|are)\s+(?:a\s+)?type\s+of\s+(.+?)[\.,]',
         'is_a', 1, 2),
        (r'(.+?)\s+(?:is|are)\s+(?:a\s+)?kind\s+of\s+(.+?)[\.,]',
         'is_a', 1, 2),

        # LOCATED-IN patterns
        (r'(.+?)\s+is\s+(?:located|situated)\s+in\s+(.+?)[\.,]',
         'located_in', 1, 2),
        (r'(.+?)\s+is\s+(?:a\s+\w+\s+)?in\s+(.+?)[\.,]',
         'located_in', 1, 2),
        (r'(.+?),\s+(.+?),\s+is\s+',
         'located_in', 1, 2),

        # CAPITAL-OF patterns
        (r'(.+?)\s+is\s+the\s+capital\s+(?:city\s+)?of\s+(.+?)[\.,]',
         'capital_of', 1, 2),
        (r'the\s+capital\s+of\s+(.+?)\s+is\s+(.+?)[\.,]',
         'capital_of', 2, 1),

        # BORN-IN patterns
        (r'(.+?)\s+was\s+born\s+(?:in|on|at)\s+(.+?)[\.,]',
         'born_in', 1, 2),
        (r'born\s+(.+?)\s+in\s+(.+?)[\.,]',
         'born_in', 1, 2),

        # DIED-IN patterns
        (r'(.+?)\s+died\s+(?:in|on)\s+(.+?)[\.,]',
         'died_in', 1, 2),

        # CREATED-BY patterns
        (r'(.+?)\s+was\s+(?:created|written|composed|painted|built|designed)\s+by\s+(.+?)[\.,]',
         'created_by', 1, 2),
        (r'(.+?)\s+(?:created|wrote|composed|painted|built|designed)\s+(.+?)[\.,]',
         'created_by', 2, 1),

        # DISCOVERED-BY patterns
        (r'(.+?)\s+was\s+discovered\s+by\s+(.+?)[\.,]',
         'discovered_by', 1, 2),
        (r'(.+?)\s+discovered\s+(.+?)[\.,]',
         'discovered_by', 2, 1),

        # INVENTED-BY patterns
        (r'(.+?)\s+was\s+invented\s+by\s+(.+?)[\.,]',
         'invented_by', 1, 2),
        (r'(.+?)\s+invented\s+(.+?)[\.,]',
         'invented_by', 2, 1),

        # DEVELOPED-BY patterns
        (r'(.+?)\s+was\s+developed\s+by\s+(.+?)[\.,]',
         'developed_by', 1, 2),

        # FOUNDED patterns
        (r'(.+?)\s+was\s+founded\s+(?:in\s+)?(\d{3,4})',
         'founded_in', 1, 2),
        (r'(.+?)\s+(?:founded|established)\s+(?:in\s+)?(\d{3,4})',
         'founded_in', 1, 2),

        # PART-OF patterns
        (r'(.+?)\s+is\s+(?:a\s+)?part\s+of\s+(.+?)[\.,]',
         'part_of', 1, 2),
        (r'(.+?)\s+belongs\s+to\s+(.+?)[\.,]',
         'belongs_to', 1, 2),

        # USED-FOR patterns
        (r'(.+?)\s+is\s+used\s+(?:for|to|in)\s+(.+?)[\.,]',
         'used_for', 1, 2),

        # CAUSED-BY patterns
        (r'(.+?)\s+(?:was\s+)?caused\s+by\s+(.+?)[\.,]',
         'caused_by', 1, 2),
        (r'(.+?)\s+(?:leads?|led)\s+to\s+(.+?)[\.,]',
         'leads_to', 1, 2),

        # HAS-PROPERTY patterns
        (r'(.+?)\s+has\s+(?:a\s+)?(.+?)\s+of\s+(.+?)[\.,]',
         'has_property', 1, 2),

        # ALSO-KNOWN-AS
        (r'(.+?),?\s+also\s+known\s+as\s+(.+?)[\.,]',
         'also_known_as', 1, 2),
        (r'(.+?)\s+\((?:also\s+)?(?:known\s+as\s+)?(.+?)\)',
         'also_known_as', 1, 2),
    ]

    # Definition extraction patterns
    DEFINITION_PATTERNS = [
        r'^(.+?)\s+is\s+(?:a|an|the)\s+(.+?)[\.]',
        r'^(.+?)\s+(?:refers?\s+to|means?)\s+(.+?)[\.]',
        r'^(.+?)\s+can\s+be\s+defined\s+as\s+(.+?)[\.]',
        r'^In\s+\w+,\s+(.+?)\s+is\s+(.+?)[\.]',
        r'^(?:A|An|The)\s+(.+?)\s+is\s+(.+?)[\.]',
    ]

    def __init__(self):
        # Compile patterns for performance
        self._compiled_relations = []
        for pattern, relation, subj_group, obj_group in self.RELATION_PATTERNS:
            try:
                compiled = re.compile(pattern, re.IGNORECASE)
                self._compiled_relations.append(
                    (compiled, relation, subj_group, obj_group)
                )
            except re.error:
                logger.warning(f"Invalid regex pattern: {pattern}")

        self._compiled_definitions = []
        for pattern in self.DEFINITION_PATTERNS:
            try:
                self._compiled_definitions.append(
                    re.compile(pattern, re.IGNORECASE)
                )
            except re.error:
                pass

        # Stats
        self._stats = {
            'articles_processed': 0,
            'entities_extracted': 0,
            'relations_extracted': 0,
            'definitions_extracted': 0
        }

        logger.info("Knowledge Extractor initialized")

    # ==========================================
    # MAIN EXTRACTION PIPELINE
    # ==========================================

    def extract_from_article(self, title: str, text: str,
                              categories: List[str] = None) -> Dict:
        """
        Full extraction pipeline for a Wikipedia article.

        Returns:
        {
            'title': str,
            'entities': List[ExtractedEntity],
            'relations': List[ExtractedRelation],
            'definition': str or None,
            'categories': List[str],
            'facts': List[Dict]  # Ready for knowledge graph
        }
        """
        if not text or len(text) < 50:
            return {
                'title': title,
                'entities': [],
                'relations': [],
                'definition': None,
                'categories': categories or [],
                'facts': []
            }

        # Clean text
        text = self._clean_text(text)
        sentences = self._split_sentences(text)

        # Extract components
        definition = self._extract_definition(title, sentences)
        entities = self._extract_entities(title, text, sentences)
        relations = self._extract_relations(title, sentences)
        category_facts = self._extract_category_facts(
            title, categories or []
        )
        numerical_facts = self._extract_numerical_facts(title, sentences)
        temporal_facts = self._extract_temporal_facts(title, sentences)

        # Combine all relations
        all_relations = relations + category_facts + numerical_facts + temporal_facts

        # Add definition as a relation
        if definition:
            all_relations.append(ExtractedRelation(
                subject=title,
                relation='defined_as',
                obj=definition,
                confidence=0.9,
                source_sentence=definition
            ))

        # Convert to fact format
        facts = [r.to_fact() for r in all_relations]

        # Update stats
        self._stats['articles_processed'] += 1
        self._stats['entities_extracted'] += len(entities)
        self._stats['relations_extracted'] += len(all_relations)
        if definition:
            self._stats['definitions_extracted'] += 1

        logger.knowledge(
            f"Extracted from '{title}': "
            f"{len(entities)} entities, "
            f"{len(all_relations)} relations"
        )

        return {
            'title': title,
            'entities': [e.to_dict() for e in entities],
            'relations': [r.to_dict() for r in all_relations],
            'definition': definition,
            'categories': categories or [],
            'facts': facts
        }

    # ==========================================
    # ENTITY EXTRACTION
    # ==========================================

    def _extract_entities(self, article_title: str, text: str,
                          sentences: List[str]) -> List[ExtractedEntity]:
        """Extract named entities from text."""
        entities = set()

        # The article title itself is always an entity
        title_type = self._classify_entity_type(article_title, text)
        entities.add(ExtractedEntity(
            name=article_title,
            entity_type=title_type,
            confidence=1.0,
            context=sentences[0] if sentences else ""
        ))

        # Extract capitalized phrases (potential named entities)
        cap_pattern = re.compile(
            r'\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\b'
        )

        for sent in sentences:  # Process ALL sentences for named entities
            matches = cap_pattern.findall(sent)
            for match in matches:
                if (len(match) > 2 and
                        match.lower() not in self._stop_entities() and
                        match != article_title):
                    entity_type = self._classify_entity_type(match, sent)
                    entities.add(ExtractedEntity(
                        name=match,
                        entity_type=entity_type,
                        confidence=0.7,
                        context=sent[:200]
                    ))

        # Extract quoted terms
        quoted = re.findall(r'"([^"]+)"', text)
        for q in quoted[:20]:
            if len(q) > 2 and len(q) < 100:
                entities.add(ExtractedEntity(
                    name=q,
                    entity_type='concept',
                    confidence=0.6,
                    context=""
                ))

        # Sort by confidence (highest first) — no arbitrary cap.
        # Priority: article title (1.0) > named entities (0.7) > quoted terms (0.6)
        ranked = sorted(entities, key=lambda e: e.confidence, reverse=True)
        return ranked

    def _classify_entity_type(self, entity: str,
                               context: str) -> str:
        """Classify what type of entity this is."""
        context_lower = context.lower()
        entity_lower = entity.lower()

        # Check person indicators
        for indicator in self.PERSON_INDICATORS:
            if indicator in context_lower:
                return 'person'

        # Check place indicators
        for indicator in self.PLACE_INDICATORS:
            if indicator in context_lower:
                return 'place'

        # Check organization indicators
        for indicator in self.ORG_INDICATORS:
            if indicator in context_lower:
                return 'organization'

        # Check for year patterns (might be an event)
        if re.search(r'\b\d{4}\b', context):
            if any(w in context_lower for w in
                   ['war', 'battle', 'revolution', 'treaty', 'election']):
                return 'event'

        # Check for number
        if re.match(r'^\d+\.?\d*$', entity):
            return 'number'

        return 'concept'

    def _stop_entities(self) -> Set[str]:
        """Common words that shouldn't be treated as entities."""
        return {
            'the', 'a', 'an', 'this', 'that', 'these', 'those',
            'it', 'its', 'they', 'their', 'he', 'she', 'his', 'her',
            'which', 'who', 'whom', 'what', 'where', 'when', 'how',
            'also', 'however', 'although', 'because', 'since', 'while',
            'after', 'before', 'during', 'between', 'through',
            'january', 'february', 'march', 'april', 'may', 'june',
            'july', 'august', 'september', 'october', 'november', 'december',
            'many', 'some', 'most', 'several', 'first', 'second', 'third',
            'new', 'old', 'other', 'early', 'late', 'modern',
            'see', 'also', 'references', 'external', 'links', 'notes',
            'further', 'reading', 'bibliography'
        }

    # ==========================================
    # RELATION EXTRACTION
    # ==========================================

    def _extract_relations(self, article_title: str,
                            sentences: List[str]) -> List[ExtractedRelation]:
        """Extract relations using pattern matching."""
        relations = []
        seen = set()

        for sent in sentences:  # Process ALL sentences — no arbitrary cap
            for compiled, relation, subj_group, obj_group in self._compiled_relations:
                matches = compiled.finditer(sent)
                for match in matches:
                    try:
                        subject = match.group(subj_group).strip()
                        obj = match.group(obj_group).strip()

                        # Clean extracted values
                        subject = self._clean_entity(subject)
                        obj = self._clean_entity(obj)

                        # Normalize subject to article title if it refers to it
                        if subject.lower().startswith(article_title.lower()):
                            subject = article_title

                        # Validate
                        if (subject and obj and
                                len(subject) > 1 and len(obj) > 1 and
                                len(subject) < 200 and len(obj) < 200 and
                                subject.lower() != obj.lower()):

                            # Deduplicate
                            key = (subject.lower(), relation, obj.lower())
                            if key not in seen:
                                seen.add(key)

                                subj_type = self._classify_entity_type(
                                    subject, sent
                                )
                                obj_type = self._classify_entity_type(
                                    obj, sent
                                )

                                relations.append(ExtractedRelation(
                                    subject=subject,
                                    relation=relation,
                                    obj=obj,
                                    confidence=0.75,
                                    source_sentence=sent[:300],
                                    subject_type=subj_type,
                                    object_type=obj_type
                                ))

                    except (IndexError, AttributeError):
                        continue

        # Also extract relations with article title as subject
        title_relations = self._extract_title_relations(
            article_title, sentences
        )
        relations.extend(title_relations)

        return relations

    def _extract_title_relations(self, title: str,
                                  sentences: List[str]) -> List[ExtractedRelation]:
        """Extract relations where the article title is the subject."""
        relations = []

        if not sentences:
            return relations

        first_sentences = sentences[:5]

        for sent in first_sentences:
            sent_lower = sent.lower()
            title_lower = title.lower()

            # Check if sentence starts with/contains title
            if title_lower not in sent_lower:
                continue

            # "X is a Y"
            match = re.search(
                rf'{re.escape(title)}\s+is\s+(?:a|an|the)\s+(.+?)[\.,]',
                sent, re.IGNORECASE
            )
            if match:
                obj = self._clean_entity(match.group(1))
                if obj and len(obj) > 1 and len(obj) < 200:
                    relations.append(ExtractedRelation(
                        subject=title,
                        relation='is_a',
                        obj=obj,
                        confidence=0.85,
                        source_sentence=sent[:300]
                    ))

            # "X was Y" / "X is Y"
            match = re.search(
                rf'{re.escape(title)}\s+(?:was|is|are|were)\s+(.+?)[\.,]',
                sent, re.IGNORECASE
            )
            if match:
                obj = self._clean_entity(match.group(1))
                if obj and len(obj) > 2 and len(obj) < 200:
                    relations.append(ExtractedRelation(
                        subject=title,
                        relation='has_property',
                        obj=obj,
                        confidence=0.7,
                        source_sentence=sent[:300]
                    ))

        return relations

    # ==========================================
    # DEFINITION EXTRACTION
    # ==========================================

    def _extract_definition(self, title: str,
                             sentences: List[str]) -> Optional[str]:
        """Extract the definition of the article subject."""
        if not sentences:
            return None

        # Usually the first sentence is the definition
        first_sent = sentences[0]

        # Try compiled definition patterns
        for pattern in self._compiled_definitions:
            match = pattern.search(first_sent)
            if match:
                definition = match.group(2).strip()
                if len(definition) > 10 and len(definition) < 500:
                    return definition

        # Fallback: first sentence might be the definition
        if title.lower() in first_sent.lower() and len(first_sent) > 20:
            # Extract everything after "is/are"
            match = re.search(
                r'\b(?:is|are|was|were)\b\s+(.+)',
                first_sent, re.IGNORECASE
            )
            if match:
                definition = match.group(1).strip().rstrip('.')
                if len(definition) > 10 and len(definition) < 500:
                    return definition

        return None

    # ==========================================
    # SPECIALIZED EXTRACTORS
    # ==========================================

    def _extract_category_facts(self, title: str,
                                 categories: List[str]) -> List[ExtractedRelation]:
        """Convert Wikipedia categories to knowledge facts."""
        relations = []
        for cat in categories:
            # Clean category name
            cat = cat.replace('Category:', '')
            if (len(cat) > 2 and len(cat) < 100 and
                    not cat.startswith('Articles') and
                    not cat.startswith('Pages') and
                    not cat.startswith('All ') and
                    not cat.startswith('CS1') and
                    not cat.startswith('Webarchive') and
                    not cat.startswith('Use ')):
                relations.append(ExtractedRelation(
                    subject=title,
                    relation='belongs_to',
                    obj=cat,
                    confidence=0.85,
                    source_sentence=f"Wikipedia category: {cat}",
                    object_type='category'
                ))

        return relations

    def _extract_numerical_facts(self, title: str,
                                  sentences: List[str]) -> List[ExtractedRelation]:
        """Extract numerical facts (populations, areas, dates, etc.)."""
        relations = []

        patterns = [
            (r'population\s+(?:of\s+)?(?:approximately\s+|about\s+)?'
             r'([\d,]+)', 'has_population'),
            (r'area\s+(?:of\s+)?(?:approximately\s+|about\s+)?'
             r'([\d,.]+)\s*(km|mi|square)', 'has_area'),
            (r'(?:height|altitude)\s+(?:of\s+)?(?:approximately\s+|about\s+)?'
             r'([\d,.]+)\s*(m|ft|metres|feet)', 'has_height'),
            (r'(?:length)\s+(?:of\s+)?(?:approximately\s+|about\s+)?'
             r'([\d,.]+)\s*(km|mi|m|ft)', 'has_length'),
        ]

        for sent in sentences[:30]:
            for pattern, relation in patterns:
                match = re.search(pattern, sent, re.IGNORECASE)
                if match:
                    value = match.group(1)
                    relations.append(ExtractedRelation(
                        subject=title,
                        relation=relation,
                        obj=value,
                        confidence=0.8,
                        source_sentence=sent[:200],
                        object_type='number'
                    ))

        return relations

    def _extract_temporal_facts(self, title: str,
                                 sentences: List[str]) -> List[ExtractedRelation]:
        """Extract temporal/date facts."""
        relations = []

        # Year patterns
        year_pattern = re.compile(
            r'(?:in|on|circa|around|approximately)\s+(\d{3,4})\b'
        )

        # Full date patterns
        date_pattern = re.compile(
            r'(\d{1,2}\s+(?:January|February|March|April|May|June|'
            r'July|August|September|October|November|December)\s+\d{4})',
            re.IGNORECASE
        )

        for sent in sentences[:30]:
            # Check for founding/establishment dates
            if any(w in sent.lower() for w in
                   ['founded', 'established', 'created', 'formed']):
                match = year_pattern.search(sent)
                if match:
                    relations.append(ExtractedRelation(
                        subject=title,
                        relation='founded_in',
                        obj=match.group(1),
                        confidence=0.8,
                        source_sentence=sent[:200],
                        object_type='date'
                    ))

            # Birth dates
            if 'born' in sent.lower():
                match = date_pattern.search(sent)
                if match:
                    relations.append(ExtractedRelation(
                        subject=title,
                        relation='born_on',
                        obj=match.group(1),
                        confidence=0.85,
                        source_sentence=sent[:200],
                        object_type='date'
                    ))

            # Death dates
            if 'died' in sent.lower():
                match = date_pattern.search(sent)
                if match:
                    relations.append(ExtractedRelation(
                        subject=title,
                        relation='died_on',
                        obj=match.group(1),
                        confidence=0.85,
                        source_sentence=sent[:200],
                        object_type='date'
                    ))

        return relations

    # ==========================================
    # TEXT PROCESSING UTILITIES
    # ==========================================

    def _clean_text(self, text: str) -> str:
        """Clean raw Wikipedia text."""
        # Remove reference markers
        text = re.sub(r'\[\d+\]', '', text)
        # Remove wiki markup remnants
        text = re.sub(r'\{\{[^}]*\}\}', '', text)
        text = re.sub(r'\[\[(?:[^|\]]*\|)?([^\]]*)\]\]', r'\1', text)
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)
        # Remove special characters
        text = re.sub(r'[^\w\s.,;:!?()\-\'"\/]', '', text)
        return text.strip()

    def _split_sentences(self, text: str) -> List[str]:
        """Split text into sentences."""
        # Simple sentence splitter
        sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z])', text)
        # Filter empty and too-short sentences
        return [s.strip() for s in sentences if len(s.strip()) > 10]

    def _clean_entity(self, entity: str) -> str:
        """Clean an extracted entity name."""
        # Remove leading articles
        entity = re.sub(r'^(?:a|an|the)\s+', '', entity, flags=re.IGNORECASE)
        # Remove trailing punctuation
        entity = entity.strip(' .,;:!?()')
        # Remove excessive whitespace
        entity = re.sub(r'\s+', ' ', entity)
        # Limit length
        if len(entity) > 200:
            entity = entity[:200]
        return entity.strip()

    # ==========================================
    # STATS
    # ==========================================

    def get_stats(self) -> Dict:
        """Get extraction statistics."""
        return self._stats.copy()

    def __repr__(self):
        return (
            f"<KnowledgeExtractor: "
            f"{self._stats['articles_processed']} articles, "
            f"{self._stats['relations_extracted']} relations>"
        )