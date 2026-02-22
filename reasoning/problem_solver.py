"""
NEXUS AI - Problem Solver
============================
Step-by-step problem solving using knowledge and reasoning.

Approach:
1. Decompose the problem into sub-questions
2. Solve each sub-question using knowledge + inference
3. Combine answers into a coherent solution
4. Generate explanation of the reasoning process
"""

import time
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field

from reasoning.logic_engine import LogicEngine, ReasoningResult
from reasoning.inference import InferenceEngine
from utils.logger import get_logger

logger = get_logger("solver")


@dataclass
class SubProblem:
    """A decomposed sub-problem."""
    question: str
    problem_type: str = "factual"
    dependencies: List[int] = field(default_factory=list)
    answer: Optional[str] = None
    confidence: float = 0.0
    solved: bool = False
    reasoning: Optional[ReasoningResult] = None


@dataclass
class Solution:
    """Complete solution to a problem."""
    original_problem: str
    sub_problems: List[SubProblem] = field(default_factory=list)
    final_answer: str = ""
    confidence: float = 0.0
    solved: bool = False
    reasoning_steps: List[Dict] = field(default_factory=list)
    time_ms: float = 0
    method: str = "unknown"

    def to_dict(self) -> Dict:
        return {
            'problem': self.original_problem,
            'solved': self.solved,
            'answer': self.final_answer,
            'confidence': round(self.confidence, 4),
            'method': self.method,
            'sub_problems': [
                {
                    'question': sp.question,
                    'type': sp.problem_type,
                    'answer': sp.answer,
                    'confidence': round(sp.confidence, 4),
                    'solved': sp.solved
                }
                for sp in self.sub_problems
            ],
            'reasoning_steps': self.reasoning_steps,
            'time_ms': round(self.time_ms, 2)
        }

    def get_explanation(self) -> str:
        """Generate step-by-step explanation."""
        lines = [f"Problem: {self.original_problem}\n"]

        if self.sub_problems:
            lines.append("Approach: Breaking down into sub-questions\n")

            for i, sp in enumerate(self.sub_problems, 1):
                status = "✓" if sp.solved else "✗"
                lines.append(f"  {status} Step {i}: {sp.question}")
                if sp.answer:
                    lines.append(f"     Answer: {sp.answer}")
                    lines.append(f"     Confidence: {sp.confidence:.0%}")
                lines.append("")

        if self.final_answer:
            lines.append(f"ANSWER: {self.final_answer}")
            lines.append(f"Confidence: {self.confidence:.0%}")
            lines.append(f"Method: {self.method}")

        return '\n'.join(lines)


class ProblemSolver:
    """
    Solves problems using decomposition and reasoning.

    Problem Types:
    1. Factual: Direct knowledge lookup
    2. Relational: Find connections between concepts
    3. Comparative: Compare two or more things
    4. Causal: Explain why something happens
    5. Compositional: Multi-step problems
    6. Verification: Confirm or deny a claim
    7. Analytical: Analyze properties/patterns
    """

    def __init__(self, knowledge_graph=None,
                 logic_engine: LogicEngine = None,
                 inference_engine: InferenceEngine = None):
        self.kg = knowledge_graph
        self.logic = logic_engine or LogicEngine(knowledge_graph)
        self.inference = inference_engine or InferenceEngine(
            knowledge_graph, self.logic
        )
        self._stats = {
            'problems_solved': 0,
            'problems_failed': 0,
            'avg_sub_problems': 0,
            'total_time_ms': 0
        }
        logger.info("Problem Solver initialized")

    def set_knowledge_graph(self, kg):
        """Set/update knowledge graph."""
        self.kg = kg
        self.logic.set_knowledge_graph(kg)
        self.inference.set_knowledge_graph(kg)

    # ==========================================
    # MAIN SOLVING METHOD
    # ==========================================

    def solve(self, problem: str, parsed_query: Dict = None) -> Solution:
        """
        Main problem-solving entry point.

        Args:
            problem: The problem/question text
            parsed_query: Pre-parsed query structure (optional)
        """
        start_time = time.time()
        solution = Solution(original_problem=problem)

        try:
            # Step 1: Classify the problem
            problem_type = self._classify_problem(problem, parsed_query)

            # Step 2: Route to appropriate solver
            if problem_type == 'factual':
                solution = self._solve_factual(problem, parsed_query)
            elif problem_type == 'relational':
                solution = self._solve_relational(problem, parsed_query)
            elif problem_type == 'comparative':
                solution = self._solve_comparative(problem, parsed_query)
            elif problem_type == 'causal':
                solution = self._solve_causal(problem, parsed_query)
            elif problem_type == 'verification':
                solution = self._solve_verification(problem, parsed_query)
            elif problem_type == 'list':
                solution = self._solve_list(problem, parsed_query)
            elif problem_type == 'compositional':
                solution = self._solve_compositional(problem, parsed_query)
            else:
                solution = self._solve_general(problem, parsed_query)

            if solution.solved:
                self._stats['problems_solved'] += 1
            else:
                self._stats['problems_failed'] += 1

        except Exception as e:
            logger.error(f"Problem solving error: {e}")
            solution.final_answer = f"Error solving problem: {str(e)}"
            self._stats['problems_failed'] += 1

        solution.time_ms = (time.time() - start_time) * 1000
        self._stats['total_time_ms'] += solution.time_ms

        if solution.sub_problems:
            total_sp = self._stats.get('_total_sp', 0) + len(solution.sub_problems)
            total_probs = self._stats['problems_solved'] + self._stats['problems_failed']
            self._stats['_total_sp'] = total_sp
            self._stats['avg_sub_problems'] = round(
                total_sp / max(total_probs, 1), 1
            )

        return solution

    # ==========================================
    # PROBLEM CLASSIFICATION
    # ==========================================

    def _classify_problem(self, problem: str,
                           parsed: Dict = None) -> str:
        """Determine the type of problem."""
        if parsed:
            intent = parsed.get('intent', '')

            intent_mapping = {
                'definition': 'factual',
                'factual_query': 'factual',
                'property_query': 'factual',
                'person_query': 'factual',
                'location_query': 'factual',
                'temporal_query': 'factual',
                'comparison': 'comparative',
                'relation_query': 'relational',
                'causal_query': 'causal',
                'explanation': 'causal',
                'list_query': 'list',
                'verification': 'verification',
                'fact_check': 'verification',
                'yes_no_question': 'verification',
                'exploration': 'factual',
                'search': 'factual',
                'problem_solving': 'compositional'
            }

            return intent_mapping.get(intent, 'factual')

        # Keyword-based classification
        problem_lower = problem.lower()

        if any(w in problem_lower for w in ['compare', 'difference', 'versus', 'vs']):
            return 'comparative'
        if any(w in problem_lower for w in ['why', 'cause', 'reason', 'because']):
            return 'causal'
        if any(w in problem_lower for w in ['related', 'connection', 'link between']):
            return 'relational'
        if any(w in problem_lower for w in ['is it true', 'verify', 'correct']):
            return 'verification'
        if any(w in problem_lower for w in ['list', 'types of', 'examples']):
            return 'list'
        if any(w in problem_lower for w in ['and also', 'additionally', 'moreover']):
            return 'compositional'

        return 'factual'

    # ==========================================
    # SPECIFIC SOLVERS
    # ==========================================

    def _solve_factual(self, problem: str,
                        parsed: Dict = None) -> Solution:
        """Solve a factual question."""
        solution = Solution(original_problem=problem, method="factual_lookup")

        subject = parsed.get('subject') if parsed else None
        relation = parsed.get('relation') if parsed else None
        obj = parsed.get('object') if parsed else None

        if not subject:
            # Try to extract from key terms
            key_terms = parsed.get('key_terms', []) if parsed else []
            if key_terms:
                subject = key_terms[0]

        if not subject:
            solution.final_answer = "I couldn't identify what you're asking about."
            return solution

        # Sub-problem 1: Look up the concept
        sp1 = SubProblem(
            question=f"What do I know about '{subject}'?",
            problem_type="knowledge_lookup"
        )

        knowledge = self.kg.get_knowledge(subject) if self.kg else {'found': False}

        if knowledge.get('found'):
            sp1.solved = True
            sp1.confidence = 0.9

            # If specific relation requested
            if relation:
                sp2 = SubProblem(
                    question=f"What is the {relation.replace('_', ' ')} of {subject}?",
                    problem_type="relation_lookup",
                    dependencies=[0]
                )

                # Try direct query
                facts = self.kg.query(subject=subject, relation=relation)

                if facts:
                    answers = [f.get('object', '') for f in facts]
                    sp2.answer = answers[0] if len(answers) == 1 else ', '.join(answers[:5])
                    sp2.confidence = facts[0].get('confidence', 0.7)
                    sp2.solved = True

                    solution.final_answer = sp2.answer
                    solution.confidence = sp2.confidence
                    solution.solved = True
                else:
                    # Try reasoning
                    reasoning_result = self.logic.reason(subject, relation, obj)
                    if reasoning_result.proved:
                        sp2.answer = reasoning_result.conclusion.obj
                        sp2.confidence = reasoning_result.confidence
                        sp2.solved = True
                        sp2.reasoning = reasoning_result

                        solution.final_answer = sp2.answer
                        solution.confidence = sp2.confidence
                        solution.solved = True
                        solution.method = f"factual_reasoning ({reasoning_result.reasoning_type})"

                        for step in reasoning_result.steps:
                            solution.reasoning_steps.append(step.to_dict())
                    else:
                        sp2.answer = "Not found in knowledge base"

                solution.sub_problems = [sp1, sp2]
            else:
                # General knowledge request
                definition = knowledge.get('definition', '')
                if definition:
                    sp1.answer = definition
                    solution.final_answer = definition
                    solution.confidence = 0.9
                    solution.solved = True
                else:
                    facts = knowledge.get('facts_about', [])
                    if facts:
                        summary_parts = []
                        for fact in facts[:5]:
                            rel = fact.get('relation', '')
                            target = fact.get('target', '')
                            if rel and target:
                                summary_parts.append(
                                    f"{rel.replace('_', ' ')} {target}"
                                )
                        sp1.answer = '; '.join(summary_parts)
                        solution.final_answer = sp1.answer
                        solution.confidence = 0.7
                        solution.solved = True

                solution.sub_problems = [sp1]
        else:
            sp1.answer = f"'{subject}' not found in knowledge base"
            solution.sub_problems = [sp1]
            solution.final_answer = f"I don't have information about '{subject}' yet."

        return solution

    def _solve_relational(self, problem: str,
                           parsed: Dict = None) -> Solution:
        """Solve a relational query (how are X and Y related?)."""
        solution = Solution(original_problem=problem, method="relational_analysis")

        subject = parsed.get('subject') if parsed else None
        obj = parsed.get('object') if parsed else None

        if not subject or not obj:
            entities = parsed.get('entities', []) if parsed else []
            if len(entities) >= 2:
                subject = subject or entities[0]
                obj = obj or entities[1]

        if not subject or not obj:
            solution.final_answer = "I need two concepts to find a relationship."
            return solution

        # Sub-problem 1: Find connection
        sp1 = SubProblem(
            question=f"How are '{subject}' and '{obj}' connected?"
        )

        if self.kg:
            connection = self.kg.find_connection(subject, obj)

            if connection and connection.get('connected'):
                sp1.solved = True
                sp1.answer = connection.get('explanation', 'Connected')
                sp1.confidence = 0.8

                solution.final_answer = connection.get('explanation', '')
                solution.confidence = 0.8
                solution.solved = True
            else:
                # Try inference
                chains = self.inference.bidirectional_infer(subject, obj)
                if chains:
                    best = chains[0]
                    sp1.solved = True
                    sp1.answer = best.to_explanation()
                    sp1.confidence = best.confidence

                    solution.final_answer = best.to_explanation()
                    solution.confidence = best.confidence
                    solution.solved = True
                    solution.method = "relational_inference"
                else:
                    sp1.answer = f"No connection found between '{subject}' and '{obj}'"

        # Sub-problem 2: Find similarities
        sp2 = SubProblem(
            question=f"What do '{subject}' and '{obj}' have in common?",
            dependencies=[0]
        )

        if self.kg:
            similarities = self.kg.find_similarities(subject, obj)
            shared = similarities.get('shared_categories', [])
            if shared:
                sp2.solved = True
                sp2.answer = f"Shared categories: {', '.join(shared[:5])}"
                sp2.confidence = 0.7

                if not solution.solved:
                    solution.final_answer = sp2.answer
                    solution.confidence = 0.6
                    solution.solved = True

        solution.sub_problems = [sp1, sp2]
        return solution

    def _solve_comparative(self, problem: str,
                            parsed: Dict = None) -> Solution:
        """Solve a comparison query."""
        solution = Solution(original_problem=problem, method="comparative_analysis")

        subject = parsed.get('subject') if parsed else None
        obj = parsed.get('object') if parsed else None

        if not subject or not obj:
            solution.final_answer = "I need two concepts to compare."
            return solution

        if not self.kg:
            solution.final_answer = "Knowledge graph not available."
            return solution

        # Sub-problem 1: Knowledge about A
        sp1 = SubProblem(question=f"What do I know about '{subject}'?")
        ka = self.kg.get_knowledge(subject)
        if ka.get('found'):
            sp1.solved = True
            sp1.answer = f"Found {len(ka.get('facts_about', []))} facts"
            sp1.confidence = 0.9

        # Sub-problem 2: Knowledge about B
        sp2 = SubProblem(question=f"What do I know about '{obj}'?")
        kb = self.kg.get_knowledge(obj)
        if kb.get('found'):
            sp2.solved = True
            sp2.answer = f"Found {len(kb.get('facts_about', []))} facts"
            sp2.confidence = 0.9

        # Sub-problem 3: Find similarities and differences
        sp3 = SubProblem(
            question=f"Compare '{subject}' and '{obj}'",
            dependencies=[0, 1]
        )

        if sp1.solved and sp2.solved:
            similarities = self.kg.find_similarities(subject, obj)
            shared_cats = similarities.get('shared_categories', [])
            sim_score = similarities.get('similarity_score', 0)

            # Build comparison
            comparison_parts = []

            if shared_cats:
                comparison_parts.append(
                    f"Both are related to: {', '.join(shared_cats[:5])}"
                )

            # Find unique facts for each
            facts_a = {f.get('relation', '') for f in ka.get('facts_about', [])}
            facts_b = {f.get('relation', '') for f in kb.get('facts_about', [])}

            unique_a = facts_a - facts_b
            unique_b = facts_b - facts_a

            if unique_a:
                comparison_parts.append(
                    f"{subject} specifically: {', '.join(list(unique_a)[:3])}"
                )
            if unique_b:
                comparison_parts.append(
                    f"{obj} specifically: {', '.join(list(unique_b)[:3])}"
                )

            comparison_parts.append(f"Similarity score: {sim_score:.0%}")

            sp3.answer = '\n'.join(comparison_parts)
            sp3.confidence = 0.7
            sp3.solved = True

            solution.final_answer = sp3.answer
            solution.confidence = 0.7
            solution.solved = True

        solution.sub_problems = [sp1, sp2, sp3]
        return solution

    def _solve_causal(self, problem: str,
                       parsed: Dict = None) -> Solution:
        """Solve a causal/why question."""
        solution = Solution(original_problem=problem, method="causal_reasoning")

        subject = parsed.get('subject') if parsed else None
        if not subject:
            key_terms = parsed.get('key_terms', []) if parsed else []
            subject = key_terms[0] if key_terms else None

        if not subject or not self.kg:
            solution.final_answer = "I need more information to explain causality."
            return solution

        # Look for causal relations
        sp1 = SubProblem(question=f"What causes or explains '{subject}'?")

        causal_relations = ['caused_by', 'leads_to', 'requires', 'because_of']

        causes = []
        for rel in causal_relations:
            facts = self.kg.query(subject=subject, relation=rel)
            for fact in facts:
                causes.append({
                    'relation': rel,
                    'target': fact.get('object', ''),
                    'confidence': fact.get('confidence', 0.5)
                })

        if causes:
            sp1.solved = True
            sp1.answer = '; '.join(
                f"{c['relation'].replace('_', ' ')} {c['target']}"
                for c in causes[:5]
            )
            sp1.confidence = max(c['confidence'] for c in causes)

            solution.final_answer = sp1.answer
            solution.confidence = sp1.confidence
            solution.solved = True
        else:
            # Try inference
            result = self.logic.reason(subject, 'caused_by')
            if result.proved:
                sp1.solved = True
                sp1.answer = result.conclusion.to_natural()
                sp1.confidence = result.confidence
                sp1.reasoning = result

                solution.final_answer = sp1.answer
                solution.confidence = result.confidence
                solution.solved = True
                solution.method = "causal_inference"
            else:
                sp1.answer = f"No causal information found for '{subject}'"

        solution.sub_problems = [sp1]
        return solution

    def _solve_verification(self, problem: str,
                             parsed: Dict = None) -> Solution:
        """Solve a verification/yes-no question."""
        solution = Solution(original_problem=problem, method="verification")

        subject = parsed.get('subject') if parsed else None
        relation = parsed.get('relation', 'is_a') if parsed else 'is_a'
        obj = parsed.get('object') if parsed else None

        if not subject or not obj:
            solution.final_answer = "I need a specific claim to verify."
            return solution

        sp1 = SubProblem(
            question=f"Is it true that {subject} {relation.replace('_', ' ')} {obj}?"
        )

        # Use logic engine to verify
        result = self.logic.deduce(subject, relation, obj)

        if result.proved:
            sp1.solved = True
            sp1.answer = f"Yes, confirmed with {result.confidence:.0%} confidence"
            sp1.confidence = result.confidence
            sp1.reasoning = result

            solution.final_answer = f"Yes. {result.conclusion.to_natural()}"
            solution.confidence = result.confidence
            solution.solved = True

            for step in result.steps:
                solution.reasoning_steps.append(step.to_dict())
        else:
            # Check if the opposite is true
            negated = self.logic.deduce(subject, relation)
            if negated.proved and negated.conclusion:
                actual = negated.conclusion.obj
                if actual.lower() != obj.lower():
                    sp1.answer = f"No. Actually, {subject} {relation.replace('_', ' ')} {actual}"
                    sp1.solved = True
                    sp1.confidence = negated.confidence

                    solution.final_answer = sp1.answer
                    solution.confidence = negated.confidence
                    solution.solved = True
                else:
                    sp1.answer = "Unable to verify or deny"
            else:
                sp1.answer = "Not enough information to verify"
                solution.final_answer = (
                    f"I don't have enough information to verify whether "
                    f"{subject} {relation.replace('_', ' ')} {obj}."
                )

        solution.sub_problems = [sp1]
        return solution

    def _solve_list(self, problem: str,
                     parsed: Dict = None) -> Solution:
        """Solve a list query."""
        solution = Solution(original_problem=problem, method="list_query")

        subject = parsed.get('subject') if parsed else None
        relation = parsed.get('relation') if parsed else None

        if not subject or not self.kg:
            solution.final_answer = "I need to know what to list."
            return solution

        sp1 = SubProblem(
            question=f"Find items related to '{subject}'"
        )

        # Get related concepts
        if relation:
            items = self.kg.query(relation=relation, obj=subject)
            if not items:
                items = self.kg.query(subject=subject, relation=relation)
        else:
            items = self.kg.get_related_concepts(subject) if hasattr(self.kg, 'get_related_concepts') else []
            if not items:
                knowledge = self.kg.get_knowledge(subject)
                items = knowledge.get('facts_about', []) if knowledge.get('found') else []

        if items:
            sp1.solved = True
            sp1.confidence = 0.8

            item_labels = []
            for item in items[:20]:
                if isinstance(item, dict):
                    label = item.get('subject', item.get('label',
                            item.get('target', str(item))))
                    item_labels.append(label)
                else:
                    item_labels.append(str(item))

            sp1.answer = f"Found {len(item_labels)} items"
            solution.final_answer = '\n'.join(
                f"• {label}" for label in item_labels
            )
            solution.confidence = 0.8
            solution.solved = True
        else:
            sp1.answer = f"No items found for '{subject}'"
            solution.final_answer = f"I couldn't find a list related to '{subject}'."

        solution.sub_problems = [sp1]
        return solution

    def _solve_compositional(self, problem: str,
                              parsed: Dict = None) -> Solution:
        """Solve a multi-part compositional problem."""
        solution = Solution(
            original_problem=problem,
            method="compositional_decomposition"
        )

        # Decompose into sub-questions
        sub_questions = self._decompose_problem(problem, parsed)

        for i, sq in enumerate(sub_questions):
            sp = SubProblem(
                question=sq['question'],
                problem_type=sq.get('type', 'factual'),
                dependencies=sq.get('dependencies', [])
            )

            # Solve each sub-problem
            sub_solution = self.solve(sq['question'], sq.get('parsed'))

            if sub_solution.solved:
                sp.solved = True
                sp.answer = sub_solution.final_answer
                sp.confidence = sub_solution.confidence
            else:
                sp.answer = "Could not solve this sub-problem"

            solution.sub_problems.append(sp)

        # Combine answers
        solved_parts = [sp for sp in solution.sub_problems if sp.solved]
        if solved_parts:
            combined = '\n'.join(
                f"{sp.question}\n→ {sp.answer}"
                for sp in solved_parts
            )
            solution.final_answer = combined
            solution.confidence = min(
                sp.confidence for sp in solved_parts
            )
            solution.solved = True

        return solution

    def _solve_general(self, problem: str,
                        parsed: Dict = None) -> Solution:
        """General-purpose solver for unclassified problems."""
        # Try factual first
        solution = self._solve_factual(problem, parsed)

        if not solution.solved:
            # Try relational
            solution = self._solve_relational(problem, parsed)

        return solution

    def _decompose_problem(self, problem: str,
                            parsed: Dict = None) -> List[Dict]:
        """Decompose a complex problem into sub-questions."""
        sub_questions = []

        # Simple decomposition: split on conjunctions
        parts = problem.replace(' and ', '|').replace(' also ', '|').split('|')

        for part in parts:
            part = part.strip()
            if len(part) > 5:
                sub_questions.append({
                    'question': part,
                    'type': 'factual',
                    'parsed': parsed
                })

        if not sub_questions:
            sub_questions.append({
                'question': problem,
                'type': 'factual',
                'parsed': parsed
            })

        return sub_questions

    # ==========================================
    # STATS
    # ==========================================

    def get_stats(self) -> Dict:
        """Get solver statistics."""
        return self._stats.copy()

    def __repr__(self):
        total = self._stats['problems_solved'] + self._stats['problems_failed']
        return (
            f"<ProblemSolver: {total} attempted, "
            f"{self._stats['problems_solved']} solved>"
        )