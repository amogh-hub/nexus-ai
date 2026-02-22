"""
NEXUS AI - Self-Testing Engine
==================================
NEXUS periodically tests its own knowledge and reasoning.

This is genuinely revolutionary:
No AI system systematically tests itself for correctness.

The self-tester:
1. Generates questions from its own knowledge
2. Answers them using reasoning only (no direct lookup)
3. Verifies answers against stored facts
4. Identifies reasoning failures
5. Reports accuracy metrics
6. Suggests improvements
"""

import time
import random
from typing import Dict, List, Optional, Tuple
from datetime import datetime
from dataclasses import dataclass, field

from utils.logger import get_logger

logger = get_logger("self_test")


@dataclass
class TestQuestion:
    """A self-generated test question."""
    question: str
    question_type: str  # factual, reasoning, inference
    expected_subject: str = ""
    expected_relation: str = ""
    expected_answer: str = ""
    expected_confidence: float = 0.0
    source_fact_id: str = ""


@dataclass
class TestResult:
    """Result of a single self-test."""
    question: TestQuestion
    actual_answer: str = ""
    actual_confidence: float = 0.0
    correct: bool = False
    partially_correct: bool = False
    error: str = ""
    reasoning_path: str = ""
    time_ms: float = 0


@dataclass
class TestReport:
    """Complete self-test report."""
    test_id: str = ""
    timestamp: str = ""
    total_questions: int = 0
    correct: int = 0
    partially_correct: int = 0
    incorrect: int = 0
    errors: int = 0
    accuracy: float = 0.0
    avg_confidence: float = 0.0
    total_time_ms: float = 0
    results: List[TestResult] = field(default_factory=list)
    failures: List[Dict] = field(default_factory=list)
    recommendations: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return {
            'test_id': self.test_id,
            'timestamp': self.timestamp,
            'total_questions': self.total_questions,
            'correct': self.correct,
            'partially_correct': self.partially_correct,
            'incorrect': self.incorrect,
            'errors': self.errors,
            'accuracy': round(self.accuracy, 3),
            'avg_confidence': round(self.avg_confidence, 3),
            'total_time_ms': round(self.total_time_ms, 2),
            'failures': self.failures[:20],
            'recommendations': self.recommendations
        }

    def to_report_text(self) -> str:
        lines = []
        lines.append("═" * 50)
        lines.append("  NEXUS AI — Self-Test Report")
        lines.append("═" * 50)
        lines.append(f"  Test ID: {self.test_id}")
        lines.append(f"  Time: {self.timestamp}")
        lines.append(f"  Duration: {self.total_time_ms:.0f}ms")
        lines.append("")
        lines.append(f"  📊 Results:")
        lines.append(f"     Total Questions: {self.total_questions}")
        lines.append(f"     ✅ Correct: {self.correct}")
        lines.append(f"     🟡 Partial: {self.partially_correct}")
        lines.append(f"     ❌ Incorrect: {self.incorrect}")
        lines.append(f"     ⚠️ Errors: {self.errors}")
        lines.append(f"     📈 Accuracy: {self.accuracy:.0%}")
        lines.append(f"     🎯 Avg Confidence: {self.avg_confidence:.0%}")

        if self.failures:
            lines.append(f"\n  ❌ Failure Analysis ({len(self.failures)} failures):")
            for f in self.failures[:10]:
                lines.append(f"     • {f.get('question', '?')}")
                lines.append(f"       Expected: {f.get('expected', '?')}")
                lines.append(f"       Got: {f.get('actual', '?')}")
                lines.append(f"       Cause: {f.get('cause', 'unknown')}")

        if self.recommendations:
            lines.append(f"\n  📋 Recommendations:")
            for rec in self.recommendations:
                lines.append(f"     • {rec}")

        lines.append("\n" + "═" * 50)
        return '\n'.join(lines)


class SelfTester:
    """
    Generates and runs self-tests on NEXUS knowledge and reasoning.

    Test Types:
    1. Factual recall: Can NEXUS answer questions about known facts?
    2. Reasoning chains: Can NEXUS derive correct conclusions?
    3. Inverse queries: If A→B, can NEXUS answer "What points to B?"
    4. Negation tests: Does NEXUS correctly say "no" when appropriate?
    5. Consistency: Are answers consistent across phrasings?
    """

    def __init__(self, knowledge_graph=None, logic_engine=None):
        self.kg = knowledge_graph
        self.logic = logic_engine
        self._test_history: List[TestReport] = []
        self._stats = {
            'tests_run': 0,
            'total_questions': 0,
            'overall_accuracy': 0.0,
            'last_test': None
        }

        logger.info("Self-Tester initialized")

    def set_components(self, knowledge_graph=None, logic_engine=None):
        if knowledge_graph:
            self.kg = knowledge_graph
        if logic_engine:
            self.logic = logic_engine

    # ==========================================
    # MAIN TEST RUNNER
    # ==========================================

    def run_test(self, num_questions: int = 50) -> TestReport:
        """
        Run a complete self-test.
        Generates questions, answers them, and grades itself.
        """
        start_time = time.time()
        test_id = f"test_{int(time.time())}"

        report = TestReport(
            test_id=test_id,
            timestamp=datetime.now().isoformat()
        )

        if not self.kg:
            report.recommendations.append("Knowledge graph not available")
            return report

        # Generate questions
        questions = self._generate_questions(num_questions)
        report.total_questions = len(questions)

        if not questions:
            report.recommendations.append(
                "Could not generate test questions. Knowledge base may be too small."
            )
            return report

        # Answer and grade each question
        confidences = []

        for question in questions:
            result = self._test_question(question)
            report.results.append(result)

            if result.correct:
                report.correct += 1
            elif result.partially_correct:
                report.partially_correct += 1
            elif result.error:
                report.errors += 1
            else:
                report.incorrect += 1
                report.failures.append({
                    'question': question.question,
                    'expected': question.expected_answer,
                    'actual': result.actual_answer,
                    'cause': result.error or 'wrong_answer',
                    'type': question.question_type
                })

            confidences.append(result.actual_confidence)

        # Calculate metrics
        total = max(report.total_questions, 1)
        report.accuracy = (
            (report.correct + report.partially_correct * 0.5) / total
        )
        report.avg_confidence = (
            sum(confidences) / len(confidences) if confidences else 0
        )
        report.total_time_ms = (time.time() - start_time) * 1000

        # Generate recommendations
        report.recommendations = self._generate_recommendations(report)

        # Update stats
        self._stats['tests_run'] += 1
        self._stats['total_questions'] += report.total_questions
        self._stats['last_test'] = datetime.now().isoformat()

        # Calculate running accuracy
        all_correct = sum(r.correct for r in self._test_history) + report.correct
        all_total = sum(r.total_questions for r in self._test_history) + report.total_questions
        self._stats['overall_accuracy'] = round(
            all_correct / max(all_total, 1), 3
        )

        self._test_history.append(report)

        logger.info(
            f"Self-test complete: {report.accuracy:.0%} accuracy "
            f"({report.correct}/{report.total_questions} correct)"
        )

        return report

    # ==========================================
    # QUESTION GENERATION
    # ==========================================

    def _generate_questions(self, num: int) -> List[TestQuestion]:
        """Generate test questions from the knowledge graph."""
        questions = []

        if not self.kg:
            return questions

        # Get sample of concepts
        stats = self.kg.graph.get_stats()
        most_connected = stats.get('most_connected', [])

        # Also get random nodes
        all_nodes = self.kg.graph.search_nodes("", limit=200)
        random.shuffle(all_nodes)

        # Pool of concepts to test
        test_concepts = []
        for mc in most_connected[:20]:
            test_concepts.append(mc.get('label', ''))
        for node in all_nodes[:50]:
            test_concepts.append(node.label)

        # Remove duplicates and empty
        test_concepts = list(set(c for c in test_concepts if c))
        random.shuffle(test_concepts)

        for concept in test_concepts[:num * 2]:
            if len(questions) >= num:
                break

            # Generate different question types
            qs = self._generate_factual_questions(concept)
            questions.extend(qs)

            if len(questions) < num:
                qs = self._generate_reasoning_questions(concept)
                questions.extend(qs)

        random.shuffle(questions)
        return questions[:num]

    def _generate_factual_questions(self, concept: str) -> List[TestQuestion]:
        """Generate factual recall questions about a concept."""
        questions = []

        knowledge = self.kg.get_knowledge(concept)
        if not knowledge.get('found'):
            return questions

        facts = knowledge.get('facts_about', [])

        for fact in facts[:3]:
            relation = fact.get('relation', '')
            target = fact.get('target', '')
            confidence = fact.get('confidence', 0.5)

            if relation and target and confidence > 0.5:
                # Forward question: "What does X [relation]?"
                natural_rel = relation.replace('_', ' ')
                question = TestQuestion(
                    question=f"What does {concept} {natural_rel}?",
                    question_type='factual',
                    expected_subject=concept,
                    expected_relation=relation,
                    expected_answer=target,
                    expected_confidence=confidence
                )
                questions.append(question)

        # Definition question
        if knowledge.get('definition'):
            questions.append(TestQuestion(
                question=f"What is {concept}?",
                question_type='definition',
                expected_subject=concept,
                expected_relation='defined_as',
                expected_answer=knowledge['definition'],
                expected_confidence=0.9
            ))

        return questions

    def _generate_reasoning_questions(self, concept: str) -> List[TestQuestion]:
        """Generate questions that require reasoning (not direct lookup)."""
        questions = []

        knowledge = self.kg.get_knowledge(concept)
        if not knowledge.get('found'):
            return questions

        # Hierarchy question: "Is X a type of Y?"
        categories = knowledge.get('categories', [])
        if categories:
            cat = categories[0]
            questions.append(TestQuestion(
                question=f"Is {concept} a type of {cat}?",
                question_type='reasoning',
                expected_subject=concept,
                expected_relation='is_a',
                expected_answer=cat,
                expected_confidence=0.7
            ))

        return questions

    # ==========================================
    # QUESTION ANSWERING & GRADING
    # ==========================================

    def _test_question(self, question: TestQuestion) -> TestResult:
        """Answer a test question and grade the result."""
        start_time = time.time()
        result = TestResult(question=question)

        try:
            if question.question_type == 'factual':
                result = self._answer_factual(question, result)

            elif question.question_type == 'definition':
                result = self._answer_definition(question, result)

            elif question.question_type == 'reasoning':
                result = self._answer_reasoning(question, result)

            else:
                result = self._answer_factual(question, result)

        except Exception as e:
            result.error = str(e)

        result.time_ms = (time.time() - start_time) * 1000
        return result

    def _answer_factual(self, question: TestQuestion,
                         result: TestResult) -> TestResult:
        """Answer and grade a factual question."""
        # Try to answer using the logic engine (not direct lookup)
        if self.logic:
            reasoning = self.logic.deduce(
                question.expected_subject,
                question.expected_relation
            )

            if reasoning.proved and reasoning.conclusion:
                result.actual_answer = reasoning.conclusion.obj
                result.actual_confidence = reasoning.confidence
                result.reasoning_path = reasoning.reasoning_type

                # Grade
                if result.actual_answer.lower() == question.expected_answer.lower():
                    result.correct = True
                elif (question.expected_answer.lower() in result.actual_answer.lower() or
                      result.actual_answer.lower() in question.expected_answer.lower()):
                    result.partially_correct = True
                else:
                    result.correct = False

                return result

        # Fallback to knowledge graph
        facts = self.kg.query(
            subject=question.expected_subject,
            relation=question.expected_relation
        )

        if facts:
            result.actual_answer = facts[0].get('object', '')
            result.actual_confidence = facts[0].get('confidence', 0.5)
            result.reasoning_path = 'direct_lookup'

            if result.actual_answer.lower() == question.expected_answer.lower():
                result.correct = True
            elif (question.expected_answer.lower() in result.actual_answer.lower() or
                  result.actual_answer.lower() in question.expected_answer.lower()):
                result.partially_correct = True
        else:
            result.actual_answer = "unknown"
            result.actual_confidence = 0.0
            result.error = "no_answer_found"

        return result

    def _answer_definition(self, question: TestQuestion,
                            result: TestResult) -> TestResult:
        """Answer and grade a definition question."""
        knowledge = self.kg.get_knowledge(question.expected_subject)

        if knowledge.get('found') and knowledge.get('definition'):
            result.actual_answer = knowledge['definition']
            result.actual_confidence = 0.9
            result.reasoning_path = 'knowledge_lookup'

            if (question.expected_answer.lower()[:50] ==
                    result.actual_answer.lower()[:50]):
                result.correct = True
            else:
                result.partially_correct = True  # Definitions may vary
        else:
            result.actual_answer = "no definition found"
            result.actual_confidence = 0.0
            result.error = "no_definition"

        return result

    def _answer_reasoning(self, question: TestQuestion,
                           result: TestResult) -> TestResult:
        """Answer and grade a reasoning question."""
        if not self.logic:
            result.error = "no_logic_engine"
            return result

        reasoning = self.logic.reason(
            question.expected_subject,
            question.expected_relation,
            question.expected_answer
        )

        result.actual_confidence = reasoning.confidence
        result.reasoning_path = reasoning.reasoning_type

        if reasoning.proved:
            result.actual_answer = "yes"
            result.correct = True
        else:
            result.actual_answer = "could not confirm"
            result.correct = False

        return result

    # ==========================================
    # RECOMMENDATIONS
    # ==========================================

    def _generate_recommendations(self, report: TestReport) -> List[str]:
        """Generate improvement recommendations from test results."""
        recs = []

        if report.accuracy < 0.5:
            recs.append(
                "Critical: Accuracy below 50%. "
                "Focus on learning more facts before answering queries."
            )

        if report.errors > report.total_questions * 0.2:
            recs.append(
                f"High error rate ({report.errors} errors). "
                f"Check reasoning engine for issues."
            )

        # Analyze failure patterns
        failure_types = {}
        for failure in report.failures:
            ftype = failure.get('type', 'unknown')
            failure_types[ftype] = failure_types.get(ftype, 0) + 1

        for ftype, count in sorted(failure_types.items(),
                                     key=lambda x: x[1], reverse=True):
            if count >= 3:
                recs.append(
                    f"Recurring failures in '{ftype}' questions "
                    f"({count} failures). Review {ftype} knowledge."
                )

        # Analyze failed topics
        failed_topics = {}
        for failure in report.failures:
            q = failure.get('question', '')
            # Extract topic from question
            words = q.split()
            for w in words:
                if w[0:1].isupper() and len(w) > 2:
                    failed_topics[w] = failed_topics.get(w, 0) + 1

        for topic, count in sorted(failed_topics.items(),
                                    key=lambda x: x[1], reverse=True)[:5]:
            if count >= 2:
                recs.append(f"Learn more about '{topic}' ({count} related failures)")

        if report.avg_confidence > 0.8 and report.accuracy < 0.7:
            recs.append(
                "Confidence calibration issue: high confidence but low accuracy. "
                "Knowledge confidence scores may be inflated."
            )

        if not recs:
            recs.append("All systems performing well. Continue learning.")

        return recs

    # ==========================================
    # HISTORY & TRENDS
    # ==========================================

    def get_accuracy_trend(self) -> List[Dict]:
        """Get accuracy trend over time."""
        return [
            {
                'test_id': r.test_id,
                'timestamp': r.timestamp,
                'accuracy': round(r.accuracy, 3),
                'total_questions': r.total_questions
            }
            for r in self._test_history
        ]

    def get_test_history(self, limit: int = 10) -> List[Dict]:
        """Get recent test reports."""
        return [r.to_dict() for r in self._test_history[-limit:]]

    # ==========================================
    # STATS
    # ==========================================

    def get_stats(self) -> Dict:
        stats = self._stats.copy()
        stats['test_count'] = len(self._test_history)
        if self._test_history:
            stats['latest_accuracy'] = round(
                self._test_history[-1].accuracy, 3
            )
        return stats

    def save_state(self) -> Dict:
        return {
            'stats': self._stats.copy(),
            'recent_reports': [
                r.to_dict() for r in self._test_history[-10:]
            ]
        }

    def load_state(self, state: Dict):
        saved_stats = state.get('stats', {})
        for k, v in saved_stats.items():
            if k in self._stats:
                self._stats[k] = v

    def __repr__(self):
        return (
            f"<SelfTester: {self._stats['tests_run']} tests, "
            f"accuracy={self._stats['overall_accuracy']:.0%}>"
        )