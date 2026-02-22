"""
NEXUS AI - Confidence Calibrator
====================================
Ensures NEXUS's confidence scores are ACCURATE.

The problem: An AI that says "90% confident" should be right
90% of the time. Most AIs have terrible calibration.

NEXUS tracks its accuracy at each confidence level and
adjusts to ensure honest confidence reporting.

This is TRUST ENGINEERING.
"""

import time
from typing import Dict, List, Tuple
from collections import defaultdict
from datetime import datetime

from utils.logger import get_logger

logger = get_logger("calibration")


class ConfidenceCalibrator:
    """
    Tracks and calibrates confidence scores.

    When NEXUS says "80% confident", this system ensures
    that answers at 80% confidence are actually correct ~80% of the time.

    Method:
    1. Track all predictions with their confidence
    2. Group by confidence bracket
    3. Calculate actual accuracy per bracket
    4. Build calibration curve
    5. Adjust future confidence scores accordingly
    """

    def __init__(self):
        # Track predictions: confidence_bracket -> [correct, incorrect]
        self._brackets: Dict[str, Dict[str, int]] = {}
        self._bracket_names = [
            '0-10', '10-20', '20-30', '30-40', '40-50',
            '50-60', '60-70', '70-80', '80-90', '90-100'
        ]

        for name in self._bracket_names:
            self._brackets[name] = {'correct': 0, 'incorrect': 0}

        # Calibration adjustments
        self._calibration_map: Dict[str, float] = {}

        # History
        self._prediction_history: List[Dict] = []
        self._max_history = 10000

        self._stats = {
            'predictions_tracked': 0,
            'calibrations_run': 0,
            'avg_calibration_error': 0.0,
            'is_well_calibrated': False
        }

        logger.info("Confidence Calibrator initialized")

    # ==========================================
    # TRACKING PREDICTIONS
    # ==========================================

    def record_prediction(self, confidence: float,
                           was_correct: bool, topic: str = ""):
        """Record a prediction outcome for calibration tracking."""
        bracket = self._get_bracket(confidence)

        if was_correct:
            self._brackets[bracket]['correct'] += 1
        else:
            self._brackets[bracket]['incorrect'] += 1

        self._prediction_history.append({
            'confidence': confidence,
            'correct': was_correct,
            'bracket': bracket,
            'topic': topic,
            'timestamp': datetime.now().isoformat()
        })

        # Trim history
        if len(self._prediction_history) > self._max_history:
            self._prediction_history = self._prediction_history[-self._max_history:]

        self._stats['predictions_tracked'] += 1

    def _get_bracket(self, confidence: float) -> str:
        """Get the bracket name for a confidence value."""
        confidence = max(0.0, min(1.0, confidence))
        index = min(int(confidence * 10), 9)
        return self._bracket_names[index]

    # ==========================================
    # CALIBRATION ANALYSIS
    # ==========================================

    def calibrate(self) -> Dict:
        """
        Run calibration analysis.
        Compares stated confidence vs actual accuracy.
        """
        self._stats['calibrations_run'] += 1
        results = {}
        total_error = 0.0
        brackets_with_data = 0

        for bracket_name in self._bracket_names:
            data = self._brackets[bracket_name]
            total = data['correct'] + data['incorrect']

            if total == 0:
                results[bracket_name] = {
                    'stated_confidence': self._bracket_midpoint(bracket_name),
                    'actual_accuracy': None,
                    'total_predictions': 0,
                    'calibration_error': None
                }
                continue

            actual_accuracy = data['correct'] / total
            stated_confidence = self._bracket_midpoint(bracket_name)
            calibration_error = abs(actual_accuracy - stated_confidence)

            results[bracket_name] = {
                'stated_confidence': stated_confidence,
                'actual_accuracy': round(actual_accuracy, 3),
                'total_predictions': total,
                'correct': data['correct'],
                'incorrect': data['incorrect'],
                'calibration_error': round(calibration_error, 3),
                'overconfident': actual_accuracy < stated_confidence,
                'underconfident': actual_accuracy > stated_confidence
            }

            # Build calibration adjustment
            if total >= 5:
                self._calibration_map[bracket_name] = actual_accuracy

            total_error += calibration_error
            brackets_with_data += 1

        # Average calibration error
        if brackets_with_data > 0:
            avg_error = total_error / brackets_with_data
            self._stats['avg_calibration_error'] = round(avg_error, 3)
            self._stats['is_well_calibrated'] = avg_error < 0.15
        else:
            self._stats['avg_calibration_error'] = 0.0

        return {
            'brackets': results,
            'avg_calibration_error': self._stats['avg_calibration_error'],
            'is_well_calibrated': self._stats['is_well_calibrated'],
            'total_predictions': self._stats['predictions_tracked']
        }

    def _bracket_midpoint(self, bracket_name: str) -> float:
        """Get the midpoint confidence for a bracket."""
        parts = bracket_name.split('-')
        low = int(parts[0]) / 100
        high = int(parts[1]) / 100
        return (low + high) / 2

    # ==========================================
    # CONFIDENCE ADJUSTMENT
    # ==========================================

    def adjust_confidence(self, raw_confidence: float) -> float:
        """
        Adjust a confidence score based on calibration data.

        If NEXUS tends to be overconfident at 80%
        (actual accuracy is only 60%), this adjusts
        80% down to ~60%.
        """
        bracket = self._get_bracket(raw_confidence)

        if bracket in self._calibration_map:
            # Blend raw confidence with calibrated confidence
            calibrated = self._calibration_map[bracket]
            # 50% original, 50% calibrated
            adjusted = raw_confidence * 0.5 + calibrated * 0.5
            return max(0.0, min(1.0, adjusted))

        return raw_confidence

    def get_reliability_at_confidence(self, confidence: float) -> Dict:
        """
        At a given confidence level, how reliable are we actually?
        """
        bracket = self._get_bracket(confidence)
        data = self._brackets[bracket]
        total = data['correct'] + data['incorrect']

        if total == 0:
            return {
                'confidence': confidence,
                'actual_accuracy': 'unknown',
                'sample_size': 0,
                'recommendation': 'Not enough data to assess reliability'
            }

        actual = data['correct'] / total

        rec = ""
        if actual >= confidence - 0.1:
            rec = "Well calibrated at this level"
        elif actual < confidence * 0.5:
            rec = "Significantly overconfident — treat with caution"
        else:
            rec = "Slightly overconfident — minor adjustment recommended"

        return {
            'confidence': confidence,
            'actual_accuracy': round(actual, 3),
            'sample_size': total,
            'overconfident': actual < confidence,
            'recommendation': rec
        }

    # ==========================================
    # REPORTING
    # ==========================================

    def get_calibration_report(self) -> str:
        """Generate human-readable calibration report."""
        cal = self.calibrate()
        lines = []
        lines.append("═" * 50)
        lines.append("  NEXUS AI — Confidence Calibration Report")
        lines.append("═" * 50)
        lines.append("")

        for bracket_name in self._bracket_names:
            data = cal['brackets'].get(bracket_name, {})
            total = data.get('total_predictions', 0)

            if total == 0:
                lines.append(f"  {bracket_name}%: No data")
                continue

            stated = data['stated_confidence']
            actual = data['actual_accuracy']
            error = data['calibration_error']

            bar_len = int(actual * 30) if actual else 0
            bar = '█' * bar_len + '░' * (30 - bar_len)

            overconf = "⬆️ over" if data.get('overconfident') else "⬇️ under"

            lines.append(
                f"  {bracket_name}%: [{bar}] "
                f"actual={actual:.0%} "
                f"(n={total}, error={error:.0%} {overconf})"
            )

        lines.append("")
        lines.append(
            f"  Average Calibration Error: "
            f"{cal['avg_calibration_error']:.1%}"
        )
        lines.append(
            f"  Well Calibrated: "
            f"{'✅ Yes' if cal['is_well_calibrated'] else '❌ No'}"
        )
        lines.append("═" * 50)

        return '\n'.join(lines)

    def get_stats(self) -> Dict:
        return self._stats.copy()

    def save_state(self) -> Dict:
        return {
            'brackets': self._brackets,
            'calibration_map': self._calibration_map,
            'stats': self._stats.copy(),
            'recent_history': self._prediction_history[-500:]
        }

    def load_state(self, state: Dict):
        if 'brackets' in state:
            for k, v in state['brackets'].items():
                if k in self._brackets:
                    self._brackets[k] = v

        if 'calibration_map' in state:
            self._calibration_map = state['calibration_map']

        saved_stats = state.get('stats', {})
        for k, v in saved_stats.items():
            if k in self._stats:
                self._stats[k] = v

        self._prediction_history = state.get('recent_history', [])

    def __repr__(self):
        return (
            f"<ConfidenceCalibrator: "
            f"{self._stats['predictions_tracked']} tracked, "
            f"error={self._stats['avg_calibration_error']:.1%}>"
        )