"""Verify evaluation cost controls (time-based val/test cadence)."""

from __future__ import annotations

import unittest
from importlib import import_module

Schedule = import_module(
    "keypoints.engine.evaluation_schedule"
).EvaluationSchedule


class ScheduleTests(unittest.TestCase):
    """Exercise time-based cadence without loading any data or model."""

    def test_baseline_intervals_and_final_validation(self) -> None:
        """Validate fifth/final epochs and keep test on a separate clock."""
        schedule = Schedule.from_config({})
        self.assertFalse(schedule.due_val(1, 100))
        schedule.observe_val(5, 100, 5, 500, 5000)
        self.assertEqual(schedule.next_val, 10)
        self.assertFalse(schedule.due_val(2, 100))
        self.assertTrue(schedule.due_val(10, 100))
        self.assertTrue(schedule.due_val(100, 100))
        self.assertFalse(schedule.due_test(9))
        self.assertTrue(schedule.due_test(10))

    def test_expensive_eval_widens_interval_and_skips_periodic_test(
        self,
    ) -> None:
        """Reduce evaluation overhead using measured time, never accuracy."""
        schedule = Schedule.from_config({})
        schedule.observe_val(1, 10, 40, 500, 5000)
        self.assertEqual(schedule.next_val, 40)
        self.assertFalse(schedule.due_test(10))
        self.assertTrue(schedule.due_val(100, 100))

    def test_measured_slow_test_disables_further_periodic_passes(self) -> None:
        """A slow measured test overrides the initial cheap estimate."""
        schedule = Schedule.from_config({})
        schedule.observe_test(10, 400)
        self.assertFalse(schedule.due_test(20))
