"""Calendar alignment and continuation checks for partial-year HIV surveillance."""

from datetime import date
import unittest

import numpy as np

from fit_model import NextYearHIVWindow
from interim_2026 import WINDOW
from model import IH, STATE_NAMES, U, Inputs, Simulation


class InterimHIV(unittest.TestCase):
    def test_inclusive_calendar_window_against_analytic_diagnosis_count(self):
        self.assertEqual((WINDOW.last_day - WINDOW.start).days + 1, 322)
        history = Simulation(np.zeros(15), np.full(15, .005), np.ones(15))
        stock = np.zeros((len(STATE_NAMES), 3))
        stock[IH, U] = 10_000.
        settings = Inputs()
        hazard = settings.diagnosis + settings.hiv_death
        # Advancement U -> advanced U preserves diagnosis and death hazards.
        expected = (stock[IH, U] * settings.diagnosis / hazard
                    * (np.exp(-hazard*3/365) - np.exp(-hazard*325/365)))
        actual = WINDOW.expected(history, stock, [0., .1, 0., 0., 2500.])
        self.assertAlmostEqual(actual, expected, places=6)

    def test_full_next_year_matches_uninterrupted_model_in_leap_year(self):
        theta = (15.4, .05, .30, .323, 5479.)
        history = Simulation([410_000.], [.0052], [1.])
        full = Simulation([410_000., 410_000.], [.0052, .0052], [1., 1.])
        _, states, valid = history(theta)
        annual, _, valid2 = full(theta)
        self.assertTrue(valid and valid2)
        window = NextYearHIVWindow(date(2012, 1, 1), date(2012, 12, 31), 0)
        self.assertAlmostEqual(window.expected(history, states[-1], theta), annual[-1, 1], places=8)

    def test_window_outside_future_year_raises(self):
        model = Simulation([400_000.], [.0052], [1.])
        with self.assertRaises(ValueError):
            WINDOW.expected(model, None, None)


if __name__ == "__main__":
    unittest.main()
