import unittest
from dataclasses import replace

import numpy as np

from model import ART, IH, IT, ITH, REPORT_NAMES, S, STATE_NAMES, TH, TTH, U, Inputs, flows
from art_tb_reference import enrollment_for_both


class ReferenceHazardTest(unittest.TestCase):
    def test_threshold_satisfies_both_deadlines(self):
        gap = lambda rate: max(.00025 - rate, .00022 - rate)
        solved = enrollment_for_both(gap, gap(0.))
        self.assertAlmostEqual(solved, .00025, places=10)
        self.assertLessEqual(gap(solved), 0.)
        self.assertEqual(enrollment_for_both(lambda rate: -.1, -.1), 0.)
        self.assertTrue(np.isnan(enrollment_for_both(lambda rate: 2. - rate, 2.)))

    def test_reference_multiplier_changes_only_tb_acquisition_from_art(self):
        state = np.zeros((len(STATE_NAMES), 3))
        state[S, U], state[IT, U], state[IH, U], state[TH, ART] = 30000., 20., 300., 1000.
        counter = REPORT_NAMES.index("tb_onsets_from_T_H")
        for delayed in (False, True):
            primary = Inputs(art_tb_delayed=delayed)
            alternative = replace(primary, art_tb_reference_multiplier=primary.relative_tb_risk)
            def evaluate(inputs):
                return flows(state, 16., .2, 0., .006, 1., inputs.rates())
            dx, ev = evaluate(primary)
            dx_alt, ev_alt = evaluate(alternative)
            self.assertAlmostEqual(ev_alt[counter], primary.relative_tb_risk * ev[counter])
            additional = ev_alt[counter] - ev[counter]
            expected_change = np.zeros_like(dx)
            expected_change[TH, ART] = -additional
            expected_change[ITH if delayed else TTH, ART] = additional
            np.testing.assert_allclose(dx_alt-dx, expected_change, atol=1e-12)
            self.assertAlmostEqual(ev_alt[0] - ev[0], additional)


if __name__ == "__main__":
    unittest.main()
