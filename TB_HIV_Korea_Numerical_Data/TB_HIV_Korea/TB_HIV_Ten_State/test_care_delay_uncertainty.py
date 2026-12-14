"""Numerical regression checks for the paired post-2025 care projections."""

import unittest

import numpy as np

from care_delay_uncertainty import DELAYS, OUTCOMES, REFERENCES, projections, setup
from model import Simulation


class PairedDelayTests(unittest.TestCase):
    def test_paired_estimands_and_mesh(self):
        for reference in REFERENCES:
            with self.subTest(reference=reference):
                policy, history, theta, *_ = setup(reference)
                rows = projections(policy, history, theta)
                self.assertEqual([r["delay_days"] for r in rows], list(DELAYS))
                np.testing.assert_array_equal([rows[0][key] for key in OUTCOMES], [0., 0.])
                for key in OUTCOMES:
                    self.assertTrue(np.all(np.diff([row[key] for row in rows]) > 0.))
                policy.steps *= 2
                n = policy.n
                fine = Simulation(policy.births[:n], policy.background[:n], policy.art[:n],
                                  steps=policy.steps, inputs=policy.inputs)
                refined = projections(policy, fine, theta)
                for key in OUTCOMES:
                    np.testing.assert_allclose([r[key] for r in rows], [r[key] for r in refined],
                                               rtol=.001, atol=.0001)


if __name__ == "__main__":
    unittest.main()
