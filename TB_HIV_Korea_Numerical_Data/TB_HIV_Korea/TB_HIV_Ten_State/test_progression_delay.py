"""Check onset counting, HIV preservation and the mesh used for delayed-onset projections."""

from dataclasses import replace
import unittest

import numpy as np

from fit_model import art_schedule, data_and_observations
from model import ART, IH, IT, ITH, S, TH, TTH, U, Inputs, Simulation, tb_force
from progression_delay import CORE_SIZE, E_S, E_TH, PARENTS, TimingModel, delayed_flows, validate


class TestProgressionDelay(unittest.TestCase):
    def test_contact_enters_noninfectious_stage_before_becoming_a_case(self):
        state = np.zeros((CORE_SIZE + len(PARENTS), 3))
        state[S, U] = 1000
        state[IT, U] = 1
        inputs = Inputs()
        dx, events = delayed_flows(state, 2., 0., 0., 0., 0., inputs.rates(), 4.)
        self.assertAlmostEqual(dx[CORE_SIZE + E_S, U], 2. * 1000 / 1001)
        self.assertAlmostEqual(events[0], 0.)
        self.assertAlmostEqual(dx[IT, U], -inputs.tb_start)
        state[IT, U] = 0
        state[CORE_SIZE + E_S, U] = 2
        self.assertEqual(tb_force(state[:CORE_SIZE], 2.), 0.)
        dx, events = delayed_flows(state, 2., 0., 0., 0., 0., inputs.rates(), 4.)
        self.assertAlmostEqual(events[0], 8.)
        self.assertAlmostEqual(dx[IT, U], 8.)

    def test_ART_and_onset_treatment_status_are_preserved(self):
        state = np.zeros((CORE_SIZE + len(PARENTS), 3))
        state[S, U], state[TH, ART], state[CORE_SIZE + E_TH, ART] = 1000., 10., 2.
        for delayed in (False, True):
            inputs = Inputs(art_tb_delayed=delayed)
            dx, events = delayed_flows(state, 0., 0., 0., 0., 0., inputs.rates(), 4.)
            self.assertAlmostEqual(dx[ITH if delayed else TTH, ART], 8.)
            self.assertAlmostEqual(events[0], 8.)
            self.assertAlmostEqual(events[2], 8.)
            self.assertAlmostEqual(events[8], 8.)
            self.assertAlmostEqual(events[6], 0. if delayed else 8.)
            self.assertEqual(dx[IH, U], 0.)

    def test_refit_simulator_and_mesh(self):
        data, years, _ = data_and_observations()
        args = (data["births"], data["background_mortality"], art_schedule(years, 2025))
        inputs = Inputs(art_tb_reference_multiplier=12.)
        theta = np.array([16.52, .028, .20, .068, 5800.])
        expected, _, _ = Simulation(*args, inputs=inputs)(theta)
        instant, _, ok = TimingModel(*args, inputs=inputs, mean_years=0.)(theta)
        self.assertTrue(ok)
        np.testing.assert_array_equal(instant, expected)
        for mean in (.25, 1., 1.3 / np.log(2.)):
            differences = []
            for steps in (24, 48):
                model = TimingModel(*args, inputs=inputs, mean_years=mean, steps=steps)
                annual, states, ok = model(theta)
                self.assertTrue(ok)
                validate(annual, states, model.births)
                actions = []
                for days in (0, 10, 22, 32, 54):
                    future_inputs = replace(inputs, art_tb_delayed=bool(days), art_tb_start_delay_days=days or None)
                    future = TimingModel(*(np.repeat(seq[-1], 10) for seq in args),
                                         inputs=future_inputs, mean_years=mean, steps=steps)
                    pred, pop, ok = future.advance(theta, states[-1], len(years))
                    self.assertTrue(ok)
                    validate(pred, pop, future.births)
                    actions.append(pred[:, 0].sum())
                differences.append(np.asarray(actions) - actions[0])
            np.testing.assert_allclose(*differences, rtol=.002, atol=.02)


if __name__ == "__main__":
    unittest.main()
