"""Checks for the new treatment routes and the calibration entry point."""

from dataclasses import replace
import unittest

import numpy as np

from model import (ACTIVE_TB, AH, ART, D, HIV_NEGATIVE,
                   HIV_POSITIVE, IH, IT, ITH, JOINT_TB, PT, REPORT_NAMES, RT, S, STATE_NAMES,
                   TH, TT, TTH, U, Inputs, Simulation, flows, hiv_force, initial_stock,
                   reported_states, tb_force)


class TreatmentRoutes(unittest.TestCase):
    def setUp(self):
        self.inputs = Inputs()
        self.empty = np.zeros((len(STATE_NAMES), 3))

    def test_joint_start_diagnosis_and_simultaneous_ART(self):
        for tag in (U, D, ART):
            x = self.empty.copy()
            x[ITH, tag] = 100.
            dx, events = flows(x, 0., 0., 0., 0., 0., self.inputs.rates())
            amount = 100. * self.inputs.joint_tb_start
            self.assertAlmostEqual(dx[TTH, ART], amount)
            self.assertAlmostEqual(events[6], amount)
            expected_diagnoses = amount + 100. * self.inputs.diagnosis if tag == U else 0.
            self.assertAlmostEqual(events[1], expected_diagnoses)
            self.assertEqual(events[0], 0.)
            self.assertEqual(dx[TTH, U] + dx[TTH, D], 0.)
            self.assertEqual(dx[list(HIV_NEGATIVE)].sum(), 0.)

    def test_joint_success_failure_and_all_cause_death(self):
        x = self.empty.copy()
        x[TTH, ART] = 100.
        dx, reports = flows(x, 0., 0., 0., 0., 0., self.inputs.rates())
        exits = 100. * self.inputs.joint_tb_end
        self.assertAlmostEqual(dx[TH, ART], exits * (1. - self.inputs.joint_death_fraction
                                                    - self.inputs.joint_failure_fraction))
        self.assertAlmostEqual(dx[ITH, ART], exits * self.inputs.joint_failure_fraction)
        self.assertAlmostEqual(reports[7], dx[TH, ART])
        self.assertAlmostEqual(reports[4], exits * self.inputs.joint_death_fraction)
        self.assertEqual(reports[4], reports[5])
        self.assertAlmostEqual(dx.sum(), -reports[4])
        self.assertEqual(reports[0], 0.)

    def test_advanced_HIV_retains_HIV_at_TB_onset_and_at_ART_start(self):
        x = self.empty.copy()
        x[AH, D], x[IT, U] = 20., 80.
        dx, events = flows(x, 1., 0., 0., 0., .25, self.inputs.rates())
        self.assertAlmostEqual(dx[ITH, D], 20. * .8 * self.inputs.relative_tb_risk)
        self.assertEqual(dx[TH, ART], 5.)
        self.assertEqual(events[2], dx[ITH, D])

    def test_tb_only_failure_and_recovery(self):
        x = self.empty.copy()
        x[TT, U], x[IH, U] = 100., 10.
        dx, reports = flows(x, 0., .4, 0., 0., 0., self.inputs.rates())
        self.assertAlmostEqual(dx[IT, U], 100 * self.inputs.tb_end * self.inputs.tb_failure_fraction)
        self.assertGreater(dx[RT, U], 0.)
        self.assertEqual(dx[TTH, U], 0.)
        self.assertEqual(dx[ITH, U], 0.)
        self.assertEqual(reports[0], 0.)
        self.assertEqual(reports[6], 0.)
        self.assertEqual(tb_force(x, 1.), 0.)

    def test_susceptible_and_protected_acquire_tb(self):
        x = self.empty.copy()
        x[S, U], x[PT, U], x[IT, U] = 100., 75., 25.
        dx, reports = flows(x, 0.8, 0., 0., 0., 0., self.inputs.rates())
        pressure = 0.8 * 25 / 200
        self.assertAlmostEqual(dx[S, U], -pressure * 100 + self.inputs.protection_waning * 75)
        self.assertAlmostEqual(reports[0], pressure * (100 + (1 - self.inputs.protection_efficacy) * 75))
        self.assertEqual(reports[2], 0.)

    def test_art_tb_onset_enters_joint_treatment_and_counts_both_events(self):
        x = self.empty.copy()
        x[IT, U], x[TH, ART] = 20., 80.
        dx, reports = flows(x, 1., 0., 0., 0., 0., self.inputs.rates())
        onset = 0.2 * 80 * (1 - self.inputs.art_tb_risk_reduction)
        self.assertAlmostEqual(dx[TTH, ART], onset)
        self.assertEqual(dx[ITH, ART], 0.)
        np.testing.assert_allclose(reports[[0, 2, 6]], onset)
        self.assertAlmostEqual(dx[list(HIV_POSITIVE)].sum(), -80 * self.inputs.hiv_death)
        fully_protected = replace(self.inputs, art_tb_risk_reduction=1.)
        self.assertEqual(flows(x, 1., 0., 0., 0., 0., fully_protected.rates())[1][2], 0.)

    def test_hiv_force_weights_care_status_during_joint_tb_treatment(self):
        x = self.empty.copy()
        x[S, U], x[IH, D], x[TTH, ART], x[TH, ART], x[AH, U] = 90., 3., 2., 4., 1.
        self.assertAlmostEqual(hiv_force(x, .5, 0.), .5 * 4 / 100)
        self.assertAlmostEqual(hiv_force(x, .5, .1), .5 * (4 + .1 * 6) / 100)
        self.assertEqual(tb_force(x, 1.), 0.)

    def test_delayed_art_pathway_counts_onset_and_treatment_at_different_times(self):
        settings = replace(self.inputs, art_tb_delayed=True)
        x = self.empty.copy()
        x[IT, U], x[TH, ART] = 20., 80.
        dx, reports = flows(x, 1., 0., 0., 0., 0., settings.rates())
        onset = 0.2 * 80 * (1 - settings.art_tb_risk_reduction)
        self.assertAlmostEqual(dx[ITH, ART], onset)
        self.assertAlmostEqual(dx[TH, ART], -onset - 80 * settings.hiv_death)
        self.assertEqual(dx[TTH, ART], 0.)
        np.testing.assert_allclose(reports[[0, 2, REPORT_NAMES.index("tb_onsets_from_T_H")]], onset)
        self.assertEqual(reports[6], 0.)
        self.assertAlmostEqual(dx.sum(), -reports[4])

        x[:] = 0.
        x[ITH, ART] = 100.
        dx, reports = flows(x, 0., 0., 0., 0., 0., settings.rates())
        self.assertAlmostEqual(dx[TTH, ART], 100 * settings.joint_tb_start)
        self.assertAlmostEqual(reports[6], 100 * settings.joint_tb_start)
        self.assertEqual(reports[0], 0.)
        self.assertEqual(reports[REPORT_NAMES.index("untreated_tb_person_years_on_art")], 100.)
        self.assertEqual(hiv_force(x, 1., 0.), 0.)
        self.assertEqual(hiv_force(x, 1., .1), .1)
        self.assertEqual(tb_force(x, 1.), 1.)

    def test_alternative_delay_only_changes_art_start_hazard(self):
        x = self.empty.copy()
        x[ITH, ART], x[ITH, D] = 100., 50.
        settings = replace(self.inputs, art_tb_delayed=True, art_tb_start_delay_days=44.)
        dx, reports = flows(x, 0., 0., 0., 0., 0., settings.rates())
        expected_starts = 100 * 365.25 / 44. + 50 * settings.joint_tb_start
        self.assertAlmostEqual(dx[TTH, ART], expected_starts)
        self.assertEqual(dx[TTH, D], 0.)
        self.assertAlmostEqual(reports[6], expected_starts)
        for kwargs in ({"art_tb_start_delay_days": 22.},
                       {"art_tb_delayed": True, "art_tb_start_delay_days": 0.},
                       {"art_tb_delayed": 2}):
            with self.assertRaises(ValueError):
                replace(self.inputs, **kwargs)

    def test_fixed_parameter_invasion_indices_do_not_depend_on_art_tb_route(self):
        annual = ([450_000.], [.0052], [1.])
        theta = (15.4, .05, .30, .323, 5479.)
        a = Simulation(*annual)
        b = Simulation(*annual, inputs=replace(self.inputs, art_tb_delayed=True))
        self.assertEqual(a.frozen_reproduction(theta), b.frozen_reproduction(theta))
        events_a, _, valid_a = a(theta)
        events_b, stocks_b, valid_b = b(theta)
        self.assertTrue(valid_a and valid_b)
        self.assertGreater(events_b[0, REPORT_NAMES.index("untreated_tb_person_years_on_art")],
                           events_a[0, REPORT_NAMES.index("untreated_tb_person_years_on_art")])
        np.testing.assert_allclose(np.diff(stocks_b.sum(axis=(1, 2))), annual[0] - events_b[:, 4],
                                   atol=1e-6, rtol=0)

    def test_initial_stock_and_reporting(self):
        inputs = replace(self.inputs, advanced_initial_fraction=.2)
        x = initial_stock(5479., .05, inputs)
        self.assertAlmostEqual(x.sum(), inputs.population)
        self.assertAlmostEqual(x[list(ACTIVE_TB)].sum(), inputs.tb_active_0)
        self.assertAlmostEqual(x[list(JOINT_TB)].sum(), inputs.joint_active_0)
        self.assertAlmostEqual(x[list(HIV_POSITIVE), 1:].sum(), inputs.diagnosed_0)
        self.assertEqual(x.shape, (10, 3))
        self.assertGreater(x[AH].sum(), 0.)
        self.assertEqual(x[TTH, :ART].sum(), 0.)
        self.assertAlmostEqual(reported_states(x)[TTH], x[TTH, ART])
        self.assertTrue({"C_T", "C_TH", "A_TH"}.isdisjoint(STATE_NAMES))

    def test_initial_recovered_tb_moves_people_from_susceptible(self):
        original = initial_stock(5479., .05, replace(self.inputs, recovered_tb_0=0.))
        updated = initial_stock(5479., .05, replace(self.inputs, recovered_tb_0=1_000_000.))
        expected = original.copy()
        expected[S, U] -= 1_000_000.
        expected[RT, U] += 1_000_000.
        np.testing.assert_array_equal(updated, expected)
        self.assertEqual(updated.sum(), original.sum())
        for invalid in (-1., np.inf, np.nan, original[S, U] + 1.):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                initial_stock(5479., .05, replace(self.inputs, recovered_tb_0=invalid))

    def test_initial_advanced_fraction_preserves_aggregate_events(self):
        theta = (15.4, .05, .30, .323, 5479.)
        for delayed in (False, True):
            inputs = replace(self.inputs, art_tb_delayed=delayed)
            sims = [Simulation([450_000., 410_000.], [.0052, .0053], [1., 1.1],
                               inputs=replace(inputs, advanced_initial_fraction=fraction))
                    for fraction in (0., .3)]
            (original, _, valid), (updated, _, valid_updated) = [s(theta) for s in sims]
            self.assertTrue(valid and valid_updated)
            advanced = REPORT_NAMES.index("advanced_hiv_diagnoses")
            np.testing.assert_allclose(np.delete(original, advanced, axis=1),
                                       np.delete(updated, advanced, axis=1), rtol=1e-12)
            self.assertGreater(updated[0, advanced], original[0, advanced])

    def test_population_and_diagnosed_cohort_balance(self):
        theta = (15.4, .05, .30, .323, 5479.)
        births, deaths, art = [450_000., 410_000.], [.0052, .0053], [1., 1.1]
        model = Simulation(births, deaths, art, steps=24, enrollment=[0., .001])
        events, stocks, valid = model(theta)
        self.assertTrue(valid)
        self.assertGreater(stocks[-1, PT, U], 0.)
        self.assertGreater(events[:, 6].min(), 0.)
        self.assertGreater(events[:, 7].min(), 0.)
        np.testing.assert_allclose(np.diff(stocks.sum(axis=(1, 2))), births - events[:, 4],
                                   rtol=0, atol=1e-6)
        np.testing.assert_allclose(np.diff(stocks[:, HIV_POSITIVE, 1:].sum(axis=(1, 2))),
                                   events[:, 1] - events[:, 5], rtol=0, atol=1e-8)

    def test_hiv_pressure_uses_ordinary_exponential_decay(self):
        model = Simulation([450_000., 410_000.], [.0052, .0053], [1., 1.1])
        beta_h, decay = .30, .323
        pressure = model.hiv_pressure(beta_h, decay)
        self.assertEqual(pressure.shape, (97,))
        times = np.array([0., 1 / 48, 1., 2.])
        np.testing.assert_allclose(pressure[[0, 1, 48, 96]], beta_h * np.exp(-decay * times))

    def test_tb_reproduction_accounts_for_return_from_failed_treatment(self):
        p = self.inputs
        mortality = .0052
        beta_t = 15.4
        model = Simulation([450_000.], [mortality], [1.])
        theta = (beta_t, .05, .30, .323, 5479.)
        new_infections = np.diag([beta_t, 0.])
        exits = np.array([[p.tb_start + mortality, -p.tb_failure_fraction * p.tb_end],
                          [-p.tb_start, p.tb_end]])
        expected = max(abs(np.linalg.eigvals(new_infections @ np.linalg.inv(exits))))
        self.assertAlmostEqual(model.frozen_reproduction(theta)["R_T_frozen"], expected)


if __name__ == "__main__":
    unittest.main()
