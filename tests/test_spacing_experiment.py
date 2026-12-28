"""Reproducibility of the two-echo experiment with sample-power AWGN."""

import unittest
from functools import partial
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from echo_estimator.models import echo
from echo_estimator.sage_gem import sage_gem
from echo_estimator.spacing_experiment import (
    fit_arrivals,
    simulate_arrivals,
    simulate_observations,
)

# Case III, sampled at 200 MHz on [0, 2) µs.
PAIR = np.array([[20, 0.90, 5.6, 0, 1], [16, 1.10, 4.3, 1.9, 0.8]])
FS = 200
SEED = [2001, FS]


class SpacingExperimentTests(unittest.TestCase):
    def test_seed_reproduces_the_observations_and_sample_power_noise_scale(self):
        t, observed = simulate_observations(PAIR, FS, 11.7, 3, SEED)
        repeated_t, repeated = simulate_observations(PAIR, FS, 11.7, 3, SEED)
        assert_array_equal(t, np.arange(400) / FS)
        assert_array_equal(repeated_t, t)
        assert_array_equal(repeated, observed)
        _, different = simulate_observations(PAIR, FS, 11.7, 3, [2002, FS])
        self.assertFalse(np.array_equal(different, observed))

        # The clean sum includes interference between the two echoes.
        clean = echo(PAIR[0], t) + echo(PAIR[1], t)
        sigma = np.sqrt(np.mean(clean**2)) * 10**(-11.7 / 20)
        draws = np.random.default_rng(SEED).standard_normal((3, len(t)))
        assert_allclose(observed - clean, sigma * draws, atol=1e-14, rtol=1e-12)

    def test_fixed_start_repeats_the_same_seeded_fits(self):
        initial = PAIR.copy()
        initial[:, 1] += [-0.01, 0.01]
        t, observed = simulate_observations(PAIR, FS, 20, 3, SEED)
        expected = fit_arrivals(t, observed, [initial] * len(observed))
        repeated = simulate_arrivals(PAIR, initial, FS, 20, 3, SEED)
        self.assertTrue(np.isfinite(expected).all())
        assert_array_equal(repeated, expected)
        times, statuses = simulate_arrivals(PAIR, initial, FS, 20, 3, SEED, return_status=True)
        assert_array_equal(times, expected)
        assert_array_equal(statuses, ["step tolerance"] * 3)

    def test_parallel_fits_preserve_trial_order_and_failed_rows(self):
        t, observed = simulate_observations(PAIR, FS, 20, 9, SEED)
        starts = np.repeat(PAIR[None, :, :], len(observed), axis=0)
        starts[:, :, 1] += [-0.01, 0.01]
        starts[4, 1, 1] = 100  # Force a zero template in the middle of the batch.

        serial = fit_arrivals(t, observed, starts, workers=1)
        parallel = fit_arrivals(t, observed, starts, workers=2)
        self.assertEqual(serial.shape, (len(observed), 2))
        self.assertTrue(np.isnan(serial[4]).all())
        valid = np.delete(serial, 4, axis=0)
        self.assertTrue(np.isfinite(valid).all())
        self.assertTrue(np.all(valid[:, 0] < valid[:, 1]))
        assert_allclose(parallel, serial, rtol=0, atol=1e-12, equal_nan=True)

    def test_noiseless_spacing_is_independent_of_echo_labels(self):
        t = np.arange(2 * FS) / FS
        clean = echo(PAIR[0], t) + echo(PAIR[1], t)
        arrivals = fit_arrivals(t, [clean, clean], [PAIR, PAIR[::-1]])
        assert_allclose(arrivals, [[0.90, 1.10], [0.90, 1.10]], atol=1e-12, rtol=0)
        assert_allclose(arrivals[:, 1] - arrivals[:, 0], 0.20, atol=1e-12, rtol=0)

    def test_missing_start_cannot_silently_drop_a_trial(self):
        t, observed = simulate_observations(PAIR, FS, 20, 2, SEED)
        with self.assertRaisesRegex(ValueError, "one pair"):
            fit_arrivals(t, observed, [PAIR])

    def test_each_trial_requires_two_five_parameter_starts(self):
        t, observed = simulate_observations(PAIR, FS, 20, 1, SEED)
        for start in (PAIR[:1], np.vstack([PAIR, PAIR[0]]), PAIR[:, :4], PAIR.ravel()):
            for status in (False, True):
                with self.subTest(shape=start.shape, return_status=status):
                    with self.assertRaisesRegex(ValueError, "two|pair"):
                        fit_arrivals(t, observed, [start], return_status=status)

    def test_bad_batch_dimensions_are_rejected_before_dispatch(self):
        t, observed = simulate_observations(PAIR, FS, 20, 2, SEED)
        with patch("echo_estimator.spacing_experiment.ProcessPoolExecutor") as pool:
            for data in (observed[:, 0], observed[:, :1], observed[:, :-1], observed[:, None, :]):
                with self.subTest(shape=data.shape):
                    with self.assertRaisesRegex(ValueError, "observation"):
                        fit_arrivals(t, data, [PAIR, PAIR], workers=2)
            with self.assertRaises(ValueError):
                fit_arrivals(t, observed, [PAIR, PAIR[:1]], workers=2)
            with self.assertRaises(ValueError):
                fit_arrivals(t[:, None], observed, [PAIR, PAIR], workers=2)
            pool.assert_not_called()

    def test_nonfinite_observation_keeps_its_trial_position(self):
        t, observed = simulate_observations(PAIR, FS, 20, 3, SEED)
        observed[1, 0] = np.nan
        times, statuses = fit_arrivals(t, observed, [PAIR] * 3, return_status=True)
        assert_array_equal(statuses, ["step tolerance", "ValueError", "step tolerance"])
        self.assertTrue(np.isnan(times[1]).all())
        self.assertTrue(np.isfinite(times[[0, 2]]).all())

    def test_statuses_distinguish_failures_in_trial_order_with_both_worker_counts(self):
        t = np.arange(2 * FS) / FS
        clean = echo(PAIR[0], t) + echo(PAIR[1], t)
        starts = np.repeat(PAIR[None, :, :], 5, axis=0)
        starts[0, 1, 1] = 100   # Start outside the observation window.
        starts[2, 0, 0] = 300   # The first GN update gives a negative bandwidth factor.
        starts[3, 0, 0] = -1    # Invalid input before any update.
        starts[4] = PAIR[::-1]
        observations = [clean] * len(starts)
        expected = fit_arrivals(t, observations, starts)
        reasons = [
            "zero template", "step tolerance", "invalid step", "ValueError", "step tolerance"
        ]
        for workers in (1, 2):
            with self.subTest(workers=workers):
                times, statuses = fit_arrivals(
                    t, observations, starts, workers=workers, return_status=True
                )
                assert_array_equal(statuses, reasons)
                assert_array_equal(times, expected)
                self.assertTrue(np.isnan(times[[0, 2, 3]]).all())
                assert_allclose(times[[1, 4]], [[0.90, 1.10]] * 2, atol=1e-12, rtol=0)

    def test_sweep_limit_keeps_the_failed_row_even_when_parameters_are_finite(self):
        t, observed = simulate_observations(PAIR, FS, 20, 1, SEED)
        # Exercise an actual sweep limit without waiting for 3,000 sweeps.
        with patch("echo_estimator.spacing_experiment.sage_gem", partial(sage_gem, limit=1)):
            default = fit_arrivals(t, observed, [PAIR])
            times, statuses = fit_arrivals(t, observed, [PAIR], return_status=True)
        assert_array_equal(statuses, ["sweep limit"])
        assert_array_equal(times, default)
        self.assertTrue(np.isnan(times).all())

    def test_singular_fit_reports_linear_algebra_failure(self):
        t = np.ones(8)
        start = [[25, 1, 5, 0, 1], [25, 1, 6, 1, 0.8]]
        times, statuses = fit_arrivals(t, [np.ones(8)], [start], return_status=True)
        assert_array_equal(statuses, ["LinAlgError"])
        self.assertTrue(np.isnan(times).all())

    def test_empty_batch_has_no_statuses_or_arrival_pairs(self):
        t, observed = simulate_observations(PAIR, FS, 20, 0, SEED)
        for data, starts in [([], []), (observed, np.empty((0, 2, 5)))]:
            with self.subTest(shape=np.shape(data)):
                ordinary = fit_arrivals(t, data, starts)
                times, statuses = fit_arrivals(t, data, starts, return_status=True)
                self.assertEqual(ordinary.shape, (0, 2))
                assert_array_equal(times, ordinary)
                self.assertEqual(statuses.shape, (0,))
