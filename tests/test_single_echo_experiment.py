"""Check the 8 MHz simulation and the notebook's peak-normalized fit."""

import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from echo_estimator.crlb import bandpass_snr
from echo_estimator.gauss_newton_gem import fit_echo, gauss_newton_gem
from echo_estimator.models import echo
from echo_estimator.single_echo_experiment import (
    FS, INITIAL, N_TRIALS, SEED, SNR_LEVELS, TIME, TRUTH, simulate_observations,
)


class SingleEchoExperimentTests(unittest.TestCase):
    def test_settings_and_first_noisy_examples_match_the_notebook(self):
        self.assertEqual((FS, SEED, N_TRIALS), (200, 2001, 1000))
        assert_array_equal(TIME, np.arange(401) / 200)
        assert_array_equal(TRUTH, [25, 1, 8, 1, 1])
        assert_array_equal(INITIAL, [20, 0.8, 6.4, 0.8, 0.8])
        clean, variances, batches = simulate_observations()
        assert_array_equal(clean, echo(TRUTH, TIME))
        self.assertEqual(list(batches), [20, 10, 5, 2.5, 0])
        self.assertEqual(list(variances), list(batches))

        # Saved Table I iteration counts for the five peak-normalized fits.
        for db, expected_steps in zip(batches, [18, 20, 22, 20, 34]):
            with self.subTest(snr_db=db):
                self.assertEqual(batches[db].shape, (1000, 401))
                self.assertAlmostEqual(10 * np.log10(bandpass_snr(TRUTH, variances[db])), db)
                _, k, _, status = fit_echo(INITIAL, TIME, batches[db][0])
                self.assertEqual((k, status), (expected_steps, "step tolerance"))

    def test_one_noise_stream_advances_across_trials_and_snr_levels(self):
        clean, _, batches = simulate_observations(n_trials=3, seed=42)
        rng = np.random.default_rng(42)
        energy = 0.5 * np.sqrt(np.pi / 50)  # Eq. (7) at alpha = 25 and beta = 1.
        for db in SNR_LEVELS:
            sigma = np.sqrt(energy / 10**(db / 10))
            self.assertEqual(batches[db].shape, (3, len(TIME)))
            for observation in batches[db]:
                expected = clean + rng.normal(0, sigma, len(TIME))
                assert_array_equal(observation, expected)


class PeakNormalizationTests(unittest.TestCase):
    def test_negative_peak_and_iteration_limit_match_the_normalized_update(self):
        # The negative peak is larger in magnitude than any positive sample.
        x = echo([25, 1, 8, np.pi, 3], TIME)
        start = np.array([20, 1.01, 7.9, 3, 0.8])
        original_x, original_start = x.copy(), start.copy()
        peak = -x.min()
        self.assertGreater(peak, x.max())
        scaled = start.copy()
        scaled[4] /= peak
        reference, _, error = gauss_newton_gem(scaled, TIME, x / peak, limit=1)
        reference[4] *= peak

        q, k, sse, reason = fit_echo(start, TIME, x, limit=1)
        self.assertEqual((k, reason), (1, "iteration limit"))
        assert_array_equal(q, reference)
        self.assertEqual(sse, error * peak**2)
        assert_allclose(sse, np.sum((x - echo(q, TIME))**2), rtol=1e-12)
        assert_array_equal(x, original_x)
        assert_array_equal(start, original_start)

    def test_gain_changes_only_the_amplitude_and_error_scale(self):
        _, _, batches = simulate_observations(n_trials=1)
        x = batches[10][0]
        q, k, sse, status = fit_echo(INITIAL, TIME, x)
        self.assertEqual(status, "step tolerance")
        for gain in (1 / 16, 16):
            with self.subTest(gain=gain):
                fit, steps, error, reason = fit_echo(INITIAL, TIME, gain * x)
                assert_array_equal(fit[:4], q[:4])
                self.assertEqual((steps, reason), (k, status))
                self.assertEqual(fit[4], gain * q[4])
                self.assertEqual(error, gain**2 * sse)

    def test_invalid_observations_are_rejected_before_scaling(self):
        for value in (0, np.inf, np.nan):
            with self.subTest(value=value), self.assertRaises(ValueError):
                fit_echo(INITIAL, TIME, np.full_like(TIME, value))
