"""Check the single-echo initializer independently of the GN update."""

import unittest

import numpy as np
from scipy.signal import hilbert

from echo_estimator.gauss_newton_gem import gauss_newton_gem
from echo_estimator.initialization import successive_guess_gem
from echo_estimator.models import echo


class InitialGuessTests(unittest.TestCase):
    def test_refinement_between_bandwidth_grid_points(self):
        t = np.arange(401) / 200
        x = echo([25, 1, 8, 1, 1], t)
        guess = successive_guess_gem(t, x)
        self.assertIn(guess[0], (24, 26))
        fit, steps, _ = gauss_newton_gem(guess, t, x)
        self.assertLess(steps, 1001)
        self.assertAlmostEqual(fit[0], 25, delta=0.001)

    def test_smoothing_rejects_an_isolated_noise_peak(self):
        t = np.arange(401) / 200
        x = echo([25, 1, 8, 1, 1], t)
        x[20] += 1.5  # A spike at 0.1 µs exceeds the clean envelope maximum.
        raw_peak = np.argmax(np.abs(hilbert(x)))
        self.assertEqual(raw_peak, 20)
        guess = successive_guess_gem(t, x)
        self.assertAlmostEqual(guess[1], 1.0, delta=0.01)

    def test_successive_search_with_known_fft_bin(self):
        t = 0.25 + np.arange(400) / 200
        truth = [18, 1.25, 7, 5.4, 0.8]
        x = echo(truth, t)
        guess = successive_guess_gem(t, x)
        np.testing.assert_allclose(guess, truth, atol=1e-6)

    def test_successive_search_respects_bandwidth_grid(self):
        t = np.arange(400) / 200
        x = echo([16, 1, 6, 1, 0.7], t)
        guess = successive_guess_gem(t, x, alpha_grid=[5, 16.5, 40])
        self.assertEqual(guess[0], 16.5)
        with self.assertRaises(ValueError):
            successive_guess_gem(t, x, alpha_grid=[0, 1])

    def test_clean_echo_with_nonzero_time_origin(self):
        t = 0.37 + np.arange(401) / 200
        truth = [12, 1.17, 6, 5.9, 0.8]
        guess = successive_guess_gem(t, echo(truth, t))
        np.testing.assert_allclose(guess, truth, rtol=0.01)

    def test_noisy_echo_then_gauss_newton(self):
        t = np.arange(401) / 200
        truth = [25, 1, 8, 1, 1]
        noise = np.random.default_rng(2001).normal(0, 0.1, len(t))
        x = echo(truth, t) + noise
        guess = successive_guess_gem(t, x)
        self.assertGreater(guess[2], 0)
        self.assertTrue(0 <= guess[3] < 2 * np.pi)
        fit, steps, _ = gauss_newton_gem(guess, t, x)
        self.assertLess(steps, 1001)
        self.assertAlmostEqual(fit[1], truth[1], delta=0.02)
        self.assertAlmostEqual(fit[2], truth[2], delta=0.2)

    def test_invalid_observations(self):
        with self.assertRaises(ValueError):
            successive_guess_gem(np.arange(10), np.zeros(10))
        with self.assertRaises(ValueError):
            successive_guess_gem([0, 1, 2, 4, 5], np.arange(5))
