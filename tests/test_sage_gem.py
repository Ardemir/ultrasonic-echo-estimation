"""Check SAGE updates, recovery and stopping diagnostics on synthetic echoes."""

import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from echo_estimator.gauss_newton_gem import gauss_newton_gem
from echo_estimator.models import echo
from echo_estimator.sage_gem import echo_sum, sage_gem

TIME = np.arange(401) / 200  # µs


class SageTests(unittest.TestCase):
    def test_rejects_mismatched_time_and_observation_vectors_before_fitting(self):
        start = [[25, 1, 5, 1, 1]]
        y = echo_sum(start, TIME)
        cases = [
            (TIME, 0.0), (TIME, y[:1]), (TIME, y[:-1]),
            (TIME, y[None, :]), (TIME, y[:, None]),
            (TIME[:, None], y[:, None]), (TIME[:4], y[:4]),
        ]
        for t, observation in cases:
            for diagnostics in (False, True):
                with self.subTest(t=np.shape(t), y=np.shape(observation), diagnostics=diagnostics):
                    with self.assertRaisesRegex(ValueError, "time and data vectors"):
                        sage_gem(start, t, observation, limit=1, return_diagnostics=diagnostics)

    def test_direct_sage_still_accepts_three_echoes_and_list_inputs(self):
        truth = [[25, 0.4, 5, 1, 1], [25, 1, 6, 0, 0.9], [25, 1.6, 7, 1, 0.8]]
        y = echo_sum(truth, TIME)
        fitted, sweeps = sage_gem(truth, TIME.tolist(), y.tolist())
        self.assertEqual(sweeps, 1)
        error = fitted - truth
        error[:, 3] = np.angle(np.exp(1j * error[:, 3]))
        assert_allclose(error, 0, atol=1e-12, rtol=0)

    def test_recovers_two_noiseless_echoes_without_changing_the_start(self):
        truth = np.array([[25, 0.6, 5, 1, 1], [25, 1.4, 6, 0, 0.9]])
        observation = sum(echo(q, TIME) for q in truth)
        initial = truth.copy()
        initial[:, 1] += [0.01, -0.01]
        initial[:, 4] *= 0.8
        original = initial.copy()

        estimate, sweeps = sage_gem(initial, TIME, observation, tol=1e-7)
        assert_array_equal(initial, original)
        # Compare phases modulo 2π, especially for the second echo near zero.
        error = estimate - truth
        error[:, 3] = np.angle(np.exp(1j * error[:, 3]))
        assert_allclose(error, 0, atol=1e-6)
        assert_allclose(echo_sum(estimate, TIME), observation, atol=1e-6)

        fitted, count, info = sage_gem(
            initial, TIME, observation, tol=1e-7, return_diagnostics=True
        )
        assert_array_equal(initial, original)
        assert_array_equal(fitted, estimate)
        self.assertEqual(count, sweeps)
        self.assertTrue(info.converged)
        self.assertEqual(info.status, "step tolerance")
        self.assertIsNone(info.failed_echo)
        self.assertEqual(info.gn_limit_hits, ())
        self.assertEqual(len(info.sse_history), sweeps + 1)
        self.assertTrue(np.isfinite(info.sse_history).all())
        residual = observation - echo_sum(fitted, TIME)
        assert_allclose(info.sse_history[-1], residual @ residual, atol=1e-20)

    def test_second_echo_uses_the_updated_first_echo(self):
        truth = np.array([[20, 0.90, 5.6, 0, 1], [16, 1.10, 4.3, 1.9, 0.8]])
        y = echo_sum(truth, TIME)
        initial = truth.copy()
        initial[:, 1] += [-0.01, 0.01]
        initial[:, 4] *= 0.8
        a, b = (echo(q, TIME) for q in initial)

        # Each target averages the current echo and the observation minus its partner.
        first, _, _ = gauss_newton_gem(initial[0], TIME, (a + y - b) / 2)
        second_target = (b + y - echo(first, TIME)) / 2
        second, _, _ = gauss_newton_gem(initial[1], TIME, second_target)
        fitted, sweeps, info = sage_gem(initial, TIME, y, limit=1, return_diagnostics=True)

        self.assertEqual(sweeps, 1)
        assert_allclose(fitted, [first, second], atol=1e-10, rtol=1e-10)
        before = y - a - b
        after = y - echo(first, TIME) - echo(second, TIME)
        assert_allclose(info.sse_history, [before @ before, after @ after], rtol=1e-10)

    def test_phase_crossing_zero_meets_tolerance_in_one_sweep(self):
        for phase in (-1e-4, 1e-4):
            with self.subTest(phase=phase):
                initial = [[25, 1, 5, (-phase) % (2 * np.pi), 1]]
                y = echo([25, 1, 5, phase, 1], TIME)
                fitted, sweeps, info = sage_gem(
                    initial, TIME, y, tol=1e-3, limit=1, return_diagnostics=True
                )
                self.assertTrue(info.converged)
                self.assertEqual(sweeps, 1)
                self.assertAlmostEqual(fitted[0, 3], phase % (2 * np.pi), places=8)

    def test_sweep_limit_returns_last_complete_sweep_only_in_diagnostic_mode(self):
        initial = np.array([[25, 0.6, 5, 1, 0.8], [25, 1.4, 6, 0, 0.7]])
        y = 1.2 * echo_sum(initial, TIME)
        with self.assertRaisesRegex(RuntimeError, "did not converge"):
            sage_gem(initial, TIME, y, limit=1)

        fitted, sweeps, info = sage_gem(initial, TIME, y, limit=1, return_diagnostics=True)
        self.assertEqual((sweeps, info.status), (1, "sweep limit"))
        self.assertFalse(info.converged)
        self.assertIsNone(info.failed_echo)
        self.assertLess(info.sse_history[-1], info.sse_history[0])
        assert_allclose(info.sse_history[-1], np.sum((y - echo_sum(fitted, TIME))**2))

    def test_failed_second_echo_discards_the_partial_sweep(self):
        initial = np.array([[25, 0.6, 5, 1, 0.8], [25, 100, 6, 0, 0.7]])
        y = echo([25, 0.6, 5, 1, 1], TIME)
        original = initial.copy()
        with self.assertRaisesRegex(ValueError, "zero template"):
            sage_gem(initial, TIME, y)

        fitted, sweeps, info = sage_gem(initial, TIME, y, return_diagnostics=True)
        self.assertFalse(info.converged)
        self.assertEqual((sweeps, info.status, info.failed_echo), (0, "zero template", 2))
        assert_array_equal(fitted, original)
        assert_array_equal(initial, original)
        assert_allclose(info.sse_history, [np.sum((y - echo_sum(original, TIME))**2)])

    def test_invalid_bandwidth_step_stops_the_fit(self):
        # A very narrow initial pulse causes the GN update to cross alpha = 0.
        initial = [[110, 1, 5, 0, 1]]
        y = echo([25, 1, 5, 0, 1], TIME)
        with self.assertRaisesRegex(ValueError, "invalid step"):
            sage_gem(initial, TIME, y)
        fitted, sweeps, info = sage_gem(initial, TIME, y, return_diagnostics=True)
        self.assertFalse(info.converged)
        self.assertEqual((sweeps, info.status, info.failed_echo), (0, "invalid step", 1))
        assert_array_equal(fitted, initial)

    def test_singular_component_reports_the_failed_echo(self):
        t = np.ones(8)  # Identical sample times give a rank-deficient Jacobian.
        initial = [[25, 1, 5, 0, 1]]
        y = echo_sum(initial, t)
        with self.assertRaises(np.linalg.LinAlgError):
            sage_gem(initial, t, y)
        _, sweeps, info = sage_gem(initial, t, y, return_diagnostics=True)
        self.assertFalse(info.converged)
        self.assertEqual((sweeps, info.status, info.failed_echo), (0, "LinAlgError", 1))

    def test_inner_iteration_limit_is_distinct_from_convergence_on_the_last_step(self):
        initial = np.array([[25, 0.6, 5, 1, 1], [25, 1.4, 6, 0, 0.9]])
        updated = initial.copy()
        updated[1, 4] += 1e-4  # Small enough to meet the outer SAGE tolerance.
        y = echo_sum(updated, TIME)
        # Force two rare GN outcomes with identical iteration counts.
        updates = [
            (updated[0].copy(), 1001, 0.0, "step tolerance"),
            (updated[1].copy(), 1001, 0.0, "iteration limit"),
        ]
        with patch("echo_estimator.sage_gem._estimate", side_effect=updates):
            fitted, sweeps, info = sage_gem(initial, TIME, y, return_diagnostics=True)
        assert_array_equal(fitted, updated)
        self.assertEqual(info.gn_limit_hits, ((1, 2),))
        self.assertTrue(info.converged)
        self.assertEqual(sweeps, 1)
