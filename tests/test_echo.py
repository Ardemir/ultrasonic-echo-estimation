"""Numerical checks for the Gaussian echo and its Gauss–Newton estimator."""

import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from echo_estimator.derivatives import jacobian, unit_jacobian
from echo_estimator.gauss_newton_gem import gauss_newton_gem
from echo_estimator.models import components, echo, gaussian_pdf
from echo_estimator.simulation import simulate

# Table I order: alpha, tau, fc, phi, beta.
GAUSSIAN = np.array([25.0, 1, 5, 1, 1])
TIME = np.arange(401) / 200  # 0 to 2 µs at 200 MHz


class WaveformTests(unittest.TestCase):
    def test_signed_envelope_and_carrier_at_arrival(self):
        assert_allclose(components([10, 1, 8, np.pi, 2], 1), [-2, 2])

    def test_unit_jacobian_ignores_amplitude(self):
        # Changing beta must leave all four shape derivatives unchanged.
        parameters = [25, 1, 5, 1, 3]
        H = unit_jacobian(parameters, TIME)
        self.assertEqual(H.shape, (len(TIME), 4))
        assert_allclose(H, unit_jacobian(GAUSSIAN[:4], TIME))
        assert_allclose(jacobian(parameters, TIME)[:, :4], 3 * H)

    def test_normal_density_grid(self):
        density, positions = gaussian_pdf(mu=2, variance=4)
        self.assertEqual(len(positions), 101)
        assert_allclose(positions[[0, -1]], [-4, 8])
        assert_allclose(density[50], 1 / np.sqrt(8 * np.pi))

    def test_gradients(self):
        generator = np.random.default_rng(2001)
        for _ in range(10):
            parameters = generator.uniform([10, 0.6, 3, -3, 0.4], [50, 1.4, 10, 3, 2])
            # A tiny imaginary perturbation isolates one derivative at a time.
            step = 1e-24
            columns = []
            for index in range(len(parameters)):
                perturbed = parameters.astype(complex)
                perturbed[index] += 1j * step
                columns.append(echo(perturbed, TIME).imag / step)
            numerical = np.column_stack(columns)
            assert_allclose(
                jacobian(parameters, TIME), numerical, atol=1e-12, rtol=1e-12
            )

    def test_sampling_and_noise(self):
        noise = np.ones(200)
        t, clean, observation, snr_db = simulate([GAUSSIAN, GAUSSIAN], noise=noise)
        self.assertEqual(t[-1], 1.99)
        assert_allclose(clean, 2 * echo(GAUSSIAN, t))
        assert_allclose(observation, clean + noise)
        assert_allclose(snr_db, 10 * np.log10(np.mean(clean**2)))

        inclusive_time, _, _, _ = simulate(GAUSSIAN, endpoint=True)
        self.assertEqual(len(inclusive_time), 201)


class EstimationTests(unittest.TestCase):
    def test_first_update_matches_normal_equations(self):
        observation = echo(GAUSSIAN, TIME)
        initial = np.array([15.0, 0.7, 3, 0, 0.7])
        template = echo([*initial[:-1], 1], TIME)
        beta = (template @ observation) / (template @ template)

        # Use the original normal equations as an independent reference.
        derivatives = unit_jacobian(initial, TIME)
        residual = observation - beta * template
        inverse = np.linalg.inv(derivatives.T @ derivatives)
        step = inverse @ derivatives.T @ residual
        expected = np.append(initial[:-1] + step, beta)

        expected[3] %= 2 * np.pi
        estimate, steps, _ = gauss_newton_gem(initial, TIME, observation, limit=1)
        self.assertEqual(steps, 1)
        assert_allclose(estimate, expected, atol=1e-10, rtol=1e-10)

    def test_shape_updates_keep_the_last_projected_amplitude(self):
        t, _, observation, _ = simulate(GAUSSIAN, endpoint=True)
        initial = [15, 0.7, 3, 0, 0.7]
        shape = np.array(initial[:4])

        # Check successive updates against a direct least-squares solve.
        for iteration in range(1, 6):
            template = echo([*shape, 1], t)
            beta = (template @ observation) / (template @ template)
            residual = observation - beta * template
            J = unit_jacobian(shape, t)
            step, _, _, _ = np.linalg.lstsq(J, residual, rcond=None)
            shape = shape + step

            Q, k, sse = gauss_newton_gem(initial, t, observation, limit=iteration)
            self.assertEqual(k, iteration)
            assert_allclose(sse, np.sum((observation - echo(Q, t)) ** 2))
            expected = np.append(shape, beta)
            expected[3] %= 2 * np.pi
            assert_allclose(Q, expected, atol=1e-9, rtol=1e-9)

    def test_recovery_from_a_small_delay_error(self):
        initial = GAUSSIAN.copy()
        initial[1] += 0.005  # One sample at 200 MHz.
        observation = echo(GAUSSIAN, TIME)
        estimate, steps, sse = gauss_newton_gem(initial, TIME, observation, tol=1e-9, limit=100)
        self.assertLess(steps, 100)
        assert_allclose(estimate, GAUSSIAN, atol=1e-8, rtol=0)
        self.assertLess(sse, 1e-16)

    def test_noise_free_fixed_point(self):
        observation = echo(GAUSSIAN, TIME)
        estimate, steps, sse = gauss_newton_gem(GAUSSIAN, TIME, observation)
        self.assertEqual(steps, 1)
        assert_allclose(estimate, GAUSSIAN, atol=1e-12, rtol=0)
        self.assertAlmostEqual(sse, 0.0)

    def test_zero_template_outside_window(self):
        observation = echo(GAUSSIAN, TIME)
        outside_window = [25, 100, 5, 1, 1]
        with self.assertRaisesRegex(ValueError, "zero template"):
            gauss_newton_gem(outside_window, TIME, observation)

    def test_singular_normal_equations(self):
        repeated_time = np.ones_like(TIME)
        with self.assertRaises(np.linalg.LinAlgError):
            gauss_newton_gem(GAUSSIAN, repeated_time, TIME)


class GaussNewtonDiagnosticsTests(unittest.TestCase):
    def test_history_matches_individual_fits_stopped_at_each_step(self):
        t, _, y, _ = simulate(GAUSSIAN, endpoint=True)
        initial = np.array([15, 0.7, 3, 0, 0.7])
        original = initial.copy()
        q, k, sse, info = gauss_newton_gem(initial, t, y, limit=5, return_diagnostics=True)
        self.assertEqual(k, 5)
        self.assertEqual(info.status, "iteration limit")
        self.assertFalse(info.converged)
        self.assertEqual(info.sse_history.shape, (k + 1,))

        # Each SSE includes the amplitude retained at that step.
        expected = [np.sum((y - echo(original, t))**2)]
        for step in range(1, k + 1):
            estimate, _, error = gauss_newton_gem(original, t, y, limit=step)
            expected.append(error)
        assert_allclose(info.sse_history, expected, rtol=1e-12, atol=1e-14)
        self.assertEqual(info.sse_history[-1], sse)
        assert_array_equal(q, estimate)
        assert_array_equal(initial, original)

    def test_tolerance_on_last_iteration_is_distinct_from_hitting_the_limit(self):
        y = echo(GAUSSIAN, TIME)
        for delay, reason in [(0, "step tolerance"), (0.005, "iteration limit")]:
            with self.subTest(delay=delay):
                start = GAUSSIAN.copy()
                start[1] += delay
                q, k, sse, info = gauss_newton_gem(
                    start, TIME, y, limit=1, return_diagnostics=True
                )
                self.assertEqual(k, 1)
                self.assertEqual(info.status, reason)
                self.assertEqual(info.converged, delay == 0)
                self.assertEqual(info.sse_history[-1], sse)
                assert_allclose(sse, np.sum((y - echo(q, TIME))**2), atol=1e-14)

    def test_phase_wrapping_and_converged_fit_are_unchanged(self):
        start = [25, 1.005, 5, -0.2, 0.7]
        y = echo([25, 1, 5, -0.2, 1], TIME)
        estimate, steps, error = gauss_newton_gem(start, TIME, y)
        q, k, sse, info = gauss_newton_gem(start, TIME, y, return_diagnostics=True)
        self.assertTrue(info.converged)
        self.assertTrue(0 <= q[3] < 2 * np.pi)
        assert_array_equal(q, estimate)
        self.assertEqual((k, sse), (steps, error))
        self.assertEqual(len(info.sse_history), k + 1)
        self.assertEqual(info.sse_history[-1], sse)

    def test_numerical_failures_report_the_last_shape_and_projected_amplitude(self):
        cases = [
            ([25, 100, 5, 0, 1], TIME, ValueError, "zero template", 0),
            ([110, 1, 5, 0, 1], TIME, ValueError, "invalid step", 1),
            ([25, 1, 5, 0, 1], np.ones(8), np.linalg.LinAlgError, "LinAlgError", 1),
        ]
        for start, t, exception, reason, steps in cases:
            with self.subTest(reason=reason):
                y = echo([25, 1, 5, 0, 1], t)
                with self.assertRaises(exception):
                    gauss_newton_gem(start, t, y)
                q, k, sse, info = gauss_newton_gem(start, t, y, return_diagnostics=True)
                self.assertEqual((info.status, k), (reason, steps))
                self.assertFalse(info.converged)
                assert_array_equal(q[:4], start[:4])
                if k:
                    unit = echo([*start[:4], 1], t)
                    self.assertAlmostEqual(q[4], (unit @ y) / (unit @ unit))
                self.assertEqual(len(info.sse_history), k + 1)
                self.assertEqual(info.sse_history[-1], sse)
                assert_allclose(sse, np.sum((y - echo(q, t))**2), atol=1e-14)

    def test_diagnostics_do_not_hide_invalid_inputs(self):
        with self.assertRaisesRegex(ValueError, "Iteration limit"):
            gauss_newton_gem(GAUSSIAN, TIME, TIME, limit=0, return_diagnostics=True)
