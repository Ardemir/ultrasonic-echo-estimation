"""Independent checks of the single-echo experiment in Fig. 4 and Table I."""

import unittest

import matplotlib.pyplot as plt
import numpy as np
from numpy.testing import assert_allclose

from echo_estimator.crlb import bandpass_snr
from echo_estimator.gauss_newton_gem import _estimate, fit_echo, gauss_newton_gem
from echo_estimator.gaussian_echo import gaussian_echo
from echo_estimator.single_echo_experiment import INITIAL, TIME, TRUTH, observations, run_experiment
from echo_estimator.single_echo_figures import figure_4
from echo_estimator.single_echo_tables import table_I


class SingleEchoTests(unittest.TestCase):
    def test_figure_4_pairs_each_observation_with_its_fit(self):
        clean, results = run_experiment()
        figure = figure_4(clean, results)
        self.addCleanup(plt.close, figure)
        panels = zip(figure.axes[::2], figure.axes[1::2], results.values(), strict=True)
        for left, right, fit in panels:
            np.testing.assert_array_equal(left.lines[0].get_ydata(), fit["observation"])
            np.testing.assert_array_equal(right.lines[0].get_ydata(), clean)
            np.testing.assert_array_equal(right.lines[1].get_ydata(), fit["estimate"])

    def test_each_noisy_panel_uses_the_first_monte_carlo_trial(self):
        _, results = run_experiment()
        self.assertEqual(TRUTH[2], 8)
        checked = set()
        for snr_db, observation in observations():
            label = f"{snr_db} dB"
            if label not in checked:
                np.testing.assert_array_equal(results[label]["observation"], observation)
                checked.add(label)
        self.assertEqual(checked, set(results) - {"Noise free"})

    def test_table_displays_normalized_phase(self):
        _, results = run_experiment()
        original = results["Noise free"]["parameters"].copy()
        row = next(line for line in table_I(results).splitlines() if "Noise free" in line)
        self.assertEqual(row.split("|")[5].strip(), "1.0000")
        np.testing.assert_array_equal(results["Noise free"]["parameters"], original)

    def test_noise_free_recovery(self):
        clean, results = run_experiment()
        self.assertEqual(list(results), [
            "Noise free", "20 dB", "10 dB", "5 dB", "2.5 dB", "0 dB"
        ])
        assert_allclose(TIME, np.linspace(0, 2, 401))
        fit = results["Noise free"]
        assert_allclose(fit["parameters"], TRUTH, atol=0.001, rtol=0)
        assert_allclose(fit["estimate"], clean, atol=1e-5)

    def test_phase_wrap_preserves_iterations_and_error(self):
        for phase in (-0.01, 2 * np.pi + 0.01):
            start = [25, 1, 5, phase, 1]
            x, _ = gaussian_echo(TIME, *start)
            raw, steps, error, _ = _estimate(start, TIME, x, 1e-3, 1001)
            q, k, sse = gauss_newton_gem(start, TIME, x)
            self.assertEqual((k, sse), (steps, error))
            self.assertAlmostEqual(q[3], phase % (2 * np.pi))
            assert_allclose(gaussian_echo(TIME, *q)[0], gaussian_echo(TIME, *raw)[0], atol=1e-13)

    def test_energy_and_residuals(self):
        clean, results = run_experiment()
        # Check the SNR convention independently against the CRLB module.
        for label, fit in results.items():
            if label != "Noise free":
                snr_db = 10 * np.log10(bandpass_snr(TRUTH, fit["variance"]))
                self.assertAlmostEqual(snr_db, float(label.split()[0]), places=10)
            residual = fit["observation"] - fit["estimate"]
            assert_allclose(fit["sse"], np.sum(residual**2))
            assert_allclose(fit["mse"], np.mean(residual**2))

    def test_starting_amplitude_is_replaced(self):
        _, results = run_experiment()
        prose_start = [*INITIAL[:4], 0.7]
        for fit in results.values():
            q, k, sse, status = fit_echo(prose_start, TIME, fit["observation"])
            self.assertEqual(status, "step tolerance")
            assert_allclose(q, fit["parameters"])
            self.assertEqual(k, fit["iterations"])
            self.assertAlmostEqual(sse, fit["sse"])
