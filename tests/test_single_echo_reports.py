"""Check the standalone tables against the single-echo notebook's saved results."""

import json
from pathlib import Path
import unittest

import matplotlib.pyplot as plt
import numpy as np

from echo_estimator import single_echo_experiment as comparison
from echo_estimator.single_echo_figures import arrival_figure, refinement_figure
from echo_estimator.single_echo_tables import arrival_diagnostic, monte_carlo_table, table_I, tables


ROOT = Path(__file__).resolve().parents[1]


class SingleEchoTableTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Read Markdown only. Never execute or rewrite a notebook during the suite.
        path = ROOT / "notebooks/single_echo_estimation.ipynb"
        notebook = json.loads(path.read_text(encoding="utf-8"))
        cls.markdown = [
            "".join(output["data"]["text/markdown"]).strip()
            for cell in notebook["cells"]
            for output in cell.get("outputs", [])
            if "text/markdown" in output.get("data", {})
        ]
        _, cls.examples = comparison.run_experiment()
        cls.results = comparison.run_comparison()

    def test_standalone_tables_match_the_notebook(self):
        fixed, successive = tables(self.results)
        for name, table in [("I", table_I(self.examples)), ("II", fixed), ("IIb", successive)]:
            with self.subTest(table=name):
                self.assertIn(table, self.markdown)

    def test_fixed_start_matches_table_I_and_preserves_convergence_counts(self):
        for db, result in self.results.items():
            with self.subTest(db=db):
                example = self.examples[f"{db} dB"]
                fixed = result.fixed
                np.testing.assert_array_equal(fixed.parameters[0], example["parameters"])
                self.assertEqual(fixed.steps[0], example["iterations"])
                self.assertEqual(fixed.sse[0], example["sse"])
                self.assertEqual(fixed.failures, {"iteration limit": 7} if db == 0 else {})
                self.assertEqual(len(fixed.converged), 993 if db == 0 else 1000)
                self.assertEqual(len(result.successive.converged), 1000)

    def test_arrival_diagnostic_preserves_trial_pairing_and_both_tables(self):
        before = tables(self.results)
        result = self.results[2.5]
        index, diagnostic = arrival_diagnostic(result, 2.5)
        self.assertEqual(index + 1, 819)
        self.assertIn(diagnostic, self.markdown)
        self.assertAlmostEqual(result.fixed.sse[index], 46.28, places=2)
        self.assertAlmostEqual(result.successive.sse[index], 26.56, places=2)
        self.assertEqual(tables(self.results), before)

    def test_arrival_figure_matches_both_fits_for_the_same_trial(self):
        result = self.results[2.5]
        i, _ = arrival_diagnostic(result, 2.5)
        figure = arrival_figure(
            result.observations[i], result.fixed.parameters[i],
            result.successive.parameters[i], db=2.5, worst=i,
        )
        self.addCleanup(plt.close, figure)
        for axis, fits in zip(figure.axes, (result.fixed, result.successive), strict=True):
            observed, _, estimate = axis.lines
            np.testing.assert_array_equal(observed.get_ydata(), result.observations[i])
            residual = observed.get_ydata() - estimate.get_ydata()
            self.assertAlmostEqual(residual @ residual, fits.sse[i])

    def test_refinement_plot_preserves_variances_and_bounds_in_snr_order(self):
        stats = comparison.estimation_statistics
        initial = {db: stats(r.starts) for db, r in self.results.items()}
        refined = {db: stats(r.successive.parameters) for db, r in self.results.items()}
        bounds = {db: r.bound for db, r in self.results.items()}
        figure = refinement_figure(initial, refined, bounds, comparison.N_TRIALS)
        self.addCleanup(plt.close, figure)
        levels = sorted(bounds)
        for i, axis in enumerate(figure.axes[1::2]):
            start, fit, bound = axis.lines
            for line, values in [(start, initial), (fit, refined)]:
                expected = np.array([values[db][1][i] for db in levels])
                # Zero variance is labeled separately on a logarithmic axis.
                np.testing.assert_array_equal(line.get_xdata(), levels)
                np.testing.assert_array_equal(line.get_ydata(), np.where(expected > 0, expected, np.nan))
            np.testing.assert_array_equal(bound.get_ydata(), [bounds[db][i] for db in levels])


class StatisticsTests(unittest.TestCase):
    def test_monte_carlo_table_requires_one_initialization_mode(self):
        with self.assertRaises(ValueError):
            monte_carlo_table({}, {}, {})
        with self.assertRaises(ValueError):
            monte_carlo_table({}, {}, {}, counts={}, ratios={})

    def test_phase_wrap_and_failed_fit_filtering(self):
        # Both successful phases are close to zero, on opposite sides of 2π.
        parameters = np.array([[24, 1, 8, 2 * np.pi - 0.1, 1],
                               [80, 3, 2, 2, 4],
                               [26, 1, 8, 0.1, 1]])
        fits = comparison.Fits(
            parameters, np.array([10, 1001, 1001]), np.zeros(3),
            np.array(["step tolerance", "iteration limit", "step tolerance"]),
        )
        mean, variance = comparison.fixed_statistics(fits)
        np.testing.assert_allclose(mean, [25, 1, 8, 0, 1], atol=1e-14)
        np.testing.assert_allclose(variance, [2, 0, 0, 0.02, 0])
        bias, paired_variance = comparison.estimation_statistics(fits.converged)
        np.testing.assert_allclose(bias, [0, 0, 0, -1, 0])
        np.testing.assert_allclose(paired_variance, variance)
