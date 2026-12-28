"""Check the Gaussian echo at times where the cosine is easy to evaluate."""

import unittest

import numpy as np

from echo_estimator.gaussian_echo import gaussian_echo


class GaussianEchoTests(unittest.TestCase):
    def test_phase_at_arrival(self):
        echo, envelope = gaussian_echo(
            t=1.5, alpha=25, tau=1.5, fc=5, phi=np.pi / 3, beta=2
        )
        self.assertAlmostEqual(envelope, 2)
        self.assertAlmostEqual(echo, 1)  # 2 cos(π/3)

    def test_quarter_cycle_on_each_side_of_arrival(self):
        # At 1 MHz, a quarter cycle takes 0.25 µs.
        echo, envelope = gaussian_echo(
            t=[0.75, 1, 1.25], alpha=16, tau=1, fc=1, phi=np.pi / 2, beta=2
        )
        # The three carrier phases are 0, π/2 and π.
        np.testing.assert_allclose(envelope, [2 / np.e, 2, 2 / np.e])
        np.testing.assert_allclose(echo, [2 / np.e, 0, -2 / np.e], atol=1e-14)
