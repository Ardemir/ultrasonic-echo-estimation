"""Check the five analytical bounds in Appendix A against sampled echoes."""

import unittest

import numpy as np
from numpy.testing import assert_allclose

from echo_estimator.crlb import bandpass_snr, crlb_gem, crlb_gem_numerical

TIME = np.arange(401) / 200  # 0 to 2 µs at 200 MHz


class CrlbTests(unittest.TestCase):
    def test_numerical_bounds_match_complete_echo(self):
        q = [25, 1, 8, 1, 2]
        variance = 0.01
        zeta = bandpass_snr(q, variance)
        numerical = crlb_gem_numerical(q, TIME, variance)
        self.assertEqual(numerical.shape, (5,))
        assert_allclose(numerical, crlb_gem(q, 200, zeta), rtol=1e-9)

    def test_numerical_bounds_for_half_echo(self):
        q = [25, 1, 8, 1, 1]
        t = TIME[TIME <= 1]
        full = crlb_gem_numerical(q, TIME, 0.01)
        half = crlb_gem_numerical(q, t, 0.01)
        self.assertTrue(np.all(half > full))

    def test_appendix_a_at_exactly_20_db(self):
        # Table II parameters with the nominal SNR, evaluated using A11–A15.
        q = [25, 1, 8, 1, 1]
        bounds = crlb_gem(q, fs=200, zeta=100)
        expected = [0.25, 2e-6, 0.00125 / np.pi**2, 0.00005 + 0.000512 * np.pi**2, 7.5e-5]
        assert_allclose(bounds, expected, rtol=1e-12)

    def test_bandpass_snr_scales_with_amplitude_squared(self):
        q = [25, 1, 8, 1, 2]
        assert_allclose(bandpass_snr(q, 0.01), 200 * np.sqrt(np.pi / 50))

    def test_halving_sampling_rate_doubles_variance_bounds(self):
        q = [25, 1, 8, 1, 1]
        variance = 0.01
        zeta = bandpass_snr(q, variance)
        bounds = crlb_gem(q, 200, zeta)
        assert_allclose(crlb_gem(q, 100, zeta), 2 * bounds)
        assert_allclose(crlb_gem_numerical(q, TIME[::2], variance), 2 * bounds)

    def test_zero_amplitude_is_unidentifiable(self):
        with self.assertRaises(np.linalg.LinAlgError):
            crlb_gem_numerical([25, 1, 8, 1, 0], TIME, 0.01)
