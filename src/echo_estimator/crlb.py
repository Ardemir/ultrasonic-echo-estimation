"""Gaussian echo CRLB following Demirli and Saniie (2001), Part I, Appendix A.

Parameter order is [alpha, tau, fc, phi, beta]. Use µs, MHz and radians.
The analytical formulas assume a fully observed, well-sampled bandpass echo.
"""

import numpy as np

from .derivatives import jacobian

def crlb_gem(q, fs, zeta):
    """Return the five variance bounds from the paper (A11–A15).

    fs is the sampling frequency in MHz. The paper uses the linear ratio
    zeta = Es / sigma². For an SNR in dB, use zeta = 10**(snr_db / 10).
    """
    alpha, tau, fc, phi, beta = q
    if not np.isfinite([*q, fs, zeta]).all():
        raise ValueError("Parameters, sampling frequency and zeta must be finite")
    if alpha <= 0 or fs <= 0 or zeta <= 0 or beta == 0:
        raise ValueError("Require positive alpha, fs and zeta, and nonzero beta")

    # For a complete echo, the bounds are independent of tau and phi.
    var_alpha = 8 * alpha**2 / (fs * zeta)                         # A11
    var_tau = 1 / (fs * zeta * alpha)                              # A12
    var_fc = alpha / (fs * zeta * np.pi**2)                        # A13
    var_phi = (alpha + (2 * np.pi * fc)**2) / (fs * zeta * alpha)  # A14
    var_beta = 3 * beta**2 / (2 * fs * zeta)                       # A15

    return np.array([var_alpha, var_tau, var_fc, var_phi, var_beta])


def crlb_gem_numerical(Q, t, variance):
    """Return variance bounds for [alpha, tau, fc, phi, beta] on the sampled grid.

    t contains sample times in µs. The noise variance is per sample.
    """
    if variance <= 0 or not np.isfinite(variance):
        raise ValueError("Noise variance must be positive")

    # A7 uses all five derivatives, including the amplitude derivative.
    J = jacobian(Q, t)
    fisher_information = (J.T @ J) / variance

    # Invert the full matrix before extracting the five variance bounds.
    covariance_bound = np.linalg.inv(fisher_information)
    return np.diag(covariance_bound)


def bandpass_snr(q, variance):
    """Compute the paper's linear SNR from the per-sample noise variance."""
    alpha, tau, fc, phi, beta = q
    if not np.isfinite([*q, variance]).all() or alpha <= 0 or variance <= 0:
        raise ValueError("Require finite inputs, positive alpha and positive variance")

    # Appendix A, p. 800. First find the energy at unit amplitude.
    normalized_energy = 0.5 * np.sqrt(np.pi / (2 * alpha))
    Es = beta**2 * normalized_energy
    zeta = Es / variance
    return zeta
