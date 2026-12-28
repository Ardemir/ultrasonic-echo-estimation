"""Echo derivatives from Demirli and Saniie (2001), Appendix A, A2–A6."""

import numpy as np

from .models import echo


def unit_jacobian(q, t):
    """Return the Jacobian of the unit-amplitude Gaussian echo.

    Rows correspond to samples and columns to [alpha, tau, fc, phi].
    A fifth entry in q, beta, is ignored.
    """
    if len(q) not in (4, 5):
        raise ValueError("Expected four shape parameters and optional beta")
    alpha, tau, fc, phi = q[:4]

    time_from_center = np.asarray(t) - tau
    angular_frequency = 2 * np.pi * fc
    phase = angular_frequency * time_from_center + phi

    envelope = np.exp(-alpha * time_from_center**2)
    cosine_term = envelope * np.cos(phase)
    sine_term = envelope * np.sin(phase)

    d_alpha = -(time_from_center**2) * cosine_term
    # Shifting tau moves both the Gaussian envelope and the carrier.
    d_tau = 2 * alpha * time_from_center * cosine_term + angular_frequency * sine_term
    d_fc = -2 * np.pi * time_from_center * sine_term
    d_phi = -sine_term

    return np.column_stack((d_alpha, d_tau, d_fc, d_phi))


def jacobian(q, t):
    """One row per time sample, one column per parameter in q.

    For a Gaussian echo the columns are alpha, tau, fc, phi and beta.
    Because the echo is linear in beta, its derivative with respect to
    beta is the unit-amplitude waveform, even when beta is zero.
    """
    alpha, tau, fc, phi, beta = q
    shape_derivatives = beta * unit_jacobian(q, t)
    d_echo_d_beta = echo([alpha, tau, fc, phi, 1], t)
    return np.column_stack((shape_derivatives, d_echo_d_beta))
