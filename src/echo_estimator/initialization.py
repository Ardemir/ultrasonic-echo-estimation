"""Successive parameter estimation for a single Gaussian echo.

Y. Lu, R. Demirli, G. Cardoso, and J. Saniie (2006), "A Successive Parameter
Estimation Algorithm for Chirplet Signal Decomposition," IEEE Transactions
on Ultrasonics, Ferroelectrics, and Frequency Control, 53(11).
https://doi.org/10.1109/TUFFC.2006.152

Implementation reference: https://github.com/aluchies/chirplet/blob/master/chirplet/chirplet.py

For GEM we omit the chirp rate. We smooth the envelope to locate the echo
and use the resulting five estimates as starting values for Gauss–Newton.
"""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import hilbert

from .models import echo


def successive_guess_gem(t, x, *, peak_sigma_us=0.025, alpha_grid=None):
    """Return [alpha, tau, fc, phi, beta] for one isolated Gaussian echo.

    t is in µs and x contains the real waveform samples. The smoothing
    standard deviation defaults to 25 ns. The default bandwidth search
    includes 1 µs⁻² and the even values from 2 to 128 µs⁻².
    """
    t, x, dt = _check_samples(t, x)
    if not np.isfinite(peak_sigma_us) or peak_sigma_us <= 0:
        raise ValueError("Smoothing width must be finite and positive")

    # 1. Arrival time (µs). Smooth the envelope to suppress noise peaks.
    analytic = hilbert(x)
    envelope = np.abs(analytic)
    sigma_samples = peak_sigma_us / dt
    smoothed_envelope = gaussian_filter1d(envelope, sigma_samples)
    peak = np.argmax(smoothed_envelope)
    tau = t[peak]

    # 2. Amplitude and phase (rad). Read both from the original analytic signal.
    beta = envelope[peak]
    phi = np.angle(analytic[peak]) % (2 * np.pi)

    # 3. Center frequency (MHz). Exclude DC and the negative-frequency mirror.
    frequencies = np.fft.rfftfreq(len(x), d=dt)[1:]
    spectrum = np.abs(np.fft.rfft(x))[1:]
    fc = frequencies[np.argmax(spectrum)]

    # 4. Bandwidth factor (µs⁻²). Hold tau, fc, phi and beta fixed.
    if alpha_grid is None:
        # Retain the lower endpoint for wide echoes. GN refines between grid points.
        alpha_grid = np.concatenate(([1], np.arange(2, 129, 2)))
    alpha = _estimate_alpha(t, x, tau, fc, phi, beta, alpha_grid)

    return np.array([alpha, tau, fc, phi, beta])


def _estimate_alpha(t, x, tau, fc, phi, beta, alpha_grid):
    """Select the Gaussian echo with the largest normalized correlation."""
    alpha_grid = np.asarray(alpha_grid, dtype=float)
    if alpha_grid.ndim != 1 or alpha_grid.size == 0:
        raise ValueError("Supply a nonempty vector of bandwidth factors")
    if not np.all(np.isfinite(alpha_grid)) or np.any(alpha_grid <= 0):
        raise ValueError("Bandwidth factors must be finite and positive")

    correlations = []
    for alpha in alpha_grid:
        template = echo([alpha, tau, fc, phi, beta], t)

        # Give every template unit energy so wider pulses have no advantage.
        unit_template = template / np.linalg.norm(template)
        correlations.append(x @ unit_template)

    best_match = np.argmax(correlations)
    return alpha_grid[best_match]


def _check_samples(t, x):
    """Check that the observation is real and sampled at uniform intervals."""
    if np.iscomplexobj(x):
        raise ValueError("Supply the real waveform, not its analytic signal")
    t = np.asarray(t, dtype=float)
    x = np.asarray(x, dtype=float)
    if t.ndim != 1 or x.shape != t.shape or len(t) < 5:
        raise ValueError("Supply matching time and signal vectors of at least five samples")
    if not np.all(np.isfinite(t)) or not np.all(np.isfinite(x)):
        raise ValueError("Times and samples must be finite")
    dt = t[1] - t[0]
    if dt <= 0 or not np.allclose(np.diff(t), dt, atol=0):
        raise ValueError("Sample times must increase uniformly")
    if np.ptp(x) == 0:
        raise ValueError("A constant signal has no echo to estimate")
    return t, x, dt
