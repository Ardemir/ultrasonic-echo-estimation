"""Generate a clean echo or sum of echoes, then add noise."""

import numpy as np

from .models import echo


def simulate(q, fs=100, std=0.1, *, endpoint=False, seed=2001, noise=None):
    """Return time (µs), clean signal, noisy observation and realized SNR (dB).

    Supply one [alpha, tau, fc, phi, beta] vector or one row per echo.
    fs is the sampling frequency in MHz. Supply explicit noise samples
    to repeat a measurement, or use std for Gaussian noise.
    """
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError("Sampling frequency must be positive")
    if not np.isfinite(std) or std < 0:
        raise ValueError("Noise standard deviation must be nonnegative")

    # Set endpoint=True to include the final sample on a 2 µs grid.
    duration = 2.0
    sample_count = int(np.floor(duration * fs))
    if endpoint:
        sample_count += 1
    t = np.arange(sample_count) / fs

    clean_signal = np.zeros_like(t)
    for parameters in np.atleast_2d(q):
        clean_signal = clean_signal + echo(parameters, t)

    if noise is None:
        generator = np.random.default_rng(seed)
        noise = generator.normal(0, std, sample_count)
    else:
        noise = np.asarray(noise, dtype=float)
        if noise.shape != t.shape:
            raise ValueError("Supply one noise sample per time point")

    observation = clean_signal + noise
    signal_energy = clean_signal @ clean_signal
    noise_energy = noise @ noise
    # A nonzero echo with no noise has infinite SNR.
    with np.errstate(divide="ignore", invalid="ignore"):
        snr_db = 10 * np.log10(signal_energy / noise_energy)

    return t, clean_signal, observation, snr_db
