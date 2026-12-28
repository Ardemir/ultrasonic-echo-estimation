"""Gaussian echo waveforms with parameters [alpha, tau, fc, phi, beta]."""

import numpy as np

from .gaussian_echo import gaussian_echo


def components(q, t):
    """Return the Gaussian echo and its signed envelope at times t (µs)."""
    alpha, tau, fc, phi, beta = q
    return gaussian_echo(t, alpha, tau, fc, phi, beta)


def echo(q, t):
    """Evaluate just the waveform, for q = [alpha, tau, fc, phi, beta]."""
    waveform, envelope = components(q, t)
    return waveform


def gaussian_pdf(mu, variance):
    """Sample a normal probability density over ±3 standard deviations."""
    if variance <= 0:
        raise ValueError("Variance must be positive")

    standard_deviation = np.sqrt(variance)
    x = mu + standard_deviation * np.linspace(-3, 3, 101)
    exponent = -((x - mu) ** 2) / (2 * variance)
    density = np.exp(exponent) / np.sqrt(2 * np.pi * variance)
    return density, x
