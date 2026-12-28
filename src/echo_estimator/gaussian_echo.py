"""Single Gaussian echo from Demirli and Saniie (2001), Part I, Eq. (A1)."""

import numpy as np


def gaussian_echo(t, alpha, tau, fc, phi, beta):
    """Return the echo and its signed Gaussian envelope at time(s) t.

    t      Time in microseconds (a single value or an array).
    alpha  Bandwidth factor in µs⁻². Larger values narrow the pulse in time.
    tau    Arrival time in µs, at the center of the envelope.
    fc     Center frequency in MHz (cycles per µs).
    phi    Carrier phase in radians at the arrival time.
    beta   Amplitude of the envelope at the arrival time.
    """
    time_from_center = np.asarray(t) - tau

    envelope = beta * np.exp(-alpha * time_from_center**2)

    phase = 2 * np.pi * fc * time_from_center + phi
    carrier = np.cos(phase)

    echo = envelope * carrier
    return echo, envelope
