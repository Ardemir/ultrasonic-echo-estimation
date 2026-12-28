"""Repeated SAGE fits for two overlapping Gaussian echoes."""

from concurrent.futures import ProcessPoolExecutor
from functools import partial
from multiprocessing import get_context

import numpy as np

from .sage_gem import echo_sum, sage_gem


def _fit_pair(observation, initial, *, t, return_status=False):
    """Return ordered arrivals in µs. Keep unsuccessful trials in the sample."""
    failed = (np.nan, np.nan)
    try:
        if return_status:
            fitted, _, info = sage_gem(initial, t, observation, return_diagnostics=True)
            times = np.sort(fitted[:, 1]) if info.converged else failed
            return times, info.status
        fitted, _ = sage_gem(initial, t, observation)
    except (RuntimeError, ValueError, np.linalg.LinAlgError) as error:
        # Input errors can occur before SAGE has a diagnostic result.
        return (failed, type(error).__name__) if return_status else failed
    return np.sort(fitted[:, 1])


def simulate_observations(actual, fs, snr_db, n_trials, seed):
    """Draw Table V observations on [0, 2) µs with sample-power SNR."""
    t = np.arange(round(2 * fs)) / fs
    clean = echo_sum(actual, t)
    noise_variance = np.mean(clean**2) / 10**(snr_db / 10)

    # Generate the observations in trial order so changing workers preserves draws.
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, np.sqrt(noise_variance), (n_trials, len(t)))
    return t, clean + noise


def fit_arrivals(t, observations, starts, workers=1, *, return_status=False):
    """Return ordered arrival pairs in µs, with NaNs for unsuccessful trials.

    Each trial needs one observation matching t and two starting rows of
    five parameters. Invalid dimensions raise ValueError before fitting.
    The arrival array has shape (n_trials, 2), including for an empty batch.

    With return_status=True, return (arrivals, statuses). The string at
    statuses[i] gives the SAGE stopping reason for trial i, or the exception
    type if the fit failed before producing diagnostics. "step tolerance"
    indicates convergence, independent of the accuracy of the spacing.
    """
    t = np.asarray(t, dtype=float)
    if t.ndim != 1 or t.size < 5 or not np.isfinite(t).all():
        raise ValueError("Provide a vector of at least five finite sample times")

    # Check batch dimensions before dispatch. Numerical failures stay in trial order.
    observations = np.asarray(observations)
    starts = np.asarray(starts)
    if observations.shape in ((0,), (0, t.size)) and starts.shape in ((0,), (0, 2, 5)):
        arrivals = np.empty((0, 2))
        return (arrivals, np.empty(0, dtype=str)) if return_status else arrivals
    if observations.ndim != 2 or observations.shape[1] != t.size:
        raise ValueError("Provide one observation vector matching t per trial")
    if starts.shape != (len(observations), 2, 5):
        raise ValueError("Provide one pair of five-parameter starting vectors per observation")

    fit = partial(_fit_pair, t=t, return_status=return_status)

    if workers == 1:
        results = [fit(x, q) for x, q in zip(observations, starts)]
    else:
        # Only independent trials run in parallel. SAGE still updates echoes in order.
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
            results = list(pool.map(fit, observations, starts, chunksize=4))

    if not return_status:
        return np.array(results)
    arrivals, statuses = zip(*results)
    return np.array(arrivals), np.array(statuses)


def simulate_arrivals(
    actual, initial, fs, snr_db, n_trials, seed, workers=1, *, return_status=False
):
    """Repeat the fixed-start experiment with the same output options as fit_arrivals."""
    t, observations = simulate_observations(actual, fs, snr_db, n_trials, seed)
    return fit_arrivals(
        t, observations, [initial] * n_trials, workers, return_status=return_status
    )
