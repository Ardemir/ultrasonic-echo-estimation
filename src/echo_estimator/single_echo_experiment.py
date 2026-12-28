"""Shared 8 MHz single-echo experiment for Figure 4 and Tables I, II and IIb."""

from collections import Counter
from dataclasses import dataclass

import numpy as np

from .crlb import crlb_gem, crlb_gem_numerical
from .gauss_newton_gem import fit_echo
from .gaussian_echo import gaussian_echo
from .initialization import successive_guess_gem
from .models import echo

# [alpha, tau, fc, phi, beta] in µs⁻², µs, MHz, radians and amplitude units.
TRUTH = [25, 1, 8, 1, 1]
INITIAL = [20, 0.8, 6.4, 0.8, 0.8]
FS = 200  # MHz
TIME = np.arange(2 * FS + 1) / FS  # Include both endpoints of [0, 2] µs.
SEED = 2001
N_TRIALS = 1000
SNR_LEVELS = [20, 10, 5, 2.5, 0]


def simulate_observations(*, n_trials=N_TRIALS, seed=SEED):
    """Return the clean echo, noise variances and noisy batches keyed by SNR in dB.

    Each batch has shape (n_trials, len(TIME)). One random stream advances
    across SNR levels in order. Figure 4 uses the first row of each batch.
    """
    clean = echo(TRUTH, TIME)
    alpha, _, _, _, beta = TRUTH
    energy = beta**2 / 2 * np.sqrt(np.pi / (2 * alpha))  # Part I, Eq. (7)
    rng = np.random.default_rng(seed)
    variances = {}
    observations = {}
    for snr_db in SNR_LEVELS:
        variance = energy / 10**(snr_db / 10)  # Energy convention, Eq. (8)
        noise = rng.normal(0, np.sqrt(variance), (n_trials, len(TIME)))
        variances[snr_db] = variance
        observations[snr_db] = clean + noise
    return clean, variances, observations


def run_experiment():
    """Fit the first observation in each Monte Carlo batch and the clean echo."""
    clean, variances, batches = simulate_observations(n_trials=N_TRIALS, seed=SEED)

    results = {}
    for snr_db in [None, *SNR_LEVELS]:
        if snr_db is None:
            label = "Noise free"
            variance = 0.0
            observation = clean.copy()
        else:
            label = f"{snr_db} dB"
            variance = variances[snr_db]
            observation = batches[snr_db][0].copy()

        Q, k, sse, status = fit_echo(INITIAL, TIME, observation)
        if status != "step tolerance":
            raise RuntimeError(f"{label} fit stopped at {status}")
        estimate, _ = gaussian_echo(TIME, *Q)
        results[label] = dict(
            observation=observation, estimate=estimate, variance=variance,
            parameters=Q, iterations=k, sse=sse, mse=sse / len(TIME),
        )

    return clean, results


@dataclass
class Fits:
    """One row per observation, including fits that reached the iteration limit."""

    parameters: np.ndarray
    steps: np.ndarray
    sse: np.ndarray
    status: np.ndarray

    @property
    def converged(self):
        return self.parameters[self.status == "step tolerance"]

    @property
    def failures(self):
        return Counter(self.status[self.status != "step tolerance"].tolist())


@dataclass
class Comparison:
    """Paired trials at one SNR. The fixed start is INITIAL for all rows."""

    observations: np.ndarray
    fixed: Fits
    starts: np.ndarray
    successive: Fits
    bound: np.ndarray


def observation_batches(n_trials):
    """Check Appendix A against the sampled Fisher matrix at each noise level."""
    _, variances, batches = simulate_observations(n_trials=n_trials)
    for db, batch in batches.items():
        analytical = crlb_gem(TRUTH, FS, 10**(db / 10))
        numerical = crlb_gem_numerical(TRUTH, TIME, variances[db])
        np.testing.assert_allclose(analytical, numerical, rtol=1e-9, atol=0)
        yield db, batch, analytical


def observations():
    """Yield individual observations in the notebook's SNR and trial order."""
    for db, batch, _ in observation_batches(N_TRIALS):
        for x in batch:
            yield db, x


def fit_batch(batch, starts):
    """Keep the original trial indices so both fits can be traced to the same data."""
    fits = [fit_echo(start, TIME, x) for start, x in zip(starts, batch, strict=True)]
    parameters, steps, sse, status = zip(*fits)
    return Fits(np.array(parameters), np.array(steps), np.array(sse), np.array(status))


def run_comparison(n_trials=N_TRIALS):
    """Fit each observation twice, using fixed and successive initialization."""
    results = {}
    for db, batch, bound in observation_batches(n_trials):
        fixed = fit_batch(batch, np.broadcast_to(INITIAL, (len(batch), 5)))
        starts = np.array([successive_guess_gem(TIME, x) for x in batch])
        successive = fit_batch(batch, starts)
        # Table IIb and the refinement plot require every before/after pair.
        if successive.failures or not np.isfinite(successive.parameters).all():
            raise RuntimeError(f"Check successive fits at {db:g} dB: {successive.failures}")
        results[db] = Comparison(batch, fixed, starts, successive, bound)
    return results


def phase_errors(parameters):
    """Shortest signed phase differences from the true phase, in radians."""
    return (parameters[:, 3] - TRUTH[3] + np.pi) % (2 * np.pi) - np.pi


def fixed_statistics(fits):
    """Table II uses all fixed starts that met the step tolerance."""
    samples = fits.converged
    if len(samples) < 2:
        raise ValueError("Table II requires at least two converged fits per SNR.")
    samples[:, 3] = phase_errors(samples)
    mean = samples.mean(axis=0)
    mean[3] = (TRUTH[3] + samples[:, 3].mean()) % (2 * np.pi)
    return mean, samples.var(axis=0, ddof=1)


def estimation_statistics(parameters):
    """Bias and sample variance before or after successive-start refinement."""
    errors = parameters - TRUTH
    errors[:, 3] = phase_errors(parameters)
    return errors.mean(axis=0), errors.var(axis=0, ddof=1)
