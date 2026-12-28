"""Gauss–Newton estimation of a single Gaussian echo."""

from dataclasses import dataclass

import numpy as np
from numpy.linalg import inv

from .derivatives import unit_jacobian
from .gaussian_echo import gaussian_echo


@dataclass(frozen=True)
class GaussNewtonDiagnostics:
    """Stopping reason and residual SSE from the supplied guess through step k."""

    status: str
    sse_history: np.ndarray

    @property
    def converged(self):
        """Whether the shape update met the step tolerance."""
        return self.status == "step tolerance"


def gauss_newton_gem(q0, t, x, *, tol=1e-3, limit=1001, return_diagnostics=False):
    """Estimate [alpha, tau, fc, phi, beta] from one observed echo.

    t contains the sample times in µs and x the corresponding observations.
    Return Q (five parameters), k (iterations) and sse (sum of squared errors).
    Phase is returned in [0, 2π) after the loop stops at tolerance or limit.

    With return_diagnostics=True, return (Q, k, sse, info). Use info.converged
    and info.status to distinguish convergence from an iteration limit, even
    on the last allowed step. info.sse_history[0] uses the supplied guess.
    Each later entry uses the shape and projected amplitude retained at that
    step, so info.sse_history[k] equals sse.

    Diagnostic mode reports a zero template, invalid step or failed solve
    with the last valid shape. Invalid inputs still raise ValueError.
    """
    history = [] if return_diagnostics else None
    Q, k, sse, status = _estimate(q0, t, x, tol, limit, sse_history=history)
    if not return_diagnostics and status in ("zero template", "invalid step"):
        raise ValueError(status)

    # Wrap only the final phase so a full turn cannot affect the step length.
    Q[3] = Q[3] % (2 * np.pi)
    if return_diagnostics:
        return Q, k, sse, GaussNewtonDiagnostics(status, np.asarray(history))
    return Q, k, sse


def fit_echo(q0, t, x, *, tol=1e-3, limit=1001):
    """Fit a single echo after absolute peak normalization, as in the notebook.

    Return the five parameters, iteration count, SSE and stopping reason.
    Amplitude and SSE are in the original observation units and squared units.
    Use gauss_newton_gem directly to fit the unnormalized observations.
    """
    start = np.array(q0, dtype=float, copy=True)
    t = np.asarray(t, dtype=float)
    x = np.asarray(x, dtype=float)
    check_inputs(start, t, x, tol)
    peak = np.max(np.abs(x))
    if peak == 0:
        raise ValueError("The observation must have a finite, nonzero peak.")

    start[4] /= peak
    Q, k, sse, info = gauss_newton_gem(
        start, t, x / peak, tol=tol, limit=limit, return_diagnostics=True
    )
    Q[4] *= peak
    return Q, k, sse * peak**2, info.status


def _sse(shape, beta, t, x):
    waveform, _ = gaussian_echo(t, *shape, beta=beta)
    residual = x - waveform
    return float(residual @ residual)


def _estimate(q0, t, x, tol, limit, *, sse_history=None):
    """Keep the stopping reason for the comparison notebook and SAGE.

    Q holds the first four parameters. Each iteration estimates beta
    separately, so its starting value does not influence the first step.
    """
    q0 = np.asarray(q0, dtype=float)
    t = np.asarray(t, dtype=float)
    x = np.asarray(x, dtype=float)
    check_inputs(q0, t, x, tol)
    if limit < 1:
        raise ValueError("Iteration limit must be positive")

    Q = q0[:4].copy()
    beta = q0[4]
    k = 0
    status = "iteration limit"

    for iteration in range(1, limit + 1):
        # 1. Form the unit-amplitude Gaussian echo.
        alpha, tau, fc, phi = Q
        unit_echo, _ = gaussian_echo(t, alpha, tau, fc, phi, beta=1)

        # 2. Project the observation onto the unit echo to estimate beta.
        energy = unit_echo @ unit_echo
        if energy <= np.finfo(float).tiny:
            status = "zero template"
            break
        # Record the current fit before the next projection overwrites beta.
        if sse_history is not None:
            sse_history.append(_sse(Q, beta, t, x))
        k = iteration
        beta = (unit_echo @ x) / energy

        # 3. Estimate the signal.
        s = beta * unit_echo

        # 4. Update the shape parameters.
        J = unit_jacobian(Q, t)
        try:
            Q_new = Q + inv(J.T @ J) @ J.T @ (x - s)
        except (np.linalg.LinAlgError, FloatingPointError) as error:
            if sse_history is None:
                raise
            status = type(error).__name__
            break

        # 5. Check the new parameters and convergence.
        if Q_new[0] <= 0 or not np.isfinite(Q_new).all():
            status = "invalid step"
            break

        change = np.linalg.norm(Q_new - Q)
        Q = Q_new
        if change <= tol:
            status = "step tolerance"
            break

    # Pair the updated shape with the last projected amplitude.
    sse = _sse(Q, beta, t, x)
    if sse_history is not None:
        sse_history.append(sse)
    return np.append(Q, beta), k, sse, status


def check_inputs(parameters, t, y, tol):
    if parameters.shape != (5,):
        raise ValueError("Expected [alpha, tau, fc, phi, beta]")
    if t.ndim != 1 or y.shape != t.shape or len(t) < len(parameters):
        raise ValueError("Expected matching time and data vectors with enough samples")
    if not all(np.isfinite(values).all() for values in (parameters, t, y)):
        raise ValueError("Parameters, times and observations must be finite")
    if parameters[0] <= 0 or tol <= 0:
        raise ValueError("Bandwidth factor and tolerance must be positive")
