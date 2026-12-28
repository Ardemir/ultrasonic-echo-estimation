"""SAGE for superimposed Gaussian echoes (Demirli and Saniie, Part I, Fig. 5)."""

from dataclasses import dataclass

import numpy as np

from .gauss_newton_gem import _estimate, check_inputs
from .models import echo


@dataclass(frozen=True)
class SageDiagnostics:
    """Stopping reason, mixture SSE at sweeps 0, 1, ..., and inner GN events."""

    status: str
    sse_history: np.ndarray
    gn_limit_hits: tuple[tuple[int, int], ...]
    failed_echo: int | None = None

    @property
    def converged(self):
        """Whether the complete-sweep parameter change met the SAGE tolerance."""
        return self.status == "step tolerance"


def echo_sum(Q, t):
    """Each row of Q describes one echo in the mixture."""
    signal = np.zeros_like(t, dtype=float)
    for q in Q:
        signal += echo(q, t)
    return signal


def sage_gem(Q0, t, y, *, tol=1e-3, limit=3000, return_diagnostics=False):
    """Return the estimated rows [alpha, tau, fc, phi, beta] and sweep count.

    Supply one starting row per echo and matching one-dimensional vectors
    of sample times t and observations y, with at least five samples.
    Invalid inputs raise ValueError even in diagnostic mode.

    With return_diagnostics=True, also return a SageDiagnostics object.
    An inner GN iteration limit is recorded as a one-based (sweep, echo)
    pair. SAGE still uses that update. On a sweep limit or a failed inner
    fit, diagnostic mode returns the last complete sweep instead of raising.
    failed_echo identifies the one-based echo in the next, incomplete sweep.
    """
    Q = np.array(Q0, dtype=float, copy=True)
    if Q.ndim != 2 or Q.shape[1] != 5 or len(Q) == 0:
        raise ValueError("Supply one row of five parameters per echo")
    # Check the original vectors before subtraction can broadcast a scalar observation.
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    for q in Q:
        check_inputs(q, t, y, tol)

    M = len(Q)
    residual = y - echo_sum(Q, t)
    history = [residual @ residual] if return_diagnostics else []
    gn_limit_hits = []

    def finish(estimate, completed, status, failed_echo=None):
        if return_diagnostics:
            info = SageDiagnostics(status, np.asarray(history), tuple(gn_limit_hits), failed_echo)
            return estimate, completed, info
        if status == "sweep limit":
            raise RuntimeError(f"SAGE did not converge in {limit} sweeps")
        if failed_echo is not None:
            raise ValueError(status)
        return estimate, completed

    for sweep in range(1, limit + 1):
        previous = Q.copy()
        for m in range(M):
            # E-step. The residual includes all updates so far.
            expected_echo = echo(Q[m], t) + residual / M

            # M-step. Keep the stopping reason from the original GN loop.
            try:
                q, _, _, status = _estimate(Q[m], t, expected_echo, tol=1e-3, limit=1001)
            except (np.linalg.LinAlgError, FloatingPointError) as error:
                if not return_diagnostics:
                    raise
                return finish(previous, sweep - 1, type(error).__name__, m + 1)
            if status in ("invalid step", "zero template"):
                return finish(previous, sweep - 1, status, m + 1)
            if status == "iteration limit" and return_diagnostics:
                gn_limit_hits.append((sweep, m + 1))

            q[3] %= 2 * np.pi
            Q[m] = q
            residual = y - echo_sum(Q, t)

        if return_diagnostics:
            history.append(residual @ residual)

        # Compare complete sweeps. A phase crossing zero is a small change.
        change = Q - previous
        change[:, 3] = (change[:, 3] + np.pi) % (2 * np.pi) - np.pi
        if np.linalg.norm(change) <= tol:
            return finish(Q, sweep, "step tolerance")

    return finish(Q, limit, "sweep limit")
