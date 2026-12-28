"""Format single-echo estimates for both Jupyter and the command line."""

import numpy as np

from .single_echo_experiment import INITIAL, TRUTH, estimation_statistics, fixed_statistics


def table_I(results):
    """Display phase modulo 2π without changing the fitted parameters."""

    def parameters(q):
        alpha, tau, fc, phi, beta = q
        phi = phi % (2 * np.pi)
        return " | ".join(f"{value:.4f}" for value in (alpha, tau, fc, phi, beta))

    lines = [
        "| Case | α (µs⁻²) | τ (µs) | fc (MHz) | φ (rad) | β | MSE | Steps |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        f"| Actual | {parameters(TRUTH)} | — | — |",
        f"| Initial | {parameters(INITIAL)} | — | — |",
    ]
    for label, result in results.items():
        values = parameters(result["parameters"])
        lines.append(f"| {label} | {values} | {result['mse']:.3e} | {result['iterations']} |")
    return "\n".join(lines)


def _table_row(snr, statistic, values):
    precision = ".5g" if statistic in ("Variance", "CRLB") else ".5f"
    numbers = " | ".join(format(value, precision) for value in values)
    return f"| {snr} | {statistic} | {numbers} |"


def monte_carlo_table(means, variances, bounds, *, counts=None, ratios=None):
    """Show converged counts for Table II or variance ratios for Table IIb."""
    if (counts is None) == (ratios is None):
        raise ValueError("Supply either fixed-start counts or successive-start ratios.")
    rows = [
        "| SNR | Statistic | α (µs⁻²) | τ (µs) | fc (MHz) | φ (rad) | β |",
        "|:---|:---|---:|---:|---:|---:|---:|",
        _table_row("—", "Actual", TRUTH),
    ]
    if counts is not None:
        rows.append(_table_row("—", "Initial", INITIAL))
    for db, mean in means.items():
        label = f"**{db:g} dB**"
        if counts is not None:
            label += f" ({counts[db]} fits)"
        rows.append(_table_row(label, "Mean", mean))
        rows.append(_table_row("", "Variance", variances[db]))
        rows.append(_table_row("", "CRLB", bounds[db]))
        if ratios is not None:
            values = " | ".join(f"{value:.3f}" for value in ratios[db])
            rows.append(f"| | **Variance / CRLB** | {values} |")
    return "\n".join(rows)


def tables(results):
    """Summarize the same paired fits for Tables II and IIb."""
    means, variances, counts = {}, {}, {}
    successive_means, successive_variances, ratios = {}, {}, {}
    bounds = {db: r.bound for db, r in results.items()}
    for db, result in results.items():
        means[db], variances[db] = fixed_statistics(result.fixed)
        counts[db] = len(result.fixed.converged)
        bias, variance = estimation_statistics(result.successive.parameters)
        mean = TRUTH + bias
        mean[3] %= 2 * np.pi
        successive_means[db] = mean
        successive_variances[db] = variance
        ratios[db] = variance / result.bound
    fixed = monte_carlo_table(means, variances, bounds, counts=counts)
    successive = monte_carlo_table(successive_means, successive_variances, bounds, ratios=ratios)
    return fixed, successive


def arrival_table(db, n_trials, worst, share, *, fixed, without_worst, successive):
    """Format the contribution of one trial and the three variance-to-CRLB ratios."""
    return f"""Trial **{worst + 1}** accounts for **{share:.2%}** of the sum of squared deviations
from the mean arrival-time estimate with a fixed start.

| Initialization | Trials at {db:g} dB | Arrival-time variance / CRLB |
|:---|:---|---:|
| Fixed | All {n_trials:,} | {fixed:.3f} |
| Fixed | Excluding trial {worst + 1} (diagnostic only) | {without_worst:.3f} |
| Successive | All {n_trials:,} | {successive:.3f} |"""


def arrival_diagnostic(result, db):
    """Isolate the largest fixed-start arrival error without trimming either table."""
    if result.fixed.failures:
        raise ValueError("The arrival-time comparison requires complete paired fits.")
    tau = result.fixed.parameters[:, 1]
    worst = np.argmax(np.abs(tau - TRUTH[1]))
    squared_deviations = (tau - tau.mean())**2
    share = squared_deviations[worst] / squared_deviations.sum()
    without_worst = np.delete(tau, worst).var(ddof=1)
    bound = result.bound[1]
    _, fixed_var = fixed_statistics(result.fixed)
    _, successive_var = estimation_statistics(result.successive.parameters)
    text = arrival_table(
        db, len(tau), worst, share, fixed=fixed_var[1] / bound,
        without_worst=without_worst / bound, successive=successive_var[1] / bound,
    )
    return worst, text


def print_crlb_summary(results):
    """Print variance ratios, fixed-start failures and mean iteration count."""
    print("Successive initialization + GN   Variance / analytical CRLB")
    print("   dB   fits    alpha      tau       fc      phi     beta")
    for db, result in results.items():
        fits = result.successive.parameters
        _, variance = estimation_statistics(fits)
        ratios = variance / result.bound
        print(f"{db:5g} {len(fits):6}", " ".join(f"{r:8.3f}" for r in ratios))
        if result.fixed.failures:
            print(f"{db:g} dB fixed-start failures: {dict(result.fixed.failures)}")
    steps = np.concatenate([r.successive.steps for r in results.values()])
    print(f"Mean GN iterations: {steps.mean():.3f}")
