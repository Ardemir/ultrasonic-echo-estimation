"""Print Tables II and IIb and save the two single-echo initialization diagnostics."""

from pathlib import Path

import matplotlib.pyplot as plt

from echo_estimator.single_echo_experiment import (
    N_TRIALS, SEED, TRUTH, estimation_statistics, run_comparison,
)
from echo_estimator.single_echo_figures import arrival_figure, refinement_figure
from echo_estimator.single_echo_tables import arrival_diagnostic, print_crlb_summary, tables


def compare_with_crlb(results=None):
    """Print the variance ratios and return fitted vectors for interactive use."""
    if results is None:
        results = run_comparison()
    print_crlb_summary(results)
    return {db: list(r.successive.parameters) for db, r in results.items()}


def main():
    root = Path(__file__).resolve().parents[1]
    results = run_comparison()
    fixed, successive = tables(results)
    print(f"{TRUTH[2]:g} MHz echo · {N_TRIALS:,} trials per SNR · Part I, Eq. (8) SNR · seed {SEED}")
    print("\nTable II · Fixed start (converged fits only)")
    print(fixed)
    print("\nTable IIb · Successive initialization")
    print(successive)
    print()
    compare_with_crlb(results)

    level = 2.5
    paired = results[level]
    worst, diagnostic = arrival_diagnostic(paired, level)
    print(diagnostic)
    comparison = arrival_figure(
        paired.observations[worst], paired.fixed.parameters[worst],
        paired.successive.parameters[worst], db=level, worst=worst,
    )
    comparison.savefig(root / "figures/arrival_time_comparison.png", dpi=180)
    plt.close(comparison)

    initial = {db: estimation_statistics(r.starts) for db, r in results.items()}
    refined = {db: estimation_statistics(r.successive.parameters) for db, r in results.items()}
    bounds = {db: r.bound for db, r in results.items()}
    refinement = refinement_figure(initial, refined, bounds, N_TRIALS)
    refinement.savefig(root / "figures/initialization_refinement.png", dpi=180)
    plt.close(refinement)


if __name__ == "__main__":
    main()
