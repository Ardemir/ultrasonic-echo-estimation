"""Plots for the 8 MHz single-echo experiment. Callers display or save each figure."""

import matplotlib.pyplot as plt
import numpy as np

from .models import echo
from .single_echo_experiment import FS, SEED, TIME, TRUTH


def figure_4(clean, results):
    """Left column shows the data. Right column overlays the fit on the truth."""
    n_rows = len(results)
    fig, axes = plt.subplots(n_rows, 2, figsize=(10, 1.7 * n_rows + 1.5),
                            sharex=True, sharey=True, squeeze=False)
    fig.subplots_adjust(left=0.09, right=0.98, top=0.92, bottom=0.075,
                        hspace=0.18, wspace=0.10)
    peak = max(np.max(np.abs(r[key])) for r in results.values()
               for key in ("observation", "estimate"))
    limit = 1.12 * max(peak, np.max(np.abs(clean)))
    fig.suptitle(f"Single Gaussian echo estimation at {TRUTH[2]:g} MHz", fontsize=17, y=0.975)
    axes[0, 0].set_title("Observed echo", pad=10)
    axes[0, 1].set_title("Original and Gauss–Newton estimate", pad=10)

    for row, (label, result) in enumerate(results.items()):
        left, right = axes[row]
        left.plot(TIME, result["observation"], color="#234c68", lw=1.1)
        right.plot(TIME, clean, color="#234c68", lw=1.6, label="Original")
        right.plot(TIME, result["estimate"], color="#d04917", lw=2.1,
                   linestyle=":", label="GN estimate")

        for column, ax in enumerate((left, right)):
            letter = chr(ord("a") + 2 * row + column)
            ax.text(0.025, 0.91, f"({letter})  {label}", transform=ax.transAxes,
                    va="top", fontsize=10)
            ax.set_xlim(0, 2)
            ax.set_ylim(-limit, limit)
            ax.set_xticks([0, 0.5, 1, 1.5, 2])
            ax.set_yticks([-1, 0, 1])
            ax.grid(alpha=0.17)
            ax.spines[["top", "right"]].set_visible(False)

    fig.supylabel("Amplitude", x=0.015, fontsize=11)
    fig.supxlabel("Time (µs)", y=0.035, fontsize=11)
    axes[0, 1].legend(loc="upper right", frameon=False, fontsize=9)
    fig.text(0.5, 0.012, f"Adapted from Fig. 4   ·   {FS} MHz   ·   Eq. (8) SNR   ·   NumPy seed {SEED}",
             ha="center", fontsize=9, color="#415365")
    return fig


def arrival_figure(observation, fixed, successive, *, db, worst):
    """Overlay both fits to one observation. The trial index worst is zero-based."""
    clean = echo(TRUTH, TIME)
    trial_fits = [("Fixed start", fixed),
                  ("Successive start", successive)]
    fig, axes = plt.subplots(2, 1, figsize=(10, 5.6), sharex=True, sharey=True, layout="constrained")
    fig.suptitle(f"Trial {worst + 1} at {db:g} dB   ·   True arrival time {TRUTH[1]:.3f} µs", fontsize=15)
    for ax, (label, q) in zip(axes, trial_fits):
        fitted = echo(q, TIME)
        error_ns = 1000 * abs(q[1] - TRUTH[1])
        ax.plot(TIME, observation, color="#a5b3bf", lw=1, label="Noisy observation")
        ax.plot(TIME, clean, color="#234c68", lw=1.8, label="True echo")
        ax.plot(TIME, fitted, color="#d04917", lw=2, ls="--", label="Gauss–Newton fit")
        ax.set_title(label, loc="left", fontweight="bold")
        ax.set_title(f"Estimate {q[1]:.4f} µs   ·   Absolute error {error_ns:.2f} ns", loc="right", fontsize=10)
        ax.set(xlim=(TIME[0], TIME[-1]), ylabel="Amplitude")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.17)
    axes[1].set_xlabel("Time (µs)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3, frameon=False)
    return fig


def refinement_figure(initial, refined, bounds, n_trials):
    """Plot bias and variance before and after refinement.

    Each estimate mapping pairs an SNR in dB with (bias, sample variance).
    """
    snr_axis = sorted(bounds)
    parameters = [
        ("Bandwidth factor, α", "µs⁻²", "µs⁻⁴"),
        ("Arrival time, τ", "µs", "µs²"),
        ("Center frequency, fc", "MHz", "MHz²"),
        ("Phase, φ", "rad", "rad²"),
        ("Amplitude, β", "amplitude", "amplitude²"),
    ]

    fig, axes = plt.subplots(5, 2, figsize=(11, 13), sharex=True, layout="constrained")
    fig.suptitle(f"Before and after Gauss–Newton refinement  ·  {n_trials:,} trials per SNR", fontsize=15)

    for i, (name, unit, squared_unit) in enumerate(parameters):
        left, right = axes[i]
        left.axhline(0, color="#737d86", linestyle="--", lw=1)
        left.set_ylabel(f"{name}\n({unit})")
        right.set_ylabel(squared_unit)

        # Use the same colors and markers for bias and variance.
        methods = [
            ("Successive alone", initial, "#a75209", "^"),
            ("After Gauss–Newton", refined, "#165986", "o"),
        ]
        limit = 0
        for label, stats, color, marker in methods:
            bias = np.array([stats[snr][0][i] for snr in snr_axis])
            variance = np.array([stats[snr][1][i] for snr in snr_axis])
            standard_error = np.sqrt(variance / n_trials)

            left.errorbar(snr_axis, bias, yerr=standard_error, color=color, marker=marker,
                          capsize=3, lw=1.6, markersize=5, label=label)
            limit = max(limit, np.max(np.abs(bias) + standard_error))

            # Show a zero explicitly instead of plotting a tiny positive substitute.
            positive = np.where(variance > 0, variance, np.nan)
            right.semilogy(snr_axis, positive, color=color, marker=marker, lw=1.8, label=label)
            for snr, value in zip(snr_axis, variance):
                if value == 0:
                    right.text(snr, 0.88, f"{label}\nvariance = 0", color=color, ha="right",
                               va="top", transform=right.get_xaxis_transform(), fontsize=9)

        left.set_ylim(-1.15 * limit, 1.15 * limit)
        bound = [bounds[snr][i] for snr in snr_axis]
        right.semilogy(snr_axis, bound, "s--", color="#008475", lw=1.5,
                       markerfacecolor="none", markersize=8, label="Analytical CRLB")
        right.margins(y=0.16)

        for ax in (left, right):
            ax.set_xticks(snr_axis, [f"{snr:g}" for snr in snr_axis])
            ax.margins(x=0.06)
            ax.grid(which="major", alpha=0.2)
            ax.spines[["top", "right"]].set_visible(False)

    axes[0, 0].set_title("Bias (estimate − truth) ± 1 standard error", fontweight="bold")
    axes[0, 1].set_title("Sample variance and analytical CRLB", fontweight="bold")
    for ax in axes[-1]:
        ax.set_xlabel("SNR (dB)")
    handles, labels = axes[0, 1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=3, frameon=False)
    return fig
