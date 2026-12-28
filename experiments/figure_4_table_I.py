"""Print Table I and save the 8 MHz adaptation of Figure 4 from Part I."""

from pathlib import Path

import matplotlib.pyplot as plt

from echo_estimator.single_echo_experiment import N_TRIALS, SEED, TRUTH, run_experiment
from echo_estimator.single_echo_figures import figure_4
from echo_estimator.single_echo_tables import table_I


def main():
    root = Path(__file__).resolve().parents[1]
    clean, results = run_experiment()
    figure = figure_4(clean, results)
    figure.savefig(root / "figures/figure_4.png", dpi=180)
    plt.close(figure)
    print(f"Table I · {TRUTH[2]:g} MHz echo · Part I, Eq. (8) SNR · seed {SEED}")
    print(f"Each noisy row uses the first of {N_TRIALS:,} trials at that SNR.")
    print(table_I(results))


if __name__ == "__main__":
    main()
