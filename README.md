# Model-based estimation of ultrasonic echoes

*By Ramazan Demirli*

**How accurately can we estimate the parameters of ultrasonic echoes in noise, particularly when they overlap?**

In 2001, my doctoral advisor, Prof. Jafar Saniie, and I presented a model-based approach to ultrasonic echo estimation. This repository revisits that work through a Python implementation of Gaussian echo estimation algorithms. Using simulated ultrasonic echoes, we further investigate the effects of noise and initialization on parameter estimation accuracy.

The following example illustrates one of the challenges associated with estimating overlapping echoes.

## Case III · A good fit can hide a large timing error

![SAGE fits the same noisy sum with three starting guesses. Estimated spacings are 44.97 ns, 198.05 ns and 197.79 ns for echoes 200 ns apart.](figures/case_iii_decomposition.png)

All three fits follow the observed waveform (top row). With identical starting guesses (lower left), errors in the two echoes partly cancel in the sum. The estimated spacing is **44.97 ns** for echoes **200 ns** apart.

The figure shows the first trial in Section 3.2 of the [multiple-echo notebook](notebooks/multiple_echo_estimation.ipynb). In Section 3.1, the same echo pair and identical guesses gave **192.8 ns** with a different noise realization.

I tested all three starts on the same 1,000 observations of this pair at **11.7 dB sample-power SNR**. Recovery required convergence and a spacing estimate within 10% of the true value (180–220 ns).

| SAGE initialization | Converged | Recovered spacing |
|---|---:|---:|
| Identical guesses | 90.5% | 33.6% |
| Smoothed envelope | 99.7% | 62.6% |
| Successive parameter estimation (SPE) | 99.7% | 60.2% |

With envelope-based initialization, **371 of 997 converged fits** still missed the spacing window.

## Explore the notebooks

1. [Single echo estimation](notebooks/single_echo_estimation.ipynb) — Derive the Gauss–Newton update, measure bias and compare sample variances with Cramér–Rao bounds.
2. [Multiple echo estimation](notebooks/multiple_echo_estimation.ipynb) — Separate overlapping echoes and investigate why initialization matters. Section 3.3 compares paired outcomes and explains the figure above.

## Gaussian Echo Model

The [Gaussian Echo Model (GEM)](src/echo_estimator/gaussian_echo.py) describes an ultrasonic echo with five parameters.

$$
s(t)=\beta e^{-\alpha(t-\tau)^2}\cos\left(2\pi f_c(t-\tau)+\phi\right)
$$

The [Gauss–Newton estimator](src/echo_estimator/gauss_newton_gem.py) estimates the amplitude $\beta$ analytically and iteratively updates the bandwidth factor $\alpha$, arrival time $\tau$, center frequency $f_c$ and phase $\phi$. When the number of echoes is known, the [space-alternating generalized expectation-maximization (SAGE)](src/echo_estimator/sage_gem.py) algorithm estimates the parameters of one echo at a time.

## Implementation provenance

The Python estimators build on Demirli and Saniie (2001, Part I). The [SPE initializer](src/echo_estimator/initialization.py) adapts Lu et al. (2006) to echoes without chirp, using [Adam Luchies’s Chirplet code](https://github.com/aluchies/chirplet/blob/master/chirplet/chirplet.py) as an implementation reference.

This project adds absolute peak normalization for single echoes, a [paired comparison](src/echo_estimator/spacing_experiment.py) of three starting strategies and diagnostics for spacing errors.

## Run locally

From the project root, choose one environment. Create it once and activate it for each session. On Windows, use Anaconda Prompt.

**[Flexible environment](environment.yml)** for macOS (Intel or Apple silicon), Linux and Windows. The command below uses only conda-forge and requires **Conda 26.3 or later**. Check your version with `conda --version`.

```text
conda create -n scientific --override-channels -c conda-forge -f environment.yml
conda activate scientific
```

**[Reference environment](environment-reference.yml) for Apple silicon only.** It pins Python and the main libraries used for the reported results.

```text
conda env create -f environment-reference.yml
conda activate echo-reference
```

Install the project in editable mode using the active environment’s build tools. Register the notebook kernel once per environment.

```text
python -m pip install -e . --no-build-isolation
python -m ipykernel install --sys-prefix --name scientific --display-name "Python (scientific)"
python -m unittest discover -s tests -v
jupyter lab
```

Select **Python (scientific)** and run each notebook from the first cell. On an Apple silicon Mac, the single-echo notebook took about **11 seconds** and the multiple-echo notebook about **82 seconds** with eight workers. For sequential execution, set `workers=1` in both `fit_arrivals` calls in Sections 3.2 and 3.4. Run times vary with hardware.

## Repository guide

[Source](src/echo_estimator/) · [Tests](tests/) · [Standalone experiments](experiments/)

Both notebooks run independently of `experiments/`. The single-echo notebook and scripts share the [experiment settings](src/echo_estimator/single_echo_experiment.py), [plots](src/echo_estimator/single_echo_figures.py) and [tables](src/echo_estimator/single_echo_tables.py).

After setup, run either command from the project root to print the 8 MHz single-echo tables and save the corresponding plots in `figures/`.

| Command | Results |
|---|---|
| `python experiments/figure_4_table_I.py` | Table I and Figure 4 |
| `python experiments/compare_gem_initializers.py` | Tables II and IIb, arrival-time comparison and Gauss–Newton refinement |

The single-echo experiments adapt Figure 4 and Tables I–II of Part I to a common 8 MHz echo. Table II uses 1,000 trials per SNR and a minimum SNR of 0 dB. Exact reproduction of the original iteration counts and Monte Carlo results under the paper’s settings remains open.

## Citation and publications

Cite Part I for the method. For the Python code and notebooks, also cite Ramazan Demirli, *Model-based estimation of ultrasonic echoes* (version 0.1.0) [software]. See [CITATION.cff](CITATION.cff).

*IEEE Transactions on Ultrasonics, Ferroelectrics, and Frequency Control*

- R. Demirli and J. Saniie (2001). [Model-Based Estimation of Ultrasonic Echoes, Part I — Analysis and Algorithms](https://doi.org/10.1109/58.920713). 48(3), 787–802.
- R. Demirli and J. Saniie (2001). [Part II — Nondestructive Evaluation Applications](https://doi.org/10.1109/58.920714). 48(3), 803–811.
- Y. Lu, R. Demirli, G. Cardoso and J. Saniie (2006). [A Successive Parameter Estimation Algorithm for Chirplet Signal Decomposition](https://doi.org/10.1109/TUFFC.2006.152). 53(11), 2121–2131.

## License

Free for noncommercial research, teaching and personal study under the [Noncommercial Research and Education License](LICENSE). Commercial use, including R&D for a commercial product or service, requires prior written permission from Ramazan Demirli.

## Feedback

I welcome feedback on the implementation, parameter estimation methods and numerical experiments. Please contact me at [ramazan.demirli@gmail.com](mailto:ramazan.demirli@gmail.com).
