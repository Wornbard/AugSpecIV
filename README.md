# IVOperatorLearning

Code and cached experiment outputs for conditional-operator and instrumental-variable experiments.

## Main Files

- `sample_ZX.py`: generate synthetic `Z, X` samples.
- `perturbed_operator_fitting.py`: fit spectral conditional-operator models.
- `scripts/run_ncp_comparison.py`: run a single NCP comparison setting from `experiments/config/ncp_comparison.yaml`.
- `scripts/plot_ncp_comparison.py`: regenerate the NCP comparison figure from cached metrics.
- `ncp_comparison_results.ipynb`: inspect the cached NCP comparison diagnostics and plots.

Cached NCP comparison metrics are stored under `experiments/cache/ncp_comparison/`. Paper figures are stored under `iclr_plots/`.
NCP refers to "Neural Conditional Probability" (Kostic et al. 2025), which is the original operator learning methodology on which this work was based.