# abc-nn-summary-statistic

## Overview
Approximate Bayesian Computation (ABC) performs likelihood-free parameter inference by comparing simulated and observed data via summary statistics. This research repository evaluates the effectiveness of neural-network-learned summary statistics against hand-crafted alternatives for stochastic differential equations (SDEs), including Ornstein–Uhlenbeck (OU) and Cox–Ingersoll–Ross (CIR) processes.

Specifically, the codebase benchmarks three ABC-SMC summary statistic approaches against exact MCMC posteriors across varying SDE dynamics and parameter regimes:
1. **Canonical summaries:** Standard sample moments and autocorrelations.
2. **Model-based summaries:** Domain-informed features (e.g., kernel density estimates of the invariant distribution and power spectral density).
3. **Neural network summaries:** Learned representations via Partially Exchangeable Networks (`PENCNN`).

---

## Repository Structure

* **`DataConditionalABC-main/`**: Adapted fork of [DataConditionalABC](https://github.com/perojov/DataConditionalABC) used to run neural-network-based ABC-SMC (`forward_inference.py`) and exact MCMC reference samplers (`mcmc.py` / `mcmc_cir.py`) under `datacondabc/experiments/<model>/`.
* **`abc-nn/`**: Custom simulation and ABC-SMC framework containing exact/approximate SDE simulators (`simulator/`) and experiment runners for canonical (`exp_canonical.py`) and model-based (`exp_model_based.py`) summaries under `abc-nn/<model>/`.
* **`OU-results/` & `CIR-results-exact/`**: Archived experiment outputs grouped by subfolders (e.g., `12-12-26/`), alongside visualization scripts (`results.py` / `plots.py`) that generate posterior density comparisons and 90% credible interval tables.

---

## Running Experiments

### 1. Setup
Install dependencies and install `datacondabc` in editable mode so local simulator and sampler edits take effect immediately:
```bash
pip install -r requirements.txt
pip install -e DataConditionalABC-main/
```

### 2. Run Inference Methods (per SDE model, e.g. `ou` or `cir`)
* **Canonical ABC-SMC:**
  ```bash
  python abc-nn/<model>/exp_canonical.py
  ```
* **Model-Based ABC-SMC:**
  ```bash
  python abc-nn/<model>/exp_model_based.py
  ```
* **Neural Network ABC-SMC (`PENCNN`):**
  ```bash
  python DataConditionalABC-main/datacondabc/experiments/<model>/forward_inference.py
  ```
* **Exact MCMC Reference:**
  ```bash
  python DataConditionalABC-main/datacondabc/experiments/<model>/mcmc_cir.py  # or mcmc.py for OU
  ```

---

## Generating New Observed Data

To benchmark all methods on a fresh synthetic trajectory:
1. Uncomment the data-generation block inside `abc-nn/<model>/exp_canonical.py` (or `exp_model_based.py`) and run it to save a new `obs_data.npy` / `obs_data_cir.npy` file.
2. **Synchronize the observation file:** Copy that newly generated `.npy` file into `DataConditionalABC-main/datacondabc/experiments/<model>/` so `forward_inference.py` and the MCMC script condition on the exact same trajectory.

---

## Visualising Results

1. Create a subfolder inside `CIR-results-exact/` or `OU-results/` (e.g., `CIR-results-exact/12-12-26/`). Note: The examples use dates to keep track of project progress but this does not need to be the case
2. Move the generated particle/metric CSVs (`canonical_*.csv`, `model_*.csv`, `nn_*.csv`), `mcmc_posterior_samples.npy`, and the corresponding `obs_data*.npy` into that subfolder.
3. Update the target subfolder path inside `CIR-results-exact/plots.py` (or `OU-results/results.py`) and run it to produce posterior comparison plots and summary tables.