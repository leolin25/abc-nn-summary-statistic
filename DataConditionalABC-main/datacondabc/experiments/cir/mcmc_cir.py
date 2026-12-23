import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import uniform

# get repository root and package root
REPO_ROOT = Path(__file__).resolve().parents[4]
PKG_ROOT = REPO_ROOT / "DataConditionalABC-main"
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from datacondabc.samplers import mcmc_cir

results_dir = REPO_ROOT / "results" / "CIR-results-exact" / "22-12-26"
obs = np.load(results_dir / "obs_data_cir.npy")[::100] # subsample

priors = [
    uniform(loc=1.0, scale=9.0),
    uniform(loc=0.01, scale=0.99)
]

chain = mcmc_cir(
    theta=[6, 0.2],
    prior=priors,
    h=0.001,
    xo=obs,
    iterations=100000,
    sigma=2
)

# save in results directory
np.save(results_dir / "mcmc_posterior_samples.npy", chain)

rows = []

# print posterior CI
for name, col in zip(["mu", "b"], chain.T):
    q05, q50, q95 = np.percentile(col, [5, 50, 95])
    print(f"{name}: median = {q50}, 90% CI = [{q05}, {q95}]")
    rows.append({"param": name, "q05": q05, "median": q50, "q95": q95})

pd.DataFrame(rows).to_csv(results_dir / "mcmc_summary.csv", index=False)