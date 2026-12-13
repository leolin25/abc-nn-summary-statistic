import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from simulator import abcsmc_forward
from simulator.exact_sim import cir_exact
from simulator.sum_statistics import CanonicalSummary

"""
This file is for experimenting the ABC-SMC algorithm with canonical summary statistics
"""

OBS_DATA_PATH = Path(__file__).resolve().parent / 'obs_data_cir.npy'

# generate obs data
#obs = cir_exact(h=1e-5, T=10.0, mu=6, b=0.2, theta=2, x0=6.0, n_paths=1)[0].flatten()
#np.save(OBS_DATA_PATH, obs)

# load saved obs data
obs = np.load(OBS_DATA_PATH)[::1000] # subsample 1 in 1000

def simulate_cir(particle):
    mu, b = particle
    trajectory = cir_exact(
        h=0.01,
        T=10.0,
        mu=mu,
        b=b,
        theta=2,
        x0=6.0,
        n_paths=1,
    )[0]
    return trajectory.flatten()

# sample 1000 particles from prior to fit summary statistic
prior_bounds = np.array([[1, 10], [0.01, 1]])
n_samples = 1000

# prior_bounds shape: (2, 2) where row 0 is mu, row 1 is b  
low_bounds = prior_bounds[:, 0]
high_bounds = prior_bounds[:, 1]

prior_particles = np.random.uniform(
    low=low_bounds, 
    high=high_bounds, 
    size=(n_samples, len(prior_bounds))
)

# simulate trajectories for each sampled particle vector
calibration_paths = np.array([simulate_cir(particle) for particle in prior_particles])

# initialize canonical sum stats
summarise = CanonicalSummary()
summarise.fit(calibration_paths)

# print diagnostic data
print('Fitted summary statistic medians: ', summarise.medians)
print('Fitted summary statistic MADs: ', summarise.mads)

# start the abc
t_start = time.perf_counter()
results = abcsmc_forward(
    obs=obs,
    prior_bounds=prior_bounds,
    simulator=simulate_cir,
    summarise=summarise,
    n_part=1000,
    max_iter=100,
    q=0.75,
    max_sims=1e+7
)
total_runtime_sec = time.perf_counter() - t_start

# Unpack 7-element results tuple
(
    abc_particles,
    abc_weights,
    round_times,
    acc_rates,
    obs_summaries,
    thresholds,
    cum_sims,
) = results

n_rounds, n_part, _ = abc_particles.shape
obs_summaries_np = np.asarray(obs_summaries)

# export results as csv
metrics_data = {
    "round": np.arange(1, n_rounds + 1),
    "round_time": round_times,
    "acceptance_rate": acc_rates,
    "abc_threshold": thresholds,
    "cum_total_sims": cum_sims,
    "total_run_time": total_runtime_sec
}
for j in range(obs_summaries_np.shape[1]):
    metrics_data[f"obs_summary_{j}"] = obs_summaries_np[:, j]

round_metrics_df = pd.DataFrame(metrics_data)
round_metrics_df.to_csv(f"canonical_exact_round_metrics.csv", index=False)

# save particles in long format
particles_df = pd.DataFrame({
    "round": np.repeat(np.arange(1, n_rounds + 1), n_part),
    "particle_idx": np.tile(np.arange(n_part), n_rounds),
    "mu": abc_particles[:, :, 0].ravel(),
    "b": abc_particles[:, :, 1].ravel(),
    "weight": abc_weights.ravel(),
})
particles_df.to_csv("canonical_exact_particles_weights.csv", index=False)