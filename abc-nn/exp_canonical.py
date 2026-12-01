import time

from simulator import abcsmc_forward, ou_exact
from simulator.sum_statistics import BaseSummary, CanonicalSummary, ModelSummary, NeuralSummary
from simulator.utilities import sample_prior
from functools import partial
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
import pandas as pd
from pathlib import Path

"""
This file is for experimenting the ABC-SMC algorithm with canonical summary statistics
"""

OBS_DATA_PATH = Path(__file__).resolve().parent / 'obs_data.npy'

# simulate an Ornstein-Uhlenbeck process to generate observed data
#obs = ou_exact(h=0.01, T=10.0, mu=2.5, sigma=0.5, tau=1.5, x0=0.0, n_paths=1)[0].flatten()
#np.save(OBS_DATA_PATH, obs)

# load saved obs data
obs = np.load(OBS_DATA_PATH)

def simulate_ou(particle):
    mu, sigma, tau = particle
    trajectory = ou_exact(
        h=0.01,
        T=10.0,
        mu=mu,
        sigma=sigma,
        tau=tau,
        x0=0.0,
        n_paths=1,
    )[0]
    return trajectory.flatten()

# sample 1000 particles from prior to fit summary statistic
prior_bounds = np.array([[0.01, 5], [0.01, 1], [0.01, 5]])
n_samples = 1000

# prior_bounds shape: (3, 2) where row 0 is mu, row 1 is sigma, row 2 is tau
low_bounds = prior_bounds[:, 0]
high_bounds = prior_bounds[:, 1]

prior_particles = np.random.uniform(
    low=low_bounds, 
    high=high_bounds, 
    size=(n_samples, len(prior_bounds))
)

# simulate trajectories for each sampled particle vector
calibration_paths = np.array([simulate_ou(particle) for particle in prior_particles])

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
    simulator=simulate_ou,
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
round_metrics_df.to_csv(f"canonical_round_metrics.csv", index=False)

# save particles in long format
particles_df = pd.DataFrame({
    "round": np.repeat(np.arange(1, n_rounds + 1), n_part),
    "particle_idx": np.tile(np.arange(n_part), n_rounds),
    "mu": abc_particles[:, :, 0].ravel(),
    "sigma": abc_particles[:, :, 1].ravel(),
    "tau": abc_particles[:, :, 2].ravel(),
    "weight": abc_weights.ravel(),
})
particles_df.to_csv(f"canonical_particles_weights.csv", index=False)