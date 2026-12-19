import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import warnings

warnings.filterwarnings("ignore", category=UserWarning)
import logging

logging.getLogger("pytorch_lightning").setLevel(logging.ERROR)
import sys
import torch
import pickle
import numpy as np
from pathlib import Path
from datacondabc.samplers import abcsmc_forward
from datacondabc.simulators.approxsim import finescale_em
from datacondabc.models import schlogl
from datacondabc.nnets import PENCNN
from datacondabc.simulators.approxsim import wr_ss
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
import pandas as pd
import time

def simulate_wr(particle):
    mu, abs_a = particle
    a = -abs_a # flip a back to negative
    trajectory = wr_ss(
        h=0.01,
        T=100.0,
        mu=mu,
        a=a,
        theta=0.3,
        x0=0.0,
        n_paths=1,
    )[0]
    return trajectory.flatten() # exclude initial condition at t=0

# prior
prior_bounds = np.array([[0.01, 1], [0.01, 1]]) # sample a as positive then flip

# load saved obs data
script_dir = Path(__file__).resolve().parent
obs_1d = np.load(script_dir / 'obs_data_wr.npy')[::1000] # subsample 1 in 1000
obs = obs_1d.reshape(1, 1, -1)

# record time
t_start = time.perf_counter()
results = abcsmc_forward(
    obs=obs,
    prior_bounds=prior_bounds,
    simulator=simulate_wr,
    npart=1000,
    niter=100,
    q=75, # use percentile instead of quartile
    max_sims=1e+7,
    init_size=20000,
    amortized=False,
    always_train=False,
    ckpt_path=None
)
total_runtime_sec = time.perf_counter() - t_start

# unpack results tuple
(
    abc_particles,
    abc_weights,
    round_times,
    training_times,
    acc_rates,
    obs_summaries,
    thresholds,
    cum_sims,
) = results

n_rounds, n_part, _ = abc_particles.shape
obs_summaries_np = (
    obs_summaries.detach().cpu().numpy()
    if hasattr(obs_summaries, "detach")
    else np.asarray(obs_summaries)
)

# Align all outputs to the exact number of completed rounds
n_valid = min(
    n_rounds,
    len(round_times),
    len(acc_rates),
    len(thresholds),
    len(cum_sims),
    len(obs_summaries_np),
)

abc_particles = abc_particles[:n_valid]
abc_weights = abc_weights[:n_valid]
obs_summaries_np = obs_summaries_np[:n_valid]

abc_particles[:, :, 1] = -abc_particles[:, :, 1] # flip a back to negative for output

# Export per-round metrics
metrics_data = {
    "round": np.arange(1, n_valid + 1),
    "round_time": np.asarray(round_times)[:n_valid],
    "acceptance_rate": np.asarray(acc_rates)[:n_valid],
    "abc_threshold": np.asarray(thresholds)[:n_valid],
    "cum_total_sims": np.asarray(cum_sims)[:n_valid],
    "total_run_time": total_runtime_sec
}
for j in range(obs_summaries_np.shape[1]):
    metrics_data[f"obs_summary_{j}"] = obs_summaries_np[:, j]

pd.DataFrame(metrics_data).to_csv("nn_round_metrics.csv", index=False)

# export round outcomes as csv
pd.DataFrame({
    "round": np.repeat(np.arange(1, n_valid + 1), n_part),
    "particle_idx": np.tile(np.arange(n_part), n_valid),
    "mu": abc_particles[:, :, 0].ravel(),
    "a": abc_particles[:, :, 1].ravel(),
    "weight": abc_weights.ravel(),
}).to_csv("nn_particles_weights.csv", index=False)