import numpy as np
import numba as nb
from math import exp, sqrt
from random import normalvariate


@nb.njit
def ou_exact(h: float, T: float, mu: float, sigma: float, tau: float, x0: float, n_paths: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """
    Simulates an Ornstein-Uhlenbeck process using the exact solution
    Args:
        h (float): step size
        T (float): total time
        mu (float): drift coefficient
        sigma (float): diffusion coefficient
        tau (float): mean reversion speed
        x0 (float): initial condition
        n_paths (int): number of trajectories to simulate
    Returns:
        tuple[np.ndarray, np.ndarray]: simulated sequences and time points
    """
    n_steps = int(T / h)
    t = np.linspace(0, T, n_steps + 1)

    # Initialize a 2D array: rows being time steps and columns being trajectories
    X = np.zeros((n_steps + 1, n_paths))
    X[0, :] = x0 # initial condition for all paths

    theta = 1.0 / tau # mean reversion rate

    # calculate constants
    exp_term = np.exp(- theta * h)
    var = (sigma**2 / (2 * theta)) * (1 - exp_term ** 2)

    # generate all random standard normal variables for all paths at once
    Z = np.random.normal(0, 1, (n_steps, n_paths))

    for i in range(n_steps):
        X[i+1, :] = X[i, :] * exp_term + mu * (1 - exp_term) + np.sqrt(var) * Z[i, :]
    
    return X, t


@nb.njit
def cir_exact(h: float, T: float, mu: float, b: float, theta: float, x0: float, n_paths: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """
    Simulates a Cox-Ingersoll-Ross (CIR) process using exact solution.
    Args:
        h (float): step size
        T (float): total time
        mu (float): long-term mean
        b (float): diffusion coefficient
        theta (float): mean reversion rate
        x0 (float): initial condition
        n_paths (int): number of trajectories to simulate
    Returns:
        tuple[np.ndarray, np.ndarray]: simulated sequences and time points
    """
    n_steps = int(T / h)
    t = np.linspace(0, T, n_steps + 1)

    # Initialize a 2D array: rows being time steps and columns being trajectories
    X = np.zeros((n_steps + 1, n_paths))
    X[0, :] = x0  # initial condition for all paths

    # Precompute transition constants
    exp_term = np.exp(-theta * h)
    scale = (b**2 * (1.0 - exp_term)) / (4.0 * theta)  # equals 1 / (2 * c)
    df = (4.0 * theta * mu) / (b**2)
    ncp_factor = exp_term / scale  # equals 2 * c * exp(-theta * h)

    for i in range(n_steps):
        for j in range(n_paths):
            ncp = ncp_factor * X[i, j]
            X[i + 1, j] = scale * np.random.noncentral_chisquare(df, nonc=ncp)

    return X, t