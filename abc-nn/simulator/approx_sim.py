import numpy as np
import matplotlib.pyplot as plt
import numba as nb

def ou_eu(h: float, T: float, mu: float, sigma: float, tau: float, x0: float, n_paths: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """
    Simulates an Ornstein-Uhlenbeck process using Euler-Maruyama method for multiple paths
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
    
    X = np.zeros((n_steps + 1, n_paths))
    X[0, :] = x0 

    Z = np.random.normal(0, 1, (n_steps, n_paths))

    for i in range(n_steps):
        # Calculate drift and diffusion for all paths simultaneously
        drift = (1 / tau) * (mu - X[i, :]) * h
        diffusion = sigma * np.sqrt(h) * Z[i, :]
        
        X[i+1, :] = X[i, :] + drift + diffusion

    return X, t

@nb.njit
def wr_ss(h: float, T: float, mu: float, a: float, theta: float, x0: float, n_paths: int = 1):
    """
    Simulate the Wright-Fisher process using Strang splitting method
    """
    n_steps = int(T / h)
    t = np.linspace(0.0, T, n_steps + 1)

    # Initialize a 2D array: rows being time steps and columns being trajectories
    X = np.zeros((n_steps + 1, n_paths))
    X[0, :] = x0

    # Precompute step constants
    exp_half = np.exp(-0.5 * theta * h)
    a_sqrt_h = a * np.sqrt(h)

    for i in range(n_steps):
        for j in range(n_paths):
            x_half = mu + (X[i, j] - mu) * exp_half

            diff_term = np.sqrt(max(x_half * (1.0 - x_half), 0.0))
            x_diff = x_half + a_sqrt_h * diff_term * np.random.standard_normal()
            x_diff = min(max(x_diff, 0.0), 1.0)

            X[i + 1, j] = mu + (x_diff - mu) * exp_half

    return X, t