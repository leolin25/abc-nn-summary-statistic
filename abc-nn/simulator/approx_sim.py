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
    Simulate the Wright-Fisher process using the Strang splitting scheme
    """
    n_steps = int(T / h)
    t = np.linspace(0.0, T, n_steps + 1)

    X = np.zeros((n_steps + 1, n_paths))
    X[0, :] = x0

    # Modified drift parameters
    theta_tilde = theta * (1.0 + a)
    diff_coeff = 0.5 * np.sqrt(-2.0 * a * theta * h)

    if abs(theta_tilde) > 1e-12:
        mu_tilde = (2.0 * mu + a) / (2.0 * (1.0 + a))
        exp_half = np.exp(-0.5 * theta_tilde * h)
    else:
        mu_tilde = 0.0
        exp_half = 1.0
        drift_half = 0.5 * theta * (mu - 0.5) * h

    for i in range(n_steps):
        for j in range(n_paths):
            if abs(theta_tilde) > 1e-12:
                x_half = mu_tilde + (X[i, j] - mu_tilde) * exp_half
            else:
                x_half = X[i, j] + drift_half

            x_half_clamped = min(max(x_half, 0.0), 1.0)

            angle = diff_coeff * np.random.standard_normal() + np.arcsin(
                np.sqrt(x_half_clamped)
            )
            x_diff = np.sin(angle) ** 2

            if abs(theta_tilde) > 1e-12:
                x_next = mu_tilde + (x_diff - mu_tilde) * exp_half
            else:
                x_next = x_diff + drift_half

            X[i + 1, j] = min(max(x_next, 0.0), 1.0)

    return X, t

@nb.njit
def cir_eum(h: float, T: float, mu: float, b: float, theta: float, x0: float, n_paths: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """
    Simulate CIR using Euler-Maruyama
    """
    n_steps = int(T / h)
    t = np.linspace(0.0, T, n_steps + 1)

    X = np.zeros((n_steps + 1, n_paths))
    X[0, :] = x0  # initial condition for all paths

    # Precompute step constants
    theta_h = theta * h
    b_sqrt_h = b * np.sqrt(h)

    for i in range(n_steps):
        for j in range(n_paths):
            x_curr = max(X[i, j], 0.0)
            x_next = (
                x_curr
                + theta_h * (mu - x_curr)
                + b_sqrt_h * np.sqrt(x_curr) * np.random.standard_normal()
            )
            X[i + 1, j] = max(x_next, 0.0)

    return X, t

@nb.njit
def cir_ss(h: float, T: float, mu: float, b: float, theta: float, x0: float, n_paths: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """
    Simulate the CIR process using Strang splitting scheme
    """
    n_steps = int(T / h)
    t = np.linspace(0.0, T, n_steps + 1)

    X = np.zeros((n_steps + 1, n_paths))
    X[0, :] = x0

    # Modified drift and diffusion parameters
    mu_tilde = mu - 0.5 * b
    exp_half = np.exp(-0.5 * theta * h)
    diff_coeff = 0.5 * np.sqrt(2.0 * theta * b * h)

    for i in range(n_steps):
        for j in range(n_paths):
            x_half = mu_tilde + (X[i, j] - mu_tilde) * exp_half

            sqrt_x = np.sqrt(max(x_half, 0.0))
            x_diff = (sqrt_x + diff_coeff * np.random.standard_normal()) ** 2

            x_next = mu_tilde + (x_diff - mu_tilde) * exp_half
            X[i + 1, j] = max(x_next, 0.0)

    return X, t