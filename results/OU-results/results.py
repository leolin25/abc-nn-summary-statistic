from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

# change run date between experiment folders
RUN_DATE = "10-12-26"
FOLDER_DIR = Path(__file__).resolve().parent
DATA_DIR = FOLDER_DIR / RUN_DATE

true_params = {
    "mu": (2.5, r"$\mu$"),
    "sigma": (0.5, r"$\sigma$"),
    "tau": (1.5, r"$\tau$"),
}

# total_sim xlims for each row
rows = [1e5, 1e6, 1e7]

# marker styling
METHOD_STYLES = {
    "model": {"color": "black", "marker": "s", "label": "model-based"},
    "canonical": {"color": "red", "marker": "o", "label": "canonical"},
    "nn": {"color": "blue", "marker": "^", "label": "PEN"},
}

def load_abc_results(data_dir: Path) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """
    Import data from csv files
    """
    results = {}
    metrics_list = []
    particles_list = []

    # find all the round metric files
    for metrics_path in sorted(data_dir.glob("*_round_metrics.csv")):
        method = metrics_path.name.removesuffix("_round_metrics.csv")
        particles_path = data_dir / f"{method}_particles_weights.csv"

        df_metrics = pd.read_csv(metrics_path)
        df_particles = pd.read_csv(particles_path)

        results[method] = {"metrics": df_metrics, "particles": df_particles}
        metrics_list.append(df_metrics.assign(method=method))
        particles_list.append(df_particles.assign(method=method))

    return (
        results,
        pd.concat(metrics_list, ignore_index=True),
        pd.concat(particles_list, ignore_index=True),
    )


def weighted_quantiles(values: np.ndarray, quantiles: list[float], weights: np.ndarray) -> np.ndarray:
    """
    Compute exact weighted quantiles for importance-weighted SMC particles
    """
    sorter = np.argsort(values)
    v = values[sorter]
    w = weights[sorter]
    w = w / np.sum(w)
    cdf = np.cumsum(w) - 0.5 * w
    return np.interp(quantiles, cdf, v)

def compute_ci_trajectories(results: dict, param_names: list[str]) -> dict:
    """
    Compute 5%, 50% and 95% quantiles of the weighted posterior
    """
    ci_data = {}
    for method, data in results.items():
        df_m = data["metrics"].sort_values("round")
        df_p = data["particles"]

        rounds = df_m["round"].to_numpy()
        cum_sims = df_m["cum_total_sims"].to_numpy()

        ci_data[method] = {"cum_sims": cum_sims}
        for param in param_names:
            q05, q50, q95 = [], [], []
            for r in rounds:
                sub = df_p[df_p["round"] == r]
                vals = sub[param].to_numpy()
                wts = sub["weight"].to_numpy()
                low, med, high = weighted_quantiles(vals, [0.05, 0.50, 0.95], wts)
                q05.append(low)
                q50.append(med)
                q95.append(high)

            ci_data[method][param] = {
                "q05": np.array(q05),
                "q50": np.array(q50),
                "q95": np.array(q95),
            }
    return ci_data


def _sci_formatter(x: float, _) -> str:
    """
    Format x labels to sci format (e.g 1e+07)
    """
    if x == 0:
        return "0e+00"
    return f"{x:.1e}".replace(".0e", "e")


def plot(ci_data: dict, true_params: dict, budget_rows: list[float], save_path: Path | None = None,):
    """
    Plot 90% credible intervals and medians across multiple computational budgets
    """
    param_keys = list(true_params.keys())
    n_rows = len(budget_rows)
    n_cols = len(param_keys)

    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(4 * n_cols, 3 * n_rows),
        sharey="col",
    )
    axes = np.atleast_2d(axes)

    ordered_methods = [m for m in ["model", "canonical", "nn"] if m in ci_data] + [
        m for m in ci_data if m not in {"model", "canonical", "nn"}
    ]

    for c, param in enumerate(param_keys):
        true_val, latex_label = true_params[param]

        all_lows = [
            ci_data[m][param]["q05"][1:] if len(ci_data[m][param]["q05"]) > 1 else ci_data[m][param]["q05"]
            for m in ordered_methods
        ]
        all_highs = [
            ci_data[m][param]["q95"][1:] if len(ci_data[m][param]["q95"]) > 1 else ci_data[m][param]["q95"]
            for m in ordered_methods
        ]
        ymin = min(np.min(np.concatenate(all_lows)), true_val)
        ymax = max(np.max(np.concatenate(all_highs)), true_val)

        # add padding 
        pad = 0.1 * (ymax - ymin)
        col_ymin, col_ymax = ymin - pad, ymax + pad

        # plot each row with different max comp budgets
        for r, max_budget in enumerate(budget_rows):
            ax = axes[r, c]

            # true param line
            ax.axhline(true_val, color="green", linestyle="-", linewidth=1.3, zorder=1)

            for method in ordered_methods:
                style = METHOD_STYLES.get(
                    method, {"color": "gray", "marker": "d", "label": method}
                )
                sims = ci_data[method]["cum_sims"]
                q05 = ci_data[method][param]["q05"]
                q50 = ci_data[method][param]["q50"]
                q95 = ci_data[method][param]["q95"]

                ax.plot(
                    sims,
                    q95,
                    color=style["color"],
                    marker=style["marker"],
                    markersize=3,
                    linewidth=1.0,
                    label=style["label"] if (r == 0 and c == 0) else "_nolegend_",
                )
                ax.plot(
                    sims,
                    q05,
                    color=style["color"],
                    marker=style["marker"],
                    markersize=3,
                    linewidth=1.0,
                    label="_nolegend_",
                )
                ax.plot(
                    sims,
                    q50,
                    color=style["color"],
                    linestyle="--",
                    linewidth=0.85,
                    alpha=0.85,
                    label="_nolegend_",
                )

            # set xlim and ylim and add sci formatting
            ax.set_xlim(0, max_budget)
            ax.set_ylim(col_ymin, col_ymax)
            ax.xaxis.set_major_formatter(FuncFormatter(_sci_formatter))
            ax.tick_params(axis="both", labelsize=8.5, direction="in", top=True, right=True)

            # parameter symbol in top-right corner
            ax.text(
                0.95,
                0.90,
                latex_label,
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=11,
                fontweight="bold",
            )

            if c == 0:
                ax.set_ylabel("90 % CIs", fontsize=10)
            if r == n_rows - 1:
                ax.set_xlabel("total_sims", fontsize=10)

    # add legend
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="center left",
        frameon=False,
        fontsize=7,
    )
    plt.subplots_adjust(wspace=0.18, hspace=0.22)

    # save the plot
    if save_path is not None:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Saved figure to: {save_path}")

    fig.suptitle(r"OU process ($\mu=2.5, \sigma=0.5, \tau=1.5$)")
    plt.show()

def print_ci_summary(results: dict, ci_data: dict, true_params: dict) -> None:
    """
    print median and 90% credible intervals for each parameter and summary statistic
    """
    ordered_methods = [m for m in ["model", "canonical", "nn"] if m in ci_data] + [
        m for m in ci_data if m not in {"model", "canonical", "nn"}
    ]
    param_keys = list(true_params.keys())

    # final round summary per method
    final_rows = []
    for method in ordered_methods:
        label = METHOD_STYLES.get(method, {"label": method})["label"]
        sims = ci_data[method]["cum_sims"]

        for param in param_keys:
            true_val, _ = true_params[param]
            q05 = ci_data[method][param]["q05"][-1]
            q50 = ci_data[method][param]["q50"][-1]
            q95 = ci_data[method][param]["q95"][-1]
            final_rows.append(
                {
                    "Summary Stat": label,
                    "Param": param,
                    "True": f"{true_val}",
                    "Total Sims": f"{sims[-1]}",
                    "Median": f"{q50}",
                    "90% CI": f"[{q05}, {q95}]"
                }
            )

    print("Final Round Posterior Summary")
    print(pd.DataFrame(final_rows).to_string(index=False))

def plot_marginal_densities(results: dict, true_params: dict, mcmc_samples: pd.DataFrame, budget_rows: list[float]):
    """
    Plot marginal posterior densities across multiple computational budgets
    """
    param_keys = list(true_params.keys())
    n_rows = len(budget_rows)
    n_cols = len(param_keys)

    ordered_methods = [m for m in ["model", "canonical", "nn"] if m in results] + [
        m for m in results if m not in {"model", "canonical", "nn"}
    ]

    # Select particles from the last round completed within each budget
    budget_samples = {}
    for max_budget in budget_rows:
        budget_samples[max_budget] = {}
        for method in ordered_methods:
            df_m = results[method]["metrics"].sort_values("round")
            df_p = results[method]["particles"]

            within_budget = df_m[df_m["cum_total_sims"] <= max_budget]
            if not within_budget.empty:
                target_round = int(within_budget["round"].iloc[-1])
            else:
                target_round = int(df_m["round"].iloc[0])

            sub = df_p[df_p["round"] == target_round]
            wts = sub["weight"].to_numpy(dtype=float)
            wts = wts / np.sum(wts)
            budget_samples[max_budget][method] = {"df": sub, "weights": wts}

    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(4 * n_cols, 3 * n_rows),
        sharex="col",
    )
    axes = np.atleast_2d(axes)

    for c, param in enumerate(param_keys):
        true_val, latex_label = true_params[param]

        arrays = [
            budget_samples[b][m]["df"][param].to_numpy(dtype=float)
            for b in budget_rows
            for m in ordered_methods
        ]
        if mcmc_samples is not None and param in mcmc_samples:
            arrays.append(mcmc_samples[param].to_numpy(dtype=float))
        all_vals = np.concatenate(arrays)
        span = np.max(all_vals) - np.min(all_vals)

        xmin = min(np.min(all_vals), true_val) - 0.1 * span
        xmax = max(np.max(all_vals), true_val) + 0.1 * span
        x_grid = np.linspace(xmin, xmax, 400)

        for r, max_budget in enumerate(budget_rows):
            ax = axes[r, c]

            ax.axvline(
                true_val,
                color="green",
                linestyle="--",
                label="True value" if (r == 0 and c == 0) else "_nolegend_",
            )

            if mcmc_samples is not None and param in mcmc_samples:
                mcmc_vals = mcmc_samples[param].to_numpy(dtype=float)
                mcmc_kde = gaussian_kde(mcmc_vals)
                mcmc_density = mcmc_kde(x_grid)
                ax.plot(
                    x_grid,
                    mcmc_density,
                    color="orange",
                    label="Exact MCMC" if (r == 0 and c == 0) else "_nolegend_",
                )
                ax.fill_between(
                    x_grid,
                    mcmc_density,
                    color="orange",
                    alpha=0.10,
                )

            for method in ordered_methods:
                style = METHOD_STYLES.get(
                    method, {"color": "gray", "marker": "d", "label": method}
                )
                vals = budget_samples[max_budget][method]["df"][param].to_numpy(dtype=float)
                wts = budget_samples[max_budget][method]["weights"]

                kde = gaussian_kde(vals, weights=wts)
                density = kde(x_grid)

                ax.plot(
                    x_grid,
                    density,
                    color=style["color"],
                    label=style["label"] if (r == 0 and c == 0) else "_nolegend_",
                )
                ax.fill_between(
                    x_grid,
                    density,
                    color=style["color"],
                    alpha=0.10,
                )

            ax.set_xlim(xmin, xmax)
            ax.set_ylim(bottom=0)
            ax.tick_params(axis="both", labelsize=8.5, direction="in", top=True, right=True)

            if r == n_rows - 1:
                ax.set_xlabel(latex_label, fontsize=10)

            ax.text(
                0.95,
                0.90,
                latex_label,
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=11,
                fontweight="bold",
            )

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.945),
        ncol=len(labels),
        frameon=False,
        fontsize=8.5,
    )
    fig.suptitle(
        r"Marginal Posteriors Across Simulation Budgets ($\mu=2.5, \sigma=0.5, \tau=1.5$)"
    )
    plt.subplots_adjust(top=0.90, wspace=0.18, hspace=0.18)

    plt.show()

def load_mcmc_samples(data_dir: Path, param_names: list[str]) -> pd.DataFrame:
    for search_dir in (data_dir, data_dir.parent):
        npy_matches = sorted(search_dir.glob("mcmc_posterior_samples.npy"))
        if npy_matches:
            arr = np.load(npy_matches[0])
            return pd.DataFrame(arr[:, : len(param_names)], columns=param_names)

    # no match found
    return None

if __name__ == "__main__":
    results, all_metrics, all_particles = load_abc_results(DATA_DIR)
    ci_data = compute_ci_trajectories(results, list(true_params.keys()))
    mcmc_df = load_mcmc_samples(DATA_DIR, list(true_params.keys()))

    print_ci_summary(
        results=results,
        ci_data=ci_data,
        true_params=true_params
    )

    plot_marginal_densities(
        results=results,
        true_params=true_params,
        mcmc_samples=mcmc_df,
        budget_rows=rows
    )

    plot(
        ci_data=ci_data,
        true_params=true_params,
        budget_rows=rows,
        save_path=DATA_DIR / "abc_90ci_comparison.png",
    )