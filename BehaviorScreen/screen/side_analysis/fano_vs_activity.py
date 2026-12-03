"""
One-off check: are the busiest fish the regular ones (a ceiling on their rate), or are fish below Fano 1 unrelated to
how active they are? Per fish, over its valid trials of one control experiment (the fits' dataset): the Fano factor of
its events per trial against its mean, and its share of trials without an event against that mean.

    python fano_vs_activity.py <experiment> -d <data root>   # e.g. phototaxis; the tables as in run_analysis

Writes fano_vs_activity_<experiment>.png / .csv.
"""
import argparse

import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from BehaviorScreen.screen.control_models.model_config import get_model_config
from BehaviorScreen.screen.control_models.run_analysis import add_data_arguments, make_loaders

R_TRIAL = 6.66  # rung 14's trial gain: Fano 1 + mean / r_trial for a Poisson count with a Gamma trial gain
N_BINS = 10  # activity deciles for the binned medians


def per_fish(counts: np.ndarray, valid: np.ndarray) -> pd.DataFrame:
    """Mean, Fano and share of trials without an event of each fish with at least 2 valid trials and an event."""
    rows = [
        {"fish": f, "trials": len(c), "mean": c.mean(), "fano": c.var(ddof=1) / c.mean(), "zero_share": np.mean(c == 0)}
        for f, c in enumerate(counts[f][valid[f]] for f in range(len(counts)))
        if len(c) >= 2 and c.sum() > 0
    ]
    return pd.DataFrame(rows)


def binned(fish: pd.DataFrame, column: str) -> pd.DataFrame:
    deciles = pd.qcut(fish["mean"], N_BINS, duplicates="drop")
    return fish.groupby(deciles, observed=True).agg(mean=("mean", "median"), value=(column, "median"))


def plot(fish: pd.DataFrame, experiment: str) -> plt.Figure:
    fig, (ax_fano, ax_zero) = plt.subplots(1, 2, figsize=(9, 3.8))
    mu = np.geomspace(fish["mean"].min(), fish["mean"].max(), 100)
    for ax, column, label in ((ax_fano, "fano", "Fano (variance / mean of events per trial)"), (ax_zero, "zero_share", "trials without an event")):
        ax.scatter(fish["mean"], fish[column], s=6, alpha=0.4, color="0.3", lw=0)
        medians = binned(fish, column)
        ax.plot(medians["mean"], medians["value"], "o-", color="#d62728", ms=3, lw=1.2, label="decile median")
        rho, p = spearmanr(fish["mean"], fish[column])
        ax.set_title(f"Spearman ρ = {rho:.2f} (p = {p:.1g}), {len(fish)} fish", fontsize=9)
        ax.set(xscale="log", xlabel="mean events per trial", ylabel=label)
    ax_fano.set_yscale("log")
    for axis in (ax_fano.xaxis, ax_fano.yaxis, ax_zero.xaxis):
        axis.set_major_formatter(ScalarFormatter())
        axis.set_minor_formatter(ScalarFormatter())
    ax_fano.axhline(1, color="black", lw=0.8, ls=":", label="Poisson")
    ax_fano.plot(mu, 1 + mu / R_TRIAL, color="#1f77b4", lw=1, label=f"Gamma trial gain (r = {R_TRIAL})")
    ax_zero.plot(mu, (R_TRIAL / (R_TRIAL + mu)) ** R_TRIAL, color="#1f77b4", lw=1, label="Gamma trial gain")
    for ax in (ax_fano, ax_zero):
        ax.legend(frameon=False, fontsize=7)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(experiment, fontsize=10)
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("experiment")
    add_data_arguments(parser, required=True)
    args = parser.parse_args()
    config = get_model_config()[args.experiment]
    dataset = make_loaders(args)(config["events"]).prepare_dataset(**config["dataset"])
    fish = per_fish(dataset.event_counts_per_stream(), dataset.fish_trial_mask).assign(fish=lambda f: dataset.fish_ids[f.fish])
    fish.to_csv(f"fano_vs_activity_{args.experiment}.csv", index=False)
    print(binned(fish, "fano").rename(columns={"value": "median_fano"}).join(binned(fish, "zero_share")["value"].rename("median_zero_share")).to_string())
    plot(fish, args.experiment).savefig(f"fano_vs_activity_{args.experiment}.png", dpi=200)
    print(f"Saved fano_vs_activity_{args.experiment}.png and .csv")
