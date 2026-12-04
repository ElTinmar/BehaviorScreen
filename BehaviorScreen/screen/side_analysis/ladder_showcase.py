"""
Showcase of four rungs of the prey capture ladder (ipsilateral J-turns): the homogeneous Poisson rung, the best Poisson
rung (stimulus-locked rate, no gains), it with fish and trial gains, and the renewal rung with those gains (RUNGS). One
row per rung: its rate in three repetitions against the data, time rescaling, events per trial and gap after an event;
on the right, their AICs.

    python -m BehaviorScreen.screen.side_analysis.ladder_showcase -d <data root> <models folder> <output folder>

models folder: <control fits>/prey_capture_ipsi/models of a finished fit run (fit_records.json).
Each rung's GOF replicates are read from a copy of its gof_replicates folder (none are computed, the folder is never
changed). Fits and replicates made on other data, code or checks are used anyway and reported as OUTDATED.
"""
import argparse
import json
import pickle
import shutil
import tempfile
import warnings
from pathlib import Path
from typing import Any, Callable, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import OptimizeResult

from BehaviorScreen.point_process.dataset import PointProcessDataset
from BehaviorScreen.point_process.diagnostics import INK, SERIES
from BehaviorScreen.point_process import gof
from BehaviorScreen.point_process.gof import CHECKS
from BehaviorScreen.point_process.point_process import PointProcess
from BehaviorScreen.screen.control_models.model_config import get_model_config
from BehaviorScreen.screen.control_models.run_analysis import add_data_arguments, make_loaders
from BehaviorScreen.screen.control_models.tasks import load_fit_records, reuse_saved_fit, rung_folder

EXPERIMENT = "prey_capture_ipsi"
RUNGS = {"Homogeneous Poisson": 0, "Best Poisson": 5, "Poisson, fish and trial gains": 13, "Renewal": 15}
# one row each; 5: Peak_Baseline_Ripple, 13: it with fish and trial gains, 15: those gains on a renewal
N_SHOWN = 3  # first, middle and last repetition (a right and a left trial)
REPETITION_COLORS = plt.get_cmap("YlOrBr")  # light to dark: first to last repetition (blue is the other panels' data)
REBIN = 5  # dataset bins per bin of the trial rates (0.05 s -> 0.25 s)
GOF_REPLICATES = 100  # as the fit run's dashboards
COLUMNS = ["Rate (right and left averaged)", "Time rescaling (KS plot)", "Events per trial", "Inter-event intervals"]


def fitted(model: PointProcess, model_dir: Path, dataset: PointProcessDataset) -> Tuple[PointProcess, bool]:
    """
    The model at its saved fit, and whether it is outdated: the current code and data no longer reproduce its saved NLL
    (a fit run would refit it); plotted anyway.
    """
    record = load_fit_records(model_dir)[model.name]
    verdict = reuse_saved_fit(model, record, dataset)
    if verdict.startswith("reused"):
        return model, False
    print(f"OUTDATED {model.name}: {verdict.replace(': refitting', '')}; plotted from its saved fit anyway")
    params = np.asarray(record["params"], dtype=float)
    model.set_params(params)
    model.fit_result = OptimizeResult(x=params, fun=model.nll(params, dataset), success=True)
    return model, True


def replicate_copy(store: Path, model: PointProcess, dataset: PointProcessDataset, scratch: Path) -> Tuple[Path, int, bool]:
    """
    A copy of store in scratch whose key is the current one, so the bootstrap reuses its replicates as they are and
    computes none (the original is never touched); how many it holds from replicate 0 on without a gap; and whether
    they are outdated: made for another fit, data or list of checks.
    """
    copy = scratch / store.parent.name
    shutil.copytree(store, copy)
    key = json.loads((copy / "key.json").read_text()) if (copy / "key.json").exists() else {}
    current = {"params": [float(p) for p in model.params_], "n_fish": dataset.num_fish, "n_events": len(dataset.event_times), "statistics": list(CHECKS)}
    outdated = [name for name, value in current.items() if key.get(name) != value]
    fixed = {"desc": "Parametric GOF bootstrap", "seed": 42, "parametric": True, "refit": True, "refit_n_starts": 1}  # parametric_gof_bootstrap's
    (copy / "key.json").write_text(json.dumps(fixed | current))
    saved = {int(path.stem) for path in copy.glob("*.pkl")}
    n = next(i for i in range(len(saved) + 1) if i not in saved)
    if not n:
        raise RuntimeError(f"{store}: no saved GOF replicates (from replicate 0 on); run {model.name}'s dashboard first")
    with open(copy / "00000.pkl", "rb") as f:
        statistics = pickle.load(f)[0]
    missing = [name for name in CHECKS if name not in statistics]
    if outdated or missing:
        print(f"OUTDATED {store}: replicates for another {', '.join(outdated) or 'list of checks'}"
              + (f", without {missing} (left out of the p-values)" if missing else "") + "; used anyway")
    return copy, min(n, GOF_REPLICATES), bool(outdated or missing)


def without_newer_checks(refit: Callable) -> Callable:
    """refit_replicates whose replicates, saved before some checks existed, have NaN for those (no p-value)."""
    def replicates(*args: Any, **kwargs: Any) -> Tuple[list, list]:
        values, errors = refit(*args, **kwargs)
        return [{name: np.nan for name in CHECKS} | value for value in values], errors
    return replicates


gof.refit_replicates = without_newer_checks(gof.refit_replicates)


def rebinned(rate: np.ndarray) -> np.ndarray:
    n = rate.shape[-1] // REBIN * REBIN
    return rate[..., :n].reshape(*rate.shape[:-1], -1, REBIN).mean(axis=-1)


def fish_repetition_rates(dataset: PointProcessDataset) -> np.ndarray:
    """
    Each fish's rate (Hz) per repetition and bin of REBIN dataset bins: its right and left trial averaged (trials 2k and
    2k + 1 in presentation order), over its valid ones; NaN without one.
    """
    width = REBIN * dataset.binning_dt
    n_bins = int(round(dataset.duration_s / width))
    counts = np.zeros((dataset.num_fish, dataset.num_trials, n_bins))
    np.add.at(counts, (dataset.event_fish_idx, dataset.event_trials_idx, np.minimum((dataset.event_times / width).astype(int), n_bins - 1)), 1)
    counts[~dataset.fish_trial_mask] = np.nan
    with warnings.catch_warnings():  # a fish without a valid trial in a repetition: NaN
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(counts.reshape(dataset.num_fish, -1, 2, n_bins), axis=2) / width


def plot_repetitions(model: PointProcess, dataset: PointProcessDataset, ax: plt.Axes) -> None:
    """
    The rate over time in the first, middle and last repetition (right and left trial averaged), light to dark: the
    data's mean over fish ± its standard error (band) and the model's (line; simulated with history).
    """
    observed = fish_repetition_rates(model.described(dataset))
    n = np.sum(np.isfinite(observed), axis=0)
    mean, sem = np.nanmean(observed, axis=0), np.nanstd(observed, axis=0, ddof=1) / np.sqrt(n)
    surface = rebinned(model.simulated_rate(dataset) if model.uses_history else model.compute_expected_rate(dataset))
    weights = dataset.n_fish_per_trial.reshape(-1, 2)
    expected = np.einsum("rs,rsb->rb", weights, surface.reshape(len(weights), 2, -1)) / weights.sum(axis=1, keepdims=True)
    t = (np.arange(mean.shape[1]) + 0.5) * REBIN * dataset.binning_dt
    shown = np.linspace(0, len(mean) - 1, N_SHOWN).round().astype(int)
    for color, repetition in zip(REPETITION_COLORS(np.linspace(0.4, 0.95, N_SHOWN)), shown):
        ax.fill_between(t, mean[repetition] - sem[repetition], mean[repetition] + sem[repetition], color=color, alpha=0.35, lw=0)
        ax.plot(t, expected[repetition], color=color, lw=1.5, label=f"Repetition {repetition + 1}")
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Time in trial (s)")
    ax.fill_between([], [], color=INK, alpha=0.35, lw=0, label="Data, mean ± s.e.m. over fish")
    ax.plot([], [], color=INK, lw=1.5, label="Model")
    ax.legend(loc="upper right", fontsize=8, frameon=False)


def plot_aic(aic: pd.Series, ax: plt.Axes) -> None:
    """How much each rung lowers the AIC of the homogeneous rung, one bar per row of the figure."""
    gain = aic["Homogeneous Poisson"] - aic
    y = np.arange(len(gain))[::-1]
    ax.barh(y, gain, color=INK, height=0.4)
    for row, value in zip(y, gain):
        ax.text(value, row, f" {value:,.0f}", va="center", fontsize=9)
    ax.set_yticks([])
    ax.set(xlim=(min(0, gain.min()), 1.25 * gain.max()), ylim=(-0.5, len(gain) - 0.5))  # a bar level with each row
    ax.set_title("AIC gain", fontsize=11)
    ax.set_xlabel("AIC below the homogeneous rung")
    ax.spines[["top", "right", "left"]].set_visible(False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    add_data_arguments(parser, required=True)
    parser.add_argument("models", type=Path, help="The experiment's models folder of a finished fit run.")
    parser.add_argument("output", type=Path, help="Folder of the figure.")
    args = parser.parse_args()
    config = get_model_config()[EXPERIMENT]
    dataset = make_loaders(args)(config["events"]).prepare_dataset(**config["dataset"])
    models = {role: fitted(config["models"][rung], args.models, dataset) for role, rung in RUNGS.items()}
    scratch = Path(tempfile.mkdtemp())

    fig = plt.figure(figsize=(22, 4.2 * len(models)), layout="constrained")
    grid = fig.add_gridspec(len(models), 5, width_ratios=[1.3, 1, 1, 1, 0.8])
    for row, (role, (model, _)) in enumerate(models.items()):
        folder = rung_folder(RUNGS[role], model)
        print(f"{role}: {folder} ({model.name})")
        store, n_boot, _ = replicate_copy(args.models / folder / "gof_replicates", model, dataset, scratch)
        gof = model.parametric_gof_bootstrap(dataset, n_boot=n_boot, store=store)
        axes = [fig.add_subplot(grid[row, column]) for column in range(4)]
        plot_repetitions(model, dataset, axes[0])
        model.plot_panel_calibration(gof, axes[1])
        for band in [c for c in axes[1].collections if c.get_label().startswith("Pointwise")]:  # the simultaneous envelope only: the KS test's
            band.remove()
        axes[1].legend(loc="upper left", fontsize=8, frameon=False)
        model.plot_panel_stream_counts(gof, axes[2])
        model.plot_panel_post_event_gaps(gof, axes[3])
        axes[0].set_ylabel(f"{role}\n\nIpsilateral J-turn rate (Hz)", fontsize=11)
        axes[1].set(xlabel="Model CDF (uniform)", ylabel="Empirical CDF")
        axes[2].set_xticks(axes[2].get_xticks(), [t.get_text() if t.get_text().endswith("+") or int(t.get_text()) % 5 == 0 else ""
                                                  for t in axes[2].get_xticklabels()])
        axes[3].set(xlabel="Inter-event interval (s)", ylabel="Fraction of intervals per decade")
        for column, ax in enumerate(axes):  # column titles, legends and x labels once
            ax.set_title(COLUMNS[column] if row == 0 else "", fontsize=11)
            if row and ax.get_legend():
                ax.get_legend().remove()
            if row < len(models) - 1:
                ax.set_xlabel("")
    shutil.rmtree(scratch)
    plot_aic(pd.Series({role: model.aic for role, (model, _) in models.items()}), fig.add_subplot(grid[:, 4]))
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams["svg.fonttype"] = "none"
    for suffix in ("svg", "png"):
        fig.savefig(args.output / f"{EXPERIMENT}_ladder_showcase.{suffix}", dpi=200)
    print(f"Saved {args.output / EXPERIMENT}_ladder_showcase.svg and .png")


if __name__ == "__main__":
    main()
