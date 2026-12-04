"""
Showcase of four rungs of the prey capture ladder (ipsilateral J-turns): the homogeneous Poisson rung, the best Poisson
rung (stimulus-locked rate, no gains), it with fish and trial gains, and the renewal rung with those gains (RUNGS). One
row per rung: its rate in the first and last repetitions against the data, time rescaling, events per trial and gap after an event;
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
from BehaviorScreen.screen.control_models.model_config import PREY_STIM_FREQ, get_model_config
from BehaviorScreen.screen.control_models.run_analysis import add_data_arguments, make_loaders
from BehaviorScreen.screen.control_models.tasks import load_fit_records, reuse_saved_fit, rung_folder

EXPERIMENT = "prey_capture_ipsi"
RUNGS = {"Homogeneous Poisson": 0, "Best Poisson": 5, "Poisson, fish and trial gains": 13, "Renewal": 15}
# one row each; 5: Peak_Baseline_Ripple, 13: it with fish and trial gains, 15: those gains on a renewal
N_SHOWN = 2  # first and last repetition (a right and a left trial each)
REPETITION_COLORS = plt.get_cmap("YlOrBr")  # light to dark: first to last repetition (blue is the other panels' data)
TIME_SHOWN_S = 10.0  # the rate panels' time axis: the start of the trial
REBIN = 2  # dataset bins per bin of the trial rates (0.05 s -> 0.1 s)
GOF_REPLICATES = 100  # as the fit run's dashboards
PREY_ARC_DEG = (20, 90)  # the prey's sweep, from and to (PREY_STIM_FREQ: its speed over twice its span)
STIMULUS_HEIGHT = 0.6  # the stimulus row's height, in rung rows
RATE_WIDTH = 2.6  # the rate panels' width, in heights (the other panels are square)
COLUMNS = ["", "Time rescaling (KS plot)", "Events per trial", "Inter-event intervals"]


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
    The rate over time in the first and last repetition (right and left trial averaged), light to dark: the
    data's mean over fish (solid) and the model's (dashed; simulated with history).
    """
    observed = np.nanmean(fish_repetition_rates(model.described(dataset)), axis=0)
    surface = rebinned(model.simulated_rate(dataset) if model.uses_history else model.compute_expected_rate(dataset))
    weights = dataset.n_fish_per_trial.reshape(-1, 2)
    expected = np.einsum("rs,rsb->rb", weights, surface.reshape(len(weights), 2, -1)) / weights.sum(axis=1, keepdims=True)
    t = (np.arange(observed.shape[1]) + 0.5) * REBIN * dataset.binning_dt
    within = t <= TIME_SHOWN_S
    t, observed, expected = t[within], observed[:, within], expected[:, within]
    shown = np.linspace(0, len(observed) - 1, N_SHOWN).round().astype(int)
    for color, repetition in zip(REPETITION_COLORS(np.linspace(0.45, 0.95, N_SHOWN)), shown):
        ax.plot(t, observed[repetition], color=color, lw=1.2, label=f"Repetition {repetition + 1}")
        ax.plot(t, expected[repetition], color=color, lw=1.5, ls="--")
    ax.set(xlim=(0, TIME_SHOWN_S), ylim=(0, None))
    ax.set_xlabel("Time in trial (s)")
    ax.plot([], [], color=INK, lw=1.2, label="Data, mean over fish")
    ax.plot([], [], color=INK, lw=1.5, ls="--", label="Model")
    ax.legend(loc="upper right", fontsize=8, frameon=False)


def style(ax: plt.Axes) -> None:
    """One style for every panel: no grid, no top and right spines."""
    ax.grid(False)
    ax.spines[["top", "right"]].set_visible(False)


def plot_stimulus(position: plt.Axes, phase: plt.Axes) -> None:
    """The prey's azimuth and its phase over the rate panels' time (ZebVR's cosine sweep, from trial start)."""
    t = np.linspace(0, TIME_SHOWN_S, 2000)
    cycle = PREY_STIM_FREQ * t
    start, stop = PREY_ARC_DEG
    position.plot(t, start + (stop - start) * (1 - np.cos(2 * np.pi * cycle)) / 2, color=INK, lw=1.2)
    phase.plot(t, 2 * np.pi * (cycle % 1), color=INK, lw=1.2)
    position.set(ylabel="Prey\nazimuth (°)", yticks=PREY_ARC_DEG)
    phase.set(ylabel="Phase (rad)", yticks=[0, np.pi, 2 * np.pi], yticklabels=["0", "π", "2π"])
    position.set_title("Prey stimulus, and the rate (right and left averaged)", fontsize=11)
    for ax in (position, phase):
        style(ax)
        ax.tick_params(labelbottom=False)


def mark_phases(model: PointProcess, axes: list) -> None:
    """Faint vertical lines where the stimulus' phase equals the model's phi1 (solid) and phi2 (dotted), on every axes."""
    omega = 2 * np.pi * PREY_STIM_FREQ
    for name, ls in (("phi1", "-"), ("phi2", ":")):
        phase = model.param_dict_[name] % (2 * np.pi)
        for t in np.arange(phase, omega * TIME_SHOWN_S, 2 * np.pi) / omega:
            for ax in axes:
                ax.axvline(t, color=INK, alpha=0.2, lw=0.8, ls=ls, zorder=0)
        axes[1].plot([], [], color=INK, alpha=0.4, lw=0.8, ls=ls, label=f"$\\phi_{name[-1]}$, best model by AIC")
    axes[1].legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=8, frameon=False)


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
    style(ax)
    ax.spines["left"].set_visible(False)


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

    fig = plt.figure(figsize=(24, 3.6 * (len(models) + STIMULUS_HEIGHT)), layout="constrained")
    grid = fig.add_gridspec(len(models) + 2, 5, width_ratios=[RATE_WIDTH, 1, 1, 1, 1], height_ratios=[STIMULUS_HEIGHT / 2] * 2 + [1] * len(models))
    stimulus = [fig.add_subplot(grid[0, 0])]
    stimulus.append(fig.add_subplot(grid[1, 0], sharex=stimulus[0]))
    plot_stimulus(*stimulus)
    rate_axes = []
    for row, (role, (model, _)) in enumerate(models.items()):
        folder = rung_folder(RUNGS[role], model)
        print(f"{role}: {folder} ({model.name})")
        store, n_boot, _ = replicate_copy(args.models / folder / "gof_replicates", model, dataset, scratch)
        gof = model.parametric_gof_bootstrap(dataset, n_boot=n_boot, store=store)
        axes = [fig.add_subplot(grid[row + 2, 0], sharex=stimulus[0])] + [fig.add_subplot(grid[row + 2, column]) for column in range(1, 4)]
        plot_repetitions(model, dataset, axes[0])
        rate_axes.append(axes[0])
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
        for column, ax in enumerate(axes):  # one style; column titles, legends and x labels once
            style(ax)
            ax.set_box_aspect(1 / RATE_WIDTH if column == 0 else 1)  # every panel as high as the square ones
            ax.set_title(COLUMNS[column] if row == 0 and column else "", fontsize=11)
            if row and ax.get_legend():
                ax.get_legend().remove()
            if row < len(models) - 1:
                ax.set_xlabel("")
    shutil.rmtree(scratch)
    best = min((model for model, _ in models.values() if "phi1" in model.param_names), key=lambda m: m.aic)
    mark_phases(best, stimulus + rate_axes)
    plot_aic(pd.Series({role: model.aic for role, (model, _) in models.items()}), fig.add_subplot(grid[2:, 4]))
    fig.align_ylabels(fig.axes)
    fig.canvas.draw()  # laid out: the rate panels' width (fixed by their aspect) given to the stimulus rows, the layout frozen
    fig.set_layout_engine("none")
    rate = rate_axes[0].get_position()
    for ax in stimulus:
        ax.set_position([rate.x0, ax.get_position().y0, rate.width, ax.get_position().height])
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams["svg.fonttype"] = "none"
    for suffix in ("svg", "png"):
        fig.savefig(args.output / f"{EXPERIMENT}_ladder_showcase.{suffix}", dpi=200)
    print(f"Saved {args.output / EXPERIMENT}_ladder_showcase.svg and .png")


if __name__ == "__main__":
    main()
