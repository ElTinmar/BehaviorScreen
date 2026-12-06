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
from matplotlib.lines import Line2D
from matplotlib.transforms import blended_transform_factory
from scipy.optimize import OptimizeResult

from BehaviorScreen.point_process.dataset import PointProcessDataset
from BehaviorScreen.point_process.diagnostics import BAND, INK, OBSERVED
from BehaviorScreen.point_process import gof
from BehaviorScreen.point_process.gof import CHECKS
from BehaviorScreen.point_process.point_process import PointProcess
from BehaviorScreen.screen.control_models.model_config import PREY_STIM_FREQ, get_model_config
from BehaviorScreen.screen.control_models.run_analysis import add_data_arguments, make_loaders
from BehaviorScreen.screen.control_models.tasks import load_fit_records, reuse_saved_fit, rung_folder

EXPERIMENT = "prey_capture_ipsi"
RUNGS = {"Homogeneous Poisson": 0, "Best Poisson": 5, "Poisson, fish and trial gains": 13, "Renewal": 15}
FORMULAS = {  # each row's model, building on the one above (the rungs' full formulas: their latex_formula), and its symbols
    "Homogeneous Poisson": (r"$\lambda = B$", ""),
    "Best Poisson": (r"$\lambda = \lambda_{stim}(t, m) = \left(A e^{-t/\tau} e^{\alpha_{peak} m} + B e^{\alpha_{baseline} m}\right)"
                     r"\left(1 + d(m)\,\frac{\sin(\omega t + \phi_1) + \sin(2\omega t + \phi_2)}{2}\right)$",
                     "t: time in trial, m: repetition, d: the ripple's depth"),
    "Poisson, fish and trial gains": (r"$\lambda = g_f\,h_{fm}\,\lambda_{stim}(t, m),\quad g_f \sim \Gamma(r, r),\ h_{fm} \sim \Gamma(a, a)$", ""),
    "Renewal": (r"$\lambda = \rho(\Delta t_b)\,\lambda_{stim}(t, m)\,\left(g_f h_{fm} + E(\Delta t_e)\right),\quad"
                r"\rho = 1 - e^{-(\Delta t_b/\tau_r)^k},\ E = A_{burst}\,\frac{\Delta t_e}{t_p}\,e^{1 - \Delta t_e/t_p}$",
                r"$\Delta t_b$, $\Delta t_e$: time since the last bout, the last J-turn"),
}
# one row each; 5: Peak_Baseline_Ripple, 13: it with fish and trial gains, 15: those gains on a renewal
FORMULA_SIZE, NOTE_SIZE = 13, 10  # a row's formula, and the line under it naming its symbols
N_SHOWN = 2  # first and last repetition (a right and a left trial each)
REPETITION_COLORS = plt.get_cmap("YlOrBr")  # light to dark: first to last repetition (blue is the other panels' data)
TIME_SHOWN_S = 10.0  # the rate panels' time axis: the start of the trial
REBIN = 2  # dataset bins per bin of the trial rates (0.05 s -> 0.1 s)
GOF_REPLICATES = 100  # as the fit run's dashboards
PREY_ARC_DEG = (20, 90)  # the prey's sweep, from and to (PREY_STIM_FREQ: its speed over twice its span)
PEAK_WINDOW = 0.05  # of a sweep, on each side of a peak: the stretch of the prey's path marked around it
PEAK_LW = 2.0  # the marked stretches, on the curve and on the y axis
OUTWARD, BACK = "#7b4fb3", "#1baf7a"  # the prey's direction there (not blue: the data's, nor orange: the repetitions')
STIMULUS_HEIGHT = 0.35  # the stimulus row's height, in rung rows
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


def plot_counts(gof: dict, ax: plt.Axes) -> None:
    """
    Events per trial up to the data's 99th percentile, as the inter-event panel: the replicates' 95% band and median
    (grey, dashed) and the data (blue), on a square-root scale that keeps the tail readable.
    """
    observed = gof["observed"]["stream_counts"]
    k_max = int(np.percentile(observed, 99))
    share = lambda counts: np.bincount(counts[counts <= k_max], minlength=k_max + 1) / len(counts)
    lower, median, upper = np.percentile([share(rep["stream_counts"]) for rep in gof["replicates"]], [2.5, 50, 97.5], axis=0)
    edges = np.arange(k_max + 2) - 0.5
    ax.fill_between(edges, np.append(lower, lower[-1]), np.append(upper, upper[-1]), step="post", color=BAND, alpha=0.35, lw=0, label="Bootstrap 95% band")
    ax.stairs(median, edges, color=INK, lw=1, ls="--", label="Bootstrap median")
    ax.stairs(share(observed), edges, color=OBSERVED, lw=2, label="Observed")
    ax.set_yscale("function", functions=(np.sqrt, np.square))
    ax.set(xlim=(edges[0], edges[-1]), ylim=(0, None), xlabel="Events in trial", ylabel="Fraction of trials")
    ax.legend(loc="upper right", fontsize=8, frameon=False)


def plot_stimulus(ax: plt.Axes) -> None:
    """The prey's azimuth over the rate panels' time (ZebVR's cosine sweep, from trial start)."""
    t = np.linspace(0, TIME_SHOWN_S, 2000)
    ax.plot(t, prey_azimuth(t), color=INK, lw=1.2)
    ax.set(ylabel="Prey\nazimuth (°)", yticks=np.arange(PREY_ARC_DEG[0], PREY_ARC_DEG[1] + 1, 10))
    ax.tick_params(axis="y", labelsize=8)
    ax.set_title("Prey stimulus, and the rate (right and left averaged)", fontsize=11)
    style(ax)
    ax.tick_params(labelbottom=False)


def wave_peaks(phi1: float, phi2: float) -> np.ndarray:
    """
    The maxima over a sweep (theta = w t in [0, 2 pi)) of sin(theta + phi1) + sin(2 theta + phi2), highest first: where
    its derivative cos(theta + phi1) + 2 cos(2 theta + phi2) vanishes, the roots z = e^(i theta) on the unit circle of
    2 e^(i phi2) z^4 + e^(i phi1) z^3 + e^(-i phi1) z + 2 e^(-i phi2), with a negative second derivative.
    """
    a, b = np.exp(1j * phi1), np.exp(1j * phi2)
    z = np.roots([2 * b, a, 0, np.conj(a), 2 * np.conj(b)])
    theta = np.angle(z[np.abs(np.abs(z) - 1) < 1e-6]) % (2 * np.pi)
    theta = theta[-np.sin(theta + phi1) - 4 * np.sin(2 * theta + phi2) < 0]
    return theta[np.argsort(-(np.sin(theta + phi1) + np.sin(2 * theta + phi2)))]


def prey_azimuth(t: np.ndarray) -> np.ndarray:
    """ZebVR's cosine sweep from the arc's start, from trial start."""
    start, stop = PREY_ARC_DEG
    return start + (stop - start) * (1 - np.cos(2 * np.pi * PREY_STIM_FREQ * t)) / 2


def mark_peak_windows(ax: plt.Axes, peaks: np.ndarray) -> None:
    """
    On the azimuth curve, PEAK_WINDOW of a sweep on each side of every peak, coloured by the prey's direction (out
    towards the arc's stop, or back), and the azimuths they cover as bars of the same colours on the y axis.
    """
    period = 1 / PREY_STIM_FREQ
    half = PEAK_WINDOW * period
    on_y = ax.get_yaxis_transform()
    for peak in peaks:
        offsets = np.linspace(-half, half, 200)
        t = peak / (2 * np.pi) * period + offsets
        outward = np.sin(2 * np.pi * PREY_STIM_FREQ * t) > 0
        for direction, color in ((True, OUTWARD), (False, BACK)):
            if not (outward == direction).any():
                continue
            covered = prey_azimuth(t[outward == direction])
            ax.plot([0, 0], [covered.min(), covered.max()], color=color, lw=PEAK_LW, transform=on_y, clip_on=False, solid_capstyle="butt", zorder=4)
            for cycle in np.arange(0, TIME_SHOWN_S + period, period):
                shown = np.where(outward == direction, prey_azimuth(t + cycle), np.nan)
                ax.plot(t + cycle, shown, color=color, lw=PEAK_LW, solid_capstyle="butt", zorder=3)


def mark_peaks(model: PointProcess, axes: list) -> None:
    """
    Faint vertical lines at the peaks of the model's stimulus-locked wave, (sin(wt + phi1) + sin(2wt + phi2)) / 2,
    unbroken from the top axes (the stimulus) to the bottom one, behind them all (their time axes shared, the figure
    laid out): its highest (solid) and, if it has one, its other peak per sweep (dotted).
    """
    omega = 2 * np.pi * PREY_STIM_FREQ
    peaks = wave_peaks(model.param_dict_["phi1"], model.param_dict_["phi2"])
    mark_peak_windows(axes[0], peaks)
    fig = axes[0].figure
    across = blended_transform_factory(axes[0].transData, fig.transFigure)
    bottom, top = axes[-1].get_position().y0, axes[0].get_position().y1
    for ax in axes:
        ax.patch.set_visible(False)
    for rank, peak in enumerate(peaks):
        for t in np.arange(peak, omega * TIME_SHOWN_S, 2 * np.pi) / omega:
            fig.add_artist(Line2D([t, t], [bottom, top], transform=across, color=INK, alpha=0.2, lw=0.8, ls="-" if rank == 0 else ":", zorder=0))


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

    fig = plt.figure(figsize=(24, 3.8 * (len(models) + STIMULUS_HEIGHT)), layout="constrained")
    grid = fig.add_gridspec(len(models) + 1, 5, width_ratios=[RATE_WIDTH, 1, 1, 1, 1], height_ratios=[STIMULUS_HEIGHT] + [1] * len(models))
    stimulus = [fig.add_subplot(grid[0, 0])]
    plot_stimulus(stimulus[0])
    rate_axes = []
    for row, (role, (model, _)) in enumerate(models.items()):
        folder = rung_folder(RUNGS[role], model)
        print(f"{role}: {folder} ({model.name})")
        store, n_boot, _ = replicate_copy(args.models / folder / "gof_replicates", model, dataset, scratch)
        gof = model.parametric_gof_bootstrap(dataset, n_boot=n_boot, store=store)
        axes = [fig.add_subplot(grid[row + 1, 0], sharex=stimulus[0])] + [fig.add_subplot(grid[row + 1, column]) for column in range(1, 4)]
        plot_repetitions(model, dataset, axes[0])
        rate_axes.append(axes[0])
        model.plot_panel_calibration(gof, axes[1])
        for band in [c for c in axes[1].collections if c.get_label().startswith("Pointwise")]:  # the simultaneous envelope only: the KS test's
            band.remove()
        axes[1].legend(loc="upper left", fontsize=8, frameon=False)
        plot_counts(gof, axes[2])
        model.plot_panel_post_event_gaps(gof, axes[3])
        axes[0].set_ylabel(f"{role}\n\nIpsilateral J-turn rate (Hz)", fontsize=11)
        formula, note = FORMULAS[role]
        above = dict(xycoords="axes fraction", textcoords="offset points", va="bottom")  # not titles: the three of an axes share one pad
        axes[0].annotate(note, (0, 1), xytext=(0, 6), fontsize=NOTE_SIZE, **above)
        axes[0].annotate(formula, (0, 1), xytext=(0, 6 + 1.8 * NOTE_SIZE * bool(note)), fontsize=FORMULA_SIZE, **above)
        axes[1].set(xlabel="Model CDF (uniform)", ylabel="Empirical CDF")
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
    plot_aic(pd.Series({role: model.aic for role, (model, _) in models.items()}), fig.add_subplot(grid[1:, 4]))
    fig.get_layout_engine().set(hspace=0.1)
    fig.align_ylabels(fig.axes)
    fig.canvas.draw()  # laid out: the rate panels' width (fixed by their aspect) given to the stimulus rows, the layout frozen
    fig.set_layout_engine("none")
    rate = rate_axes[0].get_position()
    for ax in stimulus:
        ax.set_position([rate.x0, ax.get_position().y0, rate.width, ax.get_position().height])
    best = min((model for model, _ in models.values() if "phi1" in model.param_names), key=lambda m: m.aic)
    mark_peaks(best, stimulus + rate_axes)
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams["svg.fonttype"] = "none"
    for suffix in ("svg", "png"):
        fig.savefig(args.output / f"{EXPERIMENT}_ladder_showcase.{suffix}", dpi=200)
    print(f"Saved {args.output / EXPERIMENT}_ladder_showcase.svg and .png")


if __name__ == "__main__":
    main()
