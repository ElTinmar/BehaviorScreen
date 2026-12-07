"""
Showcase of four rungs of the prey capture ladder (ipsilateral J-turns): the homogeneous Poisson rung, the harmonic Poisson
rung (stimulus-locked rate, no gains), it with fish and trial gains, and the renewal rung with those gains (RUNGS). One row per rung: its rate in the first and last repetitions against the
data, time rescaling, events per trial and gap after an event; on the right, their AICs.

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
from matplotlib.ticker import MaxNLocator
from matplotlib.transforms import blended_transform_factory, offset_copy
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
RUNGS = {"Homogeneous Poisson": 0, "Poisson harmonic": 5, "Poisson, fish and trial gains": 13, "Renewal": 15}
ROW_LABELS = {"Homogeneous Poisson": "Homogeneous", "Poisson harmonic": "Harmonic", "Poisson, fish and trial gains": "Gains",
              "Renewal": "Renewal"}  # short enough for a row at the poster's font size
FORMULAS = {  # each row's model, building on the one above, on one line (symbols explained in the caption)
    "Homogeneous Poisson": r"$\lambda = B$",
    "Poisson harmonic": r"$\lambda_{stim}(t, m) = \left(A e^{-t/\tau} e^{\alpha_{peak} m} + B e^{\alpha_{baseline} m}\right)"
                        r"\left(1 + d(m)\,\left(\sin(\omega t + \phi_1) + \sin(2\omega t + \phi_2)\right)/2\right)$",
    "Poisson, fish and trial gains": r"$\lambda = g_f\,h_{fm}\,\lambda_{stim}(t, m),\quad g_f \sim \Gamma(r, r),\ h_{fm} \sim \Gamma(a, a)$",
    "Renewal": r"$\lambda = \rho(\Delta t_b)\,\lambda_{stim}(t, m)\,\left(g_f h_{fm} + E(\Delta t_e)\right),\quad"
               r"\rho = 1 - e^{-(\Delta t_b/\tau_r)^k},\ E = A_{burst}\,(\Delta t_e/t_p)\,e^{1 - \Delta t_e/t_p}$",
}
FORMULA_PLACEHOLDER = r"$\lambda_{stim}(t)\,e^{\alpha}$"  # one formula line's height, reserved in the layout (the formulas run past the panel)
# one row each; 5: Peak_Baseline_Ripple, 13: it with fish and trial gains, 15: those gains on a renewal
N_SHOWN = 2  # first and last repetition (a right and a left trial each)
REPETITION_COLORS = plt.get_cmap("YlOrBr")  # light to dark: first to last repetition (blue is the other panels' data)
TIME_SHOWN_S = 10.0  # the rate panels' time axis: the start of the trial
RATE_MAX = 0.6  # the rate panels' y axis top (Hz), the same for every rung
REBIN = 2  # dataset bins per bin of the trial rates (0.05 s -> 0.1 s)
GOF_REPLICATES = 100  # as the fit run's dashboards
PREY_ARC_DEG = (20, 90)  # the prey's sweep, from and to (PREY_STIM_FREQ: its speed over twice its span)
PEAK_WINDOW = 0.05  # of a sweep, on each side of a peak: the stretch of the prey's path marked around it
PEAK_LW = 2.0  # the marked stretches, on the curve and on the y axis
OUTWARD, BACK = "#7b4fb3", "#1baf7a"  # the prey's direction there (not blue: the data's, nor orange: the repetitions')
STIMULUS_HEIGHT = 0.45  # the stimulus row's height, in rung rows
RATE_WIDTH = 2.6  # the rate panels' width, in heights (the other panels are square)
COLUMNS = ["", "Time rescaling (KS plot)", "Events per trial", "Inter-event intervals"]
FONTS = {"font.size": 16, "axes.titlesize": 16, "axes.labelsize": 16, "xtick.labelsize": 14, "ytick.labelsize": 14, "legend.fontsize": 14}  # printed (A0 poster, at 100%)
FIG_WIDTH, ROW_HEIGHT = 20.5, 2.6  # inches: about 525 x 310 mm printed for four rungs
SHORT_LABELS = {"Simultaneous 95% envelope": "95% envelope"}  # legends that must fit the strip above the first row
TITLE_PAD = 16  # points between the column titles and their panels
MAX_TICKS = 3  # per linear axis, so the larger tick labels do not crowd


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
        ax.plot(t, observed[repetition], color=color, lw=1.2, label=f"Trial {repetition + 1}")
        ax.plot(t, expected[repetition], color=color, lw=1.5, ls="--")
    ax.set(xlim=(0, TIME_SHOWN_S), ylim=(0, RATE_MAX))
    ax.set_xlabel("Time in trial (s)")
    ax.plot([], [], color=INK, lw=1.5, ls="--", label="Model")
    ax.legend(loc="upper right", bbox_to_anchor=(1, 1.12), frameon=False)


def style(ax: plt.Axes) -> None:
    """One style for every panel: no grid, no top and right spines, at most MAX_TICKS ticks per linear axis, FONTS."""
    ax.grid(False)
    ax.spines[["top", "right"]].set_visible(False)
    for axis, scale in ((ax.xaxis, ax.get_xscale()), (ax.yaxis, ax.get_yscale())):
        if scale == "linear" and len(axis.get_majorticklocs()) > MAX_TICKS + 1:
            axis.set_major_locator(MaxNLocator(MAX_TICKS))
    if ax.get_legend():
        plt.setp(ax.get_legend().get_texts(), fontsize=FONTS["legend.fontsize"])


def plot_counts(gof: dict, ax: plt.Axes) -> None:
    """
    Events per trial up to the data's 99th percentile, as the inter-event panel: the replicates' 95% band and median
    (grey, dashed) and the data (blue).
    """
    observed = gof["observed"]["stream_counts"]
    k_max = int(np.percentile(observed, 99))
    share = lambda counts: np.bincount(counts[counts <= k_max], minlength=k_max + 1) / len(counts)
    lower, median, upper = np.percentile([share(rep["stream_counts"]) for rep in gof["replicates"]], [2.5, 50, 97.5], axis=0)
    edges = np.arange(k_max + 2) - 0.5
    ax.fill_between(edges, np.append(lower, lower[-1]), np.append(upper, upper[-1]), step="post", color=BAND, alpha=0.35, lw=0, label="Bootstrap 95% band")
    ax.stairs(median, edges, color=INK, lw=1, ls="--", label="Bootstrap median")
    ax.stairs(share(observed), edges, color=OBSERVED, lw=2, label="Observed")
    ax.set(xlim=(edges[0], edges[-1]), ylim=(0, None), xlabel="Events in trial", ylabel="Trials (share)")
    ax.legend(loc="upper right", frameon=False)


def plot_gaps(gof: dict, ax: plt.Axes) -> None:
    """
    The time from one event to the next within a trial: the fraction of intervals per bin (bins equally wide in log time),
    as the events panel: the replicates' 95% band and median (grey, dashed) and the data (blue).
    """
    edges = gof["gap_edges"]
    share = lambda counts: counts / max(counts.sum(), 1)
    lower, median, upper = np.percentile([share(rep["gap_counts"]) for rep in gof["replicates"]], [2.5, 50, 97.5], axis=0)
    ax.fill_between(edges, np.append(lower, lower[-1]), np.append(upper, upper[-1]), step="post", color=BAND, alpha=0.35, lw=0, label="Bootstrap 95% band")
    ax.stairs(median, edges, color=INK, lw=1, ls="--", label="Bootstrap median")
    ax.stairs(share(gof["observed"]["gap_counts"]), edges, color=OBSERVED, lw=2, label="Observed")
    ax.set(xscale="log", xlim=(edges[0], edges[-1]), ylim=(0, None), xlabel="Inter-event interval (s)", ylabel="Probability")
    ax.legend(loc="upper left", frameon=False)


def plot_stimulus(ax: plt.Axes) -> None:
    """The prey's azimuth over the rate panels' time (ZebVR's cosine sweep, from trial start)."""
    t = np.linspace(0, TIME_SHOWN_S, 2000)
    ax.plot(t, prey_azimuth(t), color=INK, lw=1.2)
    ax.set(ylabel="Azimuth\n(°)", yticks=np.arange(PREY_ARC_DEG[0], PREY_ARC_DEG[1] + 1, 20))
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
    On the azimuth curve, PEAK_WINDOW of a sweep on each side of every peak, colored by the prey's direction (out
    towards the arc's stop, or back), and the azimuths they cover as bars of the same colors on the y axis.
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


def spread_columns(columns: list, aic: plt.Axes) -> None:
    """
    The middle columns moved (layout frozen) so the gaps between all five columns, y labels included, are equal; the AIC
    panel as high as the rows' panels together.
    """
    fig = aic.figure
    renderer = fig.canvas.get_renderer()
    left = lambda column: min(ax.yaxis.get_tightbbox(renderer).transformed(fig.transFigure.inverted()).x0 for ax in column)
    right = lambda column: max(ax.get_position().x1 for ax in column)
    widths = [right(column) - left(column) for column in columns[1:]]
    gap = (aic.get_position().x0 - right(columns[0]) - sum(widths)) / len(columns)
    x = right(columns[0]) + gap
    for column, width in zip(columns[1:], widths):
        shift = x - left(column)
        for ax in column:
            box = ax.get_position()
            ax.set_position([box.x0 + shift, box.y0, box.width, box.height])
        x += width + gap
    top, bottom = columns[0][0].get_position().y1, columns[0][-1].get_position().y0
    box = aic.get_position()
    aic.set_position([box.x0, bottom, box.width, top - bottom])


def legends_above(row: list) -> None:
    """The first row's legends but the rate's (kept in its panel) in the empty strip above it (layout frozen), above their titles."""
    for ax in row[1:]:
        handles, labels = ax.get_legend_handles_labels()
        ax.legend(handles, [SHORT_LABELS.get(label, label) for label in labels], loc="lower center", bbox_to_anchor=(0.5, 1),
                  bbox_transform=offset_copy(ax.transAxes, ax.figure, y=TITLE_PAD + 1.6 * FONTS["axes.titlesize"], units="points"), frameon=False)


def plot_aic(aic: pd.Series, ax: plt.Axes) -> None:
    """How much each rung lowers the AIC of the homogeneous rung, one bar per row of the figure."""
    gain = aic["Homogeneous Poisson"] - aic
    y = np.arange(len(gain))[::-1]
    ax.barh(y, gain, color=INK, height=0.4)
    for row, value in zip(y, gain):
        ax.text(value, row, f" {value:,.0f}", va="center")
    ax.set_yticks([])
    ax.set(xlim=(min(0, gain.min()), 1.25 * gain.max()), ylim=(-0.5, len(gain) - 0.5))  # a bar level with each row
    ax.set_title(r"$\mathrm{AIC} = 2k - 2 \ln L$", pad=TITLE_PAD)
    ax.set_xlabel("AIC reduction")
    style(ax)
    ax.xaxis.set_major_locator(MaxNLocator(2))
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

    plt.rcParams.update(FONTS)
    fig = plt.figure(figsize=(FIG_WIDTH, ROW_HEIGHT * (len(models) + STIMULUS_HEIGHT)), layout="constrained")
    grid = fig.add_gridspec(len(models) + 1, 5, width_ratios=[RATE_WIDTH, 1, 1, 1, 1], height_ratios=[STIMULUS_HEIGHT] + [1] * len(models))
    stimulus = [fig.add_subplot(grid[0, 0])]
    plot_stimulus(stimulus[0])
    columns = [[] for _ in range(4)]
    for row, (role, (model, _)) in enumerate(models.items()):
        folder = rung_folder(RUNGS[role], model)
        print(f"{role}: {folder} ({model.name})")
        store, n_boot, _ = replicate_copy(args.models / folder / "gof_replicates", model, dataset, scratch)
        gof = model.parametric_gof_bootstrap(dataset, n_boot=n_boot, store=store)
        axes = [fig.add_subplot(grid[row + 1, 0], sharex=stimulus[0])] + [fig.add_subplot(grid[row + 1, column]) for column in range(1, 4)]
        plot_repetitions(model, dataset, axes[0])
        model.plot_panel_calibration(gof, axes[1])
        for band in [c for c in axes[1].collections if c.get_label().startswith("Pointwise")]:  # the simultaneous envelope only: the KS test's
            band.remove()
        axes[1].legend(loc="upper left", frameon=False)
        plot_counts(gof, axes[2])
        plot_gaps(gof, axes[3])
        axes[0].set_ylabel(f"{ROW_LABELS[role]}\n\nJ-turn rate (Hz)")
        axes[0].set_title(FORMULA_PLACEHOLDER, loc="left", pad=14, fontsize=FONTS["xtick.labelsize"], alpha=0)
        axes[1].set(xlabel="Theoretical CDF (uniform)", ylabel="Empirical CDF")
        for column, ax in enumerate(axes):  # one style; column titles, legends and x labels once
            columns[column].append(ax)
            style(ax)
            ax.set_box_aspect(1 / RATE_WIDTH if column == 0 else 1)  # every panel as high as the square ones
            ax.set_title(COLUMNS[column] if row == 0 and column else "", pad=TITLE_PAD)
            if row and ax.get_legend():
                ax.get_legend().remove()
            if row < len(models) - 1:
                ax.set_xlabel("")
    shutil.rmtree(scratch)
    aic = fig.add_subplot(grid[1:, 4])
    plot_aic(pd.Series({role: model.aic for role, (model, _) in models.items()}), aic)
    fig.get_layout_engine().set(hspace=0, h_pad=0.01)
    fig.align_ylabels(fig.axes)
    fig.canvas.draw()  # laid out: the rate panels' width (fixed by their aspect) given to the stimulus rows, the layout frozen
    fig.set_layout_engine("none")
    spread_columns(columns, aic)
    rate_axes = columns[0]
    for ax, role in zip(rate_axes, models):  # laid out: the formulas may run past their panels
        ax.set_title(FORMULAS[role], loc="left", pad=14, fontsize=FONTS["xtick.labelsize"], alpha=1)
    rate = rate_axes[0].get_position()
    for ax in stimulus:
        ax.set_position([rate.x0, ax.get_position().y0, rate.width, ax.get_position().height])
    best = min((model for model, _ in models.values() if "phi1" in model.param_names), key=lambda m: m.aic)
    mark_peaks(best, stimulus + rate_axes)
    legends_above([column[0] for column in columns])
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams["svg.fonttype"] = "none"
    for suffix in ("svg", "png"):
        fig.savefig(args.output / f"{EXPERIMENT}_ladder_showcase.{suffix}", dpi=200, bbox_inches="tight", pad_inches=0.15)
    print(f"Saved {args.output / EXPERIMENT}_ladder_showcase.svg and .png")


if __name__ == "__main__":
    main()
