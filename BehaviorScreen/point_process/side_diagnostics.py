"""
Side calibration of a sided model: given an event at (t, trial), the model
gives the probability it is ipsi, lambda_ipsi / (lambda_ipsi + lambda_contra)
(the fish gain cancels; for escapes, the constant share set by D; with
fish side preferences, its average over them). The
observed ipsi fraction is compared with it by time, by trial and by fish;
the fish panel tests whether the fish differ in side bias more than the
model allows (one D, or D with the fitted spread of side preferences).
"""
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from .dataset import PointProcessDataset
from .point_process import PointProcess
from .sided_process import CONTRA, IPSI, sided_base


def side_events(dataset: PointProcessDataset, model: PointProcess) -> Dict[str, np.ndarray]:
    """Events the model gives a side to (first events for escapes, those with a side), their side and its model probability."""
    base = sided_base(model)
    events = (dataset.first_events() if base.is_survival else dataset).select(laterality=[IPSI, CONTRA])
    return {
        "time": events.event_times,
        "trial": events.event_trials_idx,
        "fish": events.event_fish_idx,
        "is_ipsi": (np.asarray(events.marks["laterality"]) == IPSI).astype(float),
        "p_ipsi": base.ipsi_probability(events.event_times, events.event_trials_idx),
    }


def _binned(groups: np.ndarray, n_groups: int, ev: Dict[str, np.ndarray]) -> Tuple[np.ndarray, ...]:
    """Per group: events, observed ipsi count, expected count and its variance under the model."""
    count = lambda w=None: np.bincount(groups, w, minlength=n_groups)
    p = ev["p_ipsi"]
    return count(), count(ev["is_ipsi"]), count(p), count(p * (1 - p))


def fish_count_variance(ev: Dict[str, np.ndarray], base: PointProcess, n_fish: int) -> np.ndarray:
    """
    Variance of each fish's ipsi count under the model: binomial at each fish side
    preference, plus the spread of the expected count across preferences.
    """
    q, w = base.ipsi_at_nodes(ev["time"], ev["trial"]) if hasattr(base, "ipsi_at_nodes") else (ev["p_ipsi"][:, None], np.ones(1))
    per_fish = lambda x: np.stack([np.bincount(ev["fish"], column, minlength=n_fish) for column in x.T], axis=1)
    expected = per_fish(q)
    return per_fish(q * (1 - q)) @ w + expected**2 @ w - (expected @ w) ** 2


def _plot_calibration(ax: plt.Axes, x: np.ndarray, ev: Dict[str, np.ndarray], groups: np.ndarray, xlabel: str) -> None:
    n, observed, expected, var = _binned(groups, len(x), ev)
    shown = n > 0
    n, observed, expected, sd = n[shown], observed[shown], expected[shown], np.sqrt(var[shown])
    x = x[shown]
    ax.axhline(0.5, color="0.6", lw=0.8, ls=":", zorder=0)
    ax.fill_between(x, (expected - 1.96 * sd) / n, (expected + 1.96 * sd) / n, color="crimson", alpha=0.15, lw=0)
    ax.plot(x, expected / n, color="crimson", ls="--", lw=1.3, label="model (95% band)")
    ax.plot(x, observed / n, "o", color="black", ms=3.5, label="observed")
    ax.set(xlabel=xlabel, ylabel="ipsi fraction", ylim=(0, 1))
    ax.legend(fontsize=8, frameon=False)


def plot_time_and_trial_calibration(
    ax_time: plt.Axes, ax_trial: plt.Axes, dataset: PointProcessDataset, model: PointProcess, n_time_bins: int = 30,
) -> Dict[str, np.ndarray]:
    """The observed ipsi fraction against the model's, by time in trial and by trial; the events used (side_events)."""
    ev = side_events(dataset, model)
    edges = np.linspace(0, dataset.duration_s, n_time_bins + 1)
    _plot_calibration(ax_time, (edges[:-1] + edges[1:]) / 2, ev,
                      np.clip(np.digitize(ev["time"], edges) - 1, 0, n_time_bins - 1), "Time in trial (s)")
    ax_time.set(title="Side calibration by time", xlim=(0, dataset.duration_s))
    _plot_calibration(ax_trial, np.arange(dataset.num_trials), ev, ev["trial"], "Trial")
    ax_trial.set(title="Side calibration by trial", xlim=(-0.5, dataset.num_trials - 0.5), ylabel="")  # beside ax_time: same y
    return ev


def plot_side_diagnostics(dataset: PointProcessDataset, model: PointProcess, n_time_bins: int = 30) -> plt.Figure:
    fig, (ax_t, ax_m, ax_f) = plt.subplots(1, 3, figsize=(16, 4.6), layout="constrained")
    ev = plot_time_and_trial_calibration(ax_t, ax_m, dataset, model, n_time_bins)

    n, observed, expected, _ = _binned(ev["fish"], dataset.num_fish, ev)
    var = fish_count_variance(ev, sided_base(model), dataset.num_fish)
    shown = var > 0
    z = (observed[shown] - expected[shown]) / np.sqrt(var[shown])
    chi2 = float(np.sum(z**2))
    df = max(int(shown.sum()) - 1, 1)
    ax_f.semilogx(n[shown], z, "o", color="black", ms=3.5, alpha=0.6)
    for level in (-1.96, 0, 1.96):
        ax_f.axhline(level, color="crimson", ls="--" if level else "-", lw=1)
    ax_f.set(xlabel="events per fish", ylabel="(observed − expected ipsi) / SD")
    ax_f.set_title(f"Per-fish side bias: dispersion {chi2 / df:.2f}, p = {stats.chi2.sf(chi2, df):.3g}")
    fig.suptitle(f"{model.name}: is each event's side as likely as the model says?", fontsize=11)
    return fig
