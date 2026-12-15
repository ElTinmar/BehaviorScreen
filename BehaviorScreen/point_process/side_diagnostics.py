"""
Side calibration of a sided model: given an event at (t, trial), the model
gives the probability it is ipsi, lambda_ipsi / (lambda_ipsi + lambda_contra)
(the fish gain cancels; for escapes, the constant share set by D; with
fish side preferences, its average over them). The
observed ipsi fraction is compared with it by time, by trial and by fish;
the fish panels test whether the fish differ in side bias more than the
model allows (one D, or D with the fitted spread of side preferences), and
whether the fish's fractions are spread the way the model's are: their
sorted values against those of fish drawn from the model with the same
events (a side preference per fish, then each event's side).
A model of every bout and its type (marked_process) gets the same for the
share of bouts that are turns, and with a subtype, for the share of the bouts of the type that are of it;
one of every bout and sided types asked in order (typed_sides) for each of its questions, also by the phase of
the stimulus's oscillation.
"""
from typing import Dict, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from scipy.special import expit, logit

from .dataset import PointProcessDataset
from .point_process import PointProcess
from .gof import MIN_FISH_EVENTS
from .sided_process import CONTRA, IPSI, sided_base, type_name

N_FISH_DRAWS = 200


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


def _nodes(ev: Dict[str, np.ndarray], base: Optional[PointProcess], at_nodes: str) -> Tuple[np.ndarray, np.ndarray]:
    """The model's probabilities of ev's events across its fish effect and their weights: ev's own, base's at_nodes, or none."""
    if "nodes" in ev:
        return ev["nodes"]
    return getattr(base, at_nodes)(ev["time"], ev["trial"]) if hasattr(base, at_nodes) else (ev["p_ipsi"][:, None], np.ones(1))


def fish_count_variance(ev: Dict[str, np.ndarray], base: PointProcess, n_fish: int, at_nodes: str = "ipsi_at_nodes") -> np.ndarray:
    """
    Variance of each fish's ipsi count (or of ev's kind, at_nodes: the model's probabilities across
    its fish effect) under the model: binomial at each fish effect, plus the spread of the expected
    count across them.
    """
    q, w = _nodes(ev, base, at_nodes)
    per_fish = lambda x: np.stack([np.bincount(ev["fish"], column, minlength=n_fish) for column in x.T], axis=1)
    expected = per_fish(q)
    return per_fish(q * (1 - q)) @ w + expected**2 @ w - (expected @ w) ** 2


def fish_fraction_draws(
    ev: Dict[str, np.ndarray], base: PointProcess, n_fish: int, rng: np.random.Generator, at_nodes: str = "ipsi_at_nodes",
) -> Tuple[np.ndarray, np.ndarray]:
    """
    The sorted fractions of ev's kind of the fish with MIN_FISH_EVENTS events or more, and the same for N_FISH_DRAWS
    draws from the model given the fish's events (draws x fish): a fish effect u_f ~ N(0, s^2) on the log odds per
    fish (its centre and spread read off the model's quadrature nodes), then each event's kind.
    """
    q, w = _nodes(ev, base, at_nodes)
    log_odds = logit(np.clip(q, 1e-12, 1 - 1e-12))
    centre = log_odds @ (w / w.sum())
    spread = np.sqrt(((log_odds - centre[:, None]) ** 2) @ (w / w.sum()))
    n = np.bincount(ev["fish"], minlength=n_fish)
    kept = n >= MIN_FISH_EVENTS
    fraction = lambda hits: np.sort((np.bincount(ev["fish"], hits, minlength=n_fish) / np.maximum(n, 1))[kept])
    draws = [fraction(rng.random(len(centre)) < expit(centre + spread * rng.standard_normal(n_fish)[ev["fish"]])) for _ in range(N_FISH_DRAWS)]
    return fraction(ev["is_ipsi"]), np.array(draws)


def _plot_fish_qq(ax: plt.Axes, observed: np.ndarray, draws: np.ndarray, what: str) -> None:
    """Sorted observed fractions against the model's (median order statistics, 95% band); p of the largest gap among the draws'."""
    if not len(observed):
        ax.set_title(f"Per-fish {what} fractions: no fish with ≥ {MIN_FISH_EVENTS} events")
        return
    median = np.median(draws, axis=0)
    lower, upper = np.percentile(draws, [2.5, 97.5], axis=0)
    gap = lambda sorted_fractions: np.max(np.abs(sorted_fractions - median), axis=-1)
    p = (1 + np.sum(gap(draws) >= gap(observed))) / (len(draws) + 1)
    ax.fill_between(median, lower, upper, color="crimson", alpha=0.15, lw=0, label="model (95% band)")
    ax.plot([0, 1], [0, 1], color="crimson", ls="--", lw=1)
    ax.plot(median, observed, "o", color="black", ms=3, alpha=0.6, label="observed")
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel=f"model's {what} fraction (sorted fish)", ylabel=f"observed {what} fraction (sorted fish)")
    ax.set_title(f"Per-fish {what} fractions ({len(observed)} fish, ≥ {MIN_FISH_EVENTS} events): p = {p:.3g}")
    ax.legend(fontsize=8, frameon=False, loc="upper left")


def type_model(model: PointProcess) -> Optional[PointProcess]:
    """The outermost of model and the processes under it that gives each bout's probability of being of its type (marked_process), if any."""
    while not hasattr(model, "type_probability"):
        if not hasattr(model, "base_process"):
            return None
        model = model.base_process
    return model


def type_events(dataset: PointProcessDataset, model: PointProcess) -> Optional[Dict[str, np.ndarray]]:
    """side_events for every bout being of the type ("is_ipsi": is of it, "p_ipsi": its model probability); None for a model without bout types."""
    if (types := type_model(model)) is None:
        return None
    t, m = dataset.event_times, dataset.event_trials_idx
    return {"time": t, "trial": m, "fish": dataset.event_fish_idx,
            "is_ipsi": np.asarray(dataset.marks["selected"], float), "p_ipsi": types.type_probability(t, m)}


def subtype_events(dataset: PointProcessDataset, model: PointProcess) -> Optional[Dict[str, np.ndarray]]:
    """
    type_events for every bout of the type being of its subtype (marked_process), and its name; the probability
    averaged over fish with a fish effect on it (SubtypeFrailty); None for a model without one.
    """
    outer = model
    while not hasattr(model, "types"):
        if not hasattr(model, "base_process"):
            return None
        model = model.base_process
    if model.types.subtype is None:
        return None
    events = dataset.select(selected=1)
    t, m = events.event_times, events.event_trials_idx
    p = outer.subtype_probability(t, m) if hasattr(outer, "subtype_probability") else model.types.ipsi_probability(t, m)
    return {"time": t, "trial": m, "fish": events.event_fish_idx, "name": model.types.subtype,
            "is_ipsi": np.asarray(events.marks["subtype"], float), "p_ipsi": p}


def _plot_calibration(ax: plt.Axes, x: np.ndarray, ev: Dict[str, np.ndarray], groups: np.ndarray, xlabel: str, what: str = "ipsi") -> None:
    n, observed, expected, var = _binned(groups, len(x), ev)
    shown = n > 0
    n, observed, expected, sd = n[shown], observed[shown], expected[shown], np.sqrt(var[shown])
    x = x[shown]
    ax.axhline(0.5, color="0.6", lw=0.8, ls=":", zorder=0)
    ax.fill_between(x, (expected - 1.96 * sd) / n, (expected + 1.96 * sd) / n, color="crimson", alpha=0.15, lw=0)
    ax.plot(x, expected / n, color="crimson", ls="--", lw=1.3, label="model (95% band)")
    ax.plot(x, observed / n, "o", color="black", ms=3.5, label="observed")
    ax.set(xlabel=xlabel, ylabel=f"{what} fraction", ylim=(0, 1))
    ax.legend(fontsize=8, frameon=False)


def plot_time_and_trial_calibration(
    ax_time: plt.Axes, ax_trial: plt.Axes, dataset: PointProcessDataset, model: PointProcess, n_time_bins: int = 30,
    ev: Optional[Dict[str, np.ndarray]] = None, what: str = "ipsi",
) -> Dict[str, np.ndarray]:
    """The observed ipsi fraction (of ev's kind: side_events by default) against the model's, by time in trial and by trial; the events used."""
    ev = side_events(dataset, model) if ev is None else ev
    edges = np.linspace(0, dataset.duration_s, n_time_bins + 1)
    _plot_calibration(ax_time, (edges[:-1] + edges[1:]) / 2, ev,
                      np.clip(np.digitize(ev["time"], edges) - 1, 0, n_time_bins - 1), "Time in trial (s)", what)
    label = "Side" if what == "ipsi" else what[:1].upper() + what[1:]
    ax_time.set(title=f"{label} calibration by time", xlim=(0, dataset.duration_s))
    _plot_calibration(ax_trial, np.arange(dataset.num_trials), ev, ev["trial"], "Trial", what)
    ax_trial.set(title=f"{label} calibration by trial", xlim=(-0.5, dataset.num_trials - 0.5), ylabel="")  # beside ax_time: same y
    return ev


def _plot_fish(ax: plt.Axes, ev: Dict[str, np.ndarray], var: np.ndarray, n_fish: int, what: str) -> None:
    """Each fish's observed count of ev's kind against the model's, in SDs: whether fish differ more than the model allows."""
    n, observed, expected, _ = _binned(ev["fish"], n_fish, ev)
    shown = var > 0
    z = (observed[shown] - expected[shown]) / np.sqrt(var[shown])
    chi2 = float(np.sum(z**2))
    df = max(int(shown.sum()) - 1, 1)
    ax.semilogx(n[shown], z, "o", color="black", ms=3.5, alpha=0.6)
    for level in (-1.96, 0, 1.96):
        ax.axhline(level, color="crimson", ls="--" if level else "-", lw=1)
    ax.set(xlabel="events per fish", ylabel=f"(observed − expected {what}) / SD")
    ax.set_title(f"Per-fish {what} bias: dispersion {chi2 / df:.2f}, p = {stats.chi2.sf(chi2, df):.3g}")


def plot_side_diagnostics(dataset: PointProcessDataset, model: PointProcess, n_time_bins: int = 30) -> plt.Figure:
    """The side calibration of a sided model and, for a model of every bout and its type, that of the type."""
    sided, types, subtypes = sided_base(model) is not None, type_events(dataset, model), subtype_events(dataset, model)
    rows = int(sided) + int(types is not None) + int(subtypes is not None)
    fig, axes = plt.subplots(rows, 4, figsize=(21, 4.6 * rows), layout="constrained", squeeze=False)
    rng = np.random.default_rng(0)

    def fish_panels(row: np.ndarray, ev: Dict[str, np.ndarray], base: PointProcess, what: str, at_nodes: str = "ipsi_at_nodes") -> None:
        _plot_fish(row[2], ev, fish_count_variance(ev, base, dataset.num_fish, at_nodes), dataset.num_fish, what)
        _plot_fish_qq(row[3], *fish_fraction_draws(ev, base, dataset.num_fish, rng, at_nodes), what)

    if sided:
        ev = plot_time_and_trial_calibration(*axes[0, :2], dataset, model, n_time_bins)
        fish_panels(axes[0], ev, sided_base(model), "ipsi")
    if types is not None:
        name, row = type_name(model), axes[int(sided)]
        plot_time_and_trial_calibration(*row[:2], dataset, model, n_time_bins, types, name)
        fish_panels(row, types, type_model(model), name, "type_at_nodes")
    if subtypes is not None:
        plot_time_and_trial_calibration(*axes[-1, :2], dataset, model, n_time_bins, subtypes, f"{subtypes['name']} (of {type_name(model)})")
        fish_panels(axes[-1], subtypes, type_model(model), subtypes["name"], "subtype_at_nodes")
    question = "is each event's side"
    if types is not None:
        marks = [f"each bout's type ({type_name(model)} or not)"] + ["each one's side"] * sided + [f"each one's {subtypes['name']} or not"] * (subtypes is not None)
        question = f"is {', and '.join(marks)},"
    fig.suptitle(f"{model.name}: {question} as likely as the model says?", fontsize=11)
    return fig


def typed_sides_model(model: PointProcess) -> Optional[PointProcess]:
    """The process of model or under it whose bouts' marks are sided types asked in order (typed_sides), if any."""
    while not hasattr(model, "typed_sides"):
        if not hasattr(model, "base_process"):
            return None
        model = model.base_process
    return model


def typed_sides_events(dataset: PointProcessDataset, model: PointProcess) -> Dict[str, Dict[str, np.ndarray]]:
    """
    side_events for each question of model's sided types ("JT": J-turn or not, "JT_side": ipsi or not, ...),
    the probabilities averaged over the fish effect on it (TypedSidesFrailty), with their nodes.
    """
    base = typed_sides_model(model)
    types, marks = base.typed_sides, base.typed_sides.marks(dataset)
    z = types.log_odds(dataset.event_times, dataset.event_trials_idx, marks["lag"], base.params_)
    spread = {key: model.params_[model._effect_idx[name]] for name, keys in getattr(model, "effects", {}).items() for key in keys}
    nodes, weights = np.polynomial.hermite_e.hermegauss(15)
    out = {}
    for key, (asked, answer) in types.masks(marks["level"], marks["ipsi"]).items():
        q = expit(z[key][asked][:, None] + spread.get(key, 0.0) * nodes) if key in spread else expit(z[key][asked])[:, None]
        w = weights / weights.sum() if key in spread else np.ones(1)
        out[key] = {"time": dataset.event_times[asked], "trial": dataset.event_trials_idx[asked], "fish": dataset.event_fish_idx[asked],
                    "is_ipsi": answer[asked].astype(float), "p_ipsi": q @ w, "nodes": (q, w)}
    return out


def plot_typed_sides_diagnostics(dataset: PointProcessDataset, model: PointProcess, n_time_bins: int = 30, n_phase_bins: int = 12, settled_s: float = 2.0) -> plt.Figure:
    """
    Per question of the sided types, as plot_side_diagnostics, with the calibration by the phase of the stimulus's
    oscillation (bouts from settled_s on) between the trial and the fish panels.
    """
    events, frequency = typed_sides_events(dataset, model), typed_sides_model(model).typed_sides.frequency
    fig, axes = plt.subplots(len(events), 5, figsize=(26, 4.6 * len(events)), layout="constrained", squeeze=False)
    rng = np.random.default_rng(0)
    for row, (key, ev) in zip(axes, events.items()):
        what = "ipsi" if key.endswith("_side") else key
        label = f"{key.removesuffix('_side')} {what}" if what == "ipsi" else f"{key} (of the bouts of no earlier type)"
        plot_time_and_trial_calibration(row[0], row[1], dataset, model, n_time_bins, ev, what)
        row[0].set_title(f"{label}: by time")
        if frequency is not None:
            late = {k: v[ev["time"] >= settled_s] for k, v in ev.items() if k != "nodes"}
            phase = (late["time"] * frequency) % 1.0
            _plot_calibration(row[2], (np.arange(n_phase_bins) + 0.5) / n_phase_bins, late, np.minimum((phase * n_phase_bins).astype(int), n_phase_bins - 1),
                              f"phase of the stimulus cycle (from {settled_s:g} s)", what)
            row[2].set(title=f"{label}: by phase", xlim=(0, 1))
        else:
            row[2].axis("off")
        _plot_fish(row[3], ev, fish_count_variance(ev, None, dataset.num_fish, ""), dataset.num_fish, what)
        _plot_fish_qq(row[4], *fish_fraction_draws(ev, None, dataset.num_fish, rng, ""), what)
    fig.suptitle(f"{model.name}: is each bout's type, and each turn's side, as likely as the model says?", fontsize=11)
    return fig
