"""
Whether an experiment's stimulus changes how often fish swim or which bouts they do: the rate of every
bout, of the events (ipsi and contra, per category if several; unsided, per category) and of the other bouts
against time since onset, each over its baseline (the second half of the trial), and the share of each kind
among all bouts. If the total only dips while the ipsi share peaks, the ipsi bump is a change of bout type, not
extra bouts (marked_process). Shown over the first SHOWN_S s at BIN_S and over the whole trial at TRIAL_BIN_S,
for effects that build up. With sided events of several categories, a second table gives each category's
share of all bouts and its ipsi fraction, by window.

    python -m BehaviorScreen.screen.side_analysis.onset_bout_types phototaxis -d <data root> -o onset_bout_types.png
"""
import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from megabouts.utils import bouts_category_name_short

from BehaviorScreen.point_process.dataset import PointProcessDataset
from BehaviorScreen.point_process.sided_process import CONTRA, IPSI
from BehaviorScreen.screen.control_models.model_config import get_model_config
from BehaviorScreen.screen.side_analysis.expected_counts import control_dataset

BIN_S, SHOWN_S, TRIAL_BIN_S = 0.02, 3.0, 0.25
COLORS = {"all": "black", "ipsi": "tab:orange", "contra": "tab:blue", "other": "tab:gray"}
CATEGORIES = list(bouts_category_name_short)


def bout_times(dataset: PointProcessDataset) -> Dict[str, np.ndarray]:
    """Every bout in the trial window, by kind: all, the events (the selected ones of a dataset of every bout; ipsi and contra if they have sides, else by category), the other bouts."""
    within = lambda times: times[(times >= 0) & (times < dataset.duration_s)]
    selected = np.asarray(dataset.marks.get("selected", np.ones(len(dataset.event_times), bool)), bool)  # of every bout: the experiment's
    times, side, category = dataset.event_times[selected], dataset.marks["laterality"][selected], dataset.marks["category"][selected]
    sides = {"ipsi": IPSI, "contra": CONTRA}
    if np.isin(side, [IPSI, CONTRA]).all() and len(np.unique(category)) > 1:
        events = {f"{CATEGORIES[c]} {name}": within(times[(category == c) & (side == s)]) for c in np.unique(category) for name, s in sides.items()}
    elif np.isin(side, [IPSI, CONTRA]).all():
        events = {name: within(times[side == s]) for name, s in sides.items()}
    else:
        events = {CATEGORIES[c]: within(times[category == c]) for c in np.unique(category)}
    histories = np.concatenate([within(dataset.other_times(f, t)) for f, t, _ in dataset.iter_streams()])
    others = np.concatenate([histories, within(dataset.event_times[~selected])])
    return {"all": within(dataset.history.event_times), **events, "other": others}


def rates(times: Dict[str, np.ndarray], n_streams: int, edges: np.ndarray) -> pd.DataFrame:
    """Bouts per s and stream of each kind, in the bins of edges."""
    return pd.DataFrame({kind: np.histogram(t, edges)[0] / (n_streams * np.diff(edges)) for kind, t in times.items()},
                        index=edges[:-1])


def windows(duration_s: float) -> List[Tuple[float, float]]:
    """The table's windows: the onset at its finest, then up to the baseline (the trial's second half), then it."""
    half = duration_s / 2
    return [(a, b) for a, b in [(0.0, 0.1), (0.1, 0.2), (0.2, 0.4), (0.4, 1.0), (1.0, 2.0), (2.0, half)] if b <= half] + [(half, duration_s)]


def window_table(times: Dict[str, np.ndarray], n_streams: int, duration_s: float) -> pd.DataFrame:
    """Each kind's rate in windows over its baseline (the last), and its share of all bouts."""
    rows = {f"{a:g}-{b:g} s": rates(times, n_streams, np.array([a, b])).iloc[0] for a, b in windows(duration_s)}
    table = pd.DataFrame(rows).T
    return pd.concat({"rate (Hz)": table, "/ baseline": table / table.iloc[-1],
                      "share of all": table.drop(columns="all").div(table["all"], axis=0)}, axis=1).round(3)


def category_table(times: Dict[str, np.ndarray], n_streams: int, duration_s: float) -> pd.DataFrame:
    """Each category of sided events by window: its share of all bouts and the ipsi fraction among its bouts."""
    table = pd.DataFrame({f"{a:g}-{b:g} s": rates(times, n_streams, np.array([a, b])).iloc[0] for a, b in windows(duration_s)}).T
    categories = sorted({kind.rsplit(" ", 1)[0] for kind in times if kind.endswith(" ipsi")})
    both = {c: table[f"{c} ipsi"] + table[f"{c} contra"] for c in categories}
    return pd.concat({"share of all": pd.DataFrame({c: both[c] / table["all"] for c in categories}),
                      "ipsi fraction": pd.DataFrame({c: table[f"{c} ipsi"] / both[c] for c in categories})}, axis=1).round(3)


def plot(times: Dict[str, np.ndarray], n_streams: int, duration_s: float, title: str, out: Path) -> None:
    """Rate, rate over baseline and share of all bouts against time since onset: the first SHOWN_S s, the whole trial."""
    baseline = rates(times, n_streams, np.array([duration_s / 2, duration_s])).iloc[0]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.4))
    for row, (shown, step) in zip(axes, [(min(SHOWN_S, duration_s), BIN_S), (duration_s, TRIAL_BIN_S)]):
        binned = rates(times, n_streams, np.arange(0.0, shown + step / 2, step))
        share = binned.drop(columns="all").div(binned["all"], axis=0)
        categories = list(dict.fromkeys(kind.rsplit(" ", 1)[0] for kind in times))
        for kind in times:
            color = COLORS.get(kind, f"C{categories.index(kind.rsplit(' ', 1)[0]) + 1}")
            style = dict(color=color, label=kind, drawstyle="steps-post", ls="--" if kind.endswith(" contra") else "-")
            row[0].plot(binned.index, binned[kind], **style)
            row[1].plot(binned.index, binned[kind] / baseline[kind], **style)
            if kind != "all":
                row[2].plot(share.index, share[kind], **style)
                row[2].axhline(baseline[kind] / baseline["all"], color=color, ls=":", lw=1)
        row[1].axhline(1.0, color="black", ls=":", lw=1)
        for ax, name in zip(row, ["Rate (bouts / s / trial)", "Rate / baseline (2nd half of trial)", "Share of all bouts (dotted: baseline)"]):
            ax.set(title=f"{name}, {step * 1000:g} ms bins", xlabel="Time since onset (s)", xlim=(0, shown))
            ax.legend(frameon=False, fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out, dpi=200)


def main(experiment: str, data_root: Path, out: Path) -> None:
    dataset = control_dataset(data_root, get_model_config()[experiment])
    times = bout_times(dataset)
    n_streams = int(dataset.fish_trial_mask.sum())
    print(window_table(times, n_streams, dataset.duration_s).to_string())
    if any(kind.endswith(" ipsi") for kind in times):
        print("\nBy category of sided events:")
        print(category_table(times, n_streams, dataset.duration_s).to_string())
    plot(times, n_streams, dataset.duration_s, f"{experiment}: events {dataset.category_label}, the other bouts every other one", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiment", help="An experiment of model_config whose events are some of the bouts, e.g. phototaxis, omr_lateral, prey_capture, omr_forward.")
    parser.add_argument("-d", "--data-root", type=Path, required=True, help="Folder of bouts_all.csv, valid_trials_all.csv and qc_all.csv.")
    parser.add_argument("-o", "--out", type=Path, default=Path("onset_bout_types.png"))
    args = parser.parse_args()
    main(args.experiment, args.data_root, args.out)
