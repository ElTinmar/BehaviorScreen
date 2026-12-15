"""
Whether an experiment's stimulus changes how often fish swim or which bouts they do: the rate of every
bout, of the ipsi and contra events (its turns; or of each category of its events, unsided) and of the other bouts against time since onset, each over its
baseline (the second half of the trial), and the share of each kind among all bouts. If the total only dips
while the ipsi share peaks, the ipsi bump is a change of bout type, not extra bouts (marked_process). Shown
over the first SHOWN_S s at BIN_S and over the whole trial at TRIAL_BIN_S, for effects that build up.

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
    """Every bout in the trial window, by kind: all, the events (ipsi and contra if they have sides, else by category), the other bouts."""
    within = lambda times: times[(times >= 0) & (times < dataset.duration_s)]
    side, category = dataset.marks["laterality"], dataset.marks["category"]
    if np.isin(side, [IPSI, CONTRA]).all():
        events = {"ipsi": within(dataset.event_times[side == IPSI]), "contra": within(dataset.event_times[side == CONTRA])}
    else:
        events = {CATEGORIES[c]: within(dataset.event_times[category == c]) for c in np.unique(category)}
    others = np.concatenate([within(dataset.other_times(f, t)) for f, t, _ in dataset.iter_streams()])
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


def plot(times: Dict[str, np.ndarray], n_streams: int, duration_s: float, title: str, out: Path) -> None:
    """Rate, rate over baseline and share of all bouts against time since onset: the first SHOWN_S s, the whole trial."""
    baseline = rates(times, n_streams, np.array([duration_s / 2, duration_s])).iloc[0]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.4))
    for row, (shown, step) in zip(axes, [(min(SHOWN_S, duration_s), BIN_S), (duration_s, TRIAL_BIN_S)]):
        binned = rates(times, n_streams, np.arange(0.0, shown + step / 2, step))
        share = binned.drop(columns="all").div(binned["all"], axis=0)
        for kind, color in ((k, COLORS.get(k, f"C{i + 2}")) for i, k in enumerate(times)):
            row[0].plot(binned.index, binned[kind], color=color, label=kind, drawstyle="steps-post")
            row[1].plot(binned.index, binned[kind] / baseline[kind], color=color, label=kind, drawstyle="steps-post")
            if kind != "all":
                row[2].plot(share.index, share[kind], color=color, label=kind, drawstyle="steps-post")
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
    plot(times, n_streams, dataset.duration_s, f"{experiment}: events {dataset.category_label}, the other bouts every other one", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiment", help="An experiment of model_config whose events are some of the bouts, e.g. phototaxis, omr_lateral, prey_capture, omr_forward.")
    parser.add_argument("-d", "--data-root", type=Path, required=True, help="Folder of bouts_all.csv, valid_trials_all.csv and qc_all.csv.")
    parser.add_argument("-o", "--out", type=Path, default=Path("onset_bout_types.png"))
    args = parser.parse_args()
    main(args.experiment, args.data_root, args.out)
