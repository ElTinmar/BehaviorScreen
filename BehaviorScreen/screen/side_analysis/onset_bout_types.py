"""
Whether the onset of a phototaxis trial changes how often fish swim or which bouts they do: the rate of every
bout, of ipsi and contra turns (the events) and of the other bouts against time since onset, each over its
baseline (5 s to the end), and the share of each kind among all bouts. If the total only dips while the ipsi
share peaks, the ipsi bump is a change of bout type, not extra bouts.

    python -m BehaviorScreen.screen.side_analysis.onset_bout_types -d <data root> -o onset_bout_types.png
"""
import argparse
from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from BehaviorScreen.point_process.dataset import PointProcessDataset
from BehaviorScreen.point_process.sided_process import CONTRA, IPSI
from BehaviorScreen.screen.control_models.model_config import get_model_config
from BehaviorScreen.screen.side_analysis.expected_counts import control_dataset

BIN_S, SHOWN_S, BASELINE_S = 0.02, 3.0, 5.0
WINDOWS = [(0.0, 0.1), (0.1, 0.2), (0.2, 0.4), (0.4, 1.0), (1.0, 2.0), (BASELINE_S, None)]
COLORS = {"all": "black", "ipsi": "tab:orange", "contra": "tab:blue", "other": "tab:gray"}


def bout_times(dataset: PointProcessDataset) -> Dict[str, np.ndarray]:
    """Every bout in the trial window, by kind: all, ipsi and contra turns, the other bouts."""
    within = lambda times: times[(times >= 0) & (times < dataset.duration_s)]
    side = dataset.marks["laterality"]
    return {
        "all": within(dataset.history.event_times),
        "ipsi": within(dataset.event_times[side == IPSI]),
        "contra": within(dataset.event_times[side == CONTRA]),
        "other": np.concatenate([within(dataset.other_times(f, t)) for f, t, _ in dataset.iter_streams()]),
    }


def rates(times: Dict[str, np.ndarray], n_streams: int, edges: np.ndarray) -> pd.DataFrame:
    """Bouts per s and stream of each kind, in the bins of edges."""
    return pd.DataFrame({kind: np.histogram(t, edges)[0] / (n_streams * np.diff(edges)) for kind, t in times.items()},
                        index=edges[:-1])


def window_table(times: Dict[str, np.ndarray], n_streams: int, duration_s: float) -> pd.DataFrame:
    """Each kind's rate in WINDOWS over its baseline, and its share of all bouts."""
    edges = lambda start, stop: np.array([start, duration_s if stop is None else stop])
    rows = {f"{a}-{'end' if b is None else b} s": rates(times, n_streams, edges(a, b)).iloc[0] for a, b in WINDOWS}
    table = pd.DataFrame(rows).T
    baseline = table.iloc[-1]
    return pd.concat({"rate (Hz)": table, "/ baseline": table / baseline,
                      "share of all": table.drop(columns="all").div(table["all"], axis=0)}, axis=1).round(3)


def plot(times: Dict[str, np.ndarray], n_streams: int, duration_s: float, out: Path) -> None:
    """Rate, rate over baseline and share of all bouts against time since onset."""
    binned = rates(times, n_streams, np.arange(0.0, SHOWN_S + BIN_S / 2, BIN_S))
    baseline = rates(times, n_streams, np.array([BASELINE_S, duration_s])).iloc[0]
    share = binned.drop(columns="all").div(binned["all"], axis=0)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharex=True)
    for kind, color in COLORS.items():
        axes[0].plot(binned.index, binned[kind], color=color, label=kind, drawstyle="steps-post")
        axes[1].plot(binned.index, binned[kind] / baseline[kind], color=color, label=kind, drawstyle="steps-post")
        if kind != "all":
            axes[2].plot(share.index, share[kind], color=color, label=kind, drawstyle="steps-post")
            axes[2].axhline(baseline[kind] / baseline["all"], color=color, ls=":", lw=1)
    axes[1].axhline(1.0, color="black", ls=":", lw=1)
    for ax, title in zip(axes, ["Rate (bouts / s / trial)", f"Rate / baseline ({BASELINE_S:g} s to end)", "Share of all bouts (dotted: baseline)"]):
        ax.set(title=title, xlabel="Time since onset (s)", xlim=(0, SHOWN_S))
        ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=200)


def main(data_root: Path, out: Path) -> None:
    dataset = control_dataset(data_root, get_model_config()["phototaxis"])
    times = bout_times(dataset)
    n_streams = int(dataset.fish_trial_mask.sum())
    print(window_table(times, n_streams, dataset.duration_s).to_string())
    plot(times, n_streams, dataset.duration_s, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-d", "--data-root", type=Path, required=True, help="Folder of bouts_all.csv, valid_trials_all.csv and qc_all.csv.")
    parser.add_argument("-o", "--out", type=Path, default=Path("onset_bout_types.png"))
    args = parser.parse_args()
    main(args.data_root, args.out)
