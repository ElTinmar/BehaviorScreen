"""
One figure per stimulus: trial-averaged bout and saccade frequencies, rows: category and side, columns: time bins with the
stimulus sides (L, R) side by side, from the classic heatmap tables of bout_heatmap and saccade_heatmap.

python stimulus_heatmaps.py <bout_frequency_avg_classic.csv> <saccade_frequency_avg_classic.csv> <output folder>
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from megabouts.utils import bouts_category_name, bouts_category_name_short

from BehaviorScreen.preprocessing.plots.bout_heatmap import BOUT_CLASSIC_ROWS, BOUTS
from BehaviorScreen.preprocessing.plots.classic_heatmap import build_classic_matrix
from BehaviorScreen.preprocessing.plots.event_rates import EventKind
from BehaviorScreen.preprocessing.plots.saccade_heatmap import classic_rows, saccade_kind

VMAX = {"bout": 0.3, "saccade": 0.15}
BOUT_NAMES = {  # megabouts name: name in the figure
    "approach_swim": "Approach Swim",
    "slow1": "Slow 1",
    "slow2": "Slow 2",
    "short_capture_swim": "Short Capture Swim",
    "long_capture_swim": "Long Capture Swim",
    "burst_swim": "Burst Swim",
    "J_turn": "J-Turn",
    "high_angle_turn": "High Angle Turn",
    "routine_turn": "Routine Turn",
    "spot_avoidance_turn": "Spot Avoidance Turn",
    "O_bend": "O-Bend",
    "long_latency_C_start": "Long Latency C-start",
    "short_latency_C_start": "Short Latency C-start",
}
SACCADE_NAMES = {1: "Conjugate", 3: "Mini Convergent", 4: "Convergent", 6: "Divergent", 7: "Biphasic Convergent"}
NAMES = {**{short: BOUT_NAMES[name] for short, name in zip(bouts_category_name_short, bouts_category_name)}, **SACCADE_NAMES}
EPOCH_SIDES = {"left": "L", "right": "R", "clockwise": "CW", "counter-clockwise": "CCW"}
CELL_IN = 0.2  # side of a heatmap cell
GAP_IN = 0.25  # between the bout and saccade heatmaps
BAR_ROWS = 7  # colour bar height, in cells
plt.rcParams.update({"svg.fonttype": "none", "font.size": 9})


def side_label(epoch: str) -> str:
    return EPOCH_SIDES.get(epoch.split()[-1], "")


def panel(fig: plt.Figure, ax: plt.Axes, kind: EventKind, rows: list, table: pd.DataFrame, title: str, top: bool) -> None:
    pivot, _, _, _ = build_classic_matrix(kind, table, rows, [table["stim_name"].iloc[0]])
    image = ax.imshow(pivot.to_numpy(float), aspect="auto", cmap="inferno", vmin=0, vmax=VMAX[kind.name], interpolation="none")
    height = min(BAR_ROWS, len(rows)) / len(rows)
    bar = fig.colorbar(image, cax=ax.inset_axes([1 + 0.6 / pivot.shape[1], 1 - height, 0.6 / pivot.shape[1], height]), extend="max")
    bar.set_label(f"{kind.name} frequency (s$^{{-1}}$)")
    bar.outline.set_visible(False)

    ax.set_yticks(range(len(rows)), [{"LEFT": "L", "RIGHT": "R"}.get(side, "") for _, side in rows], fontweight="bold")
    ax.tick_params(axis="y", length=0)
    categories = [category for category, _ in rows]
    for category in dict.fromkeys(categories):
        index = np.flatnonzero(np.array(categories, dtype=object) == category)
        ax.annotate(NAMES.get(category, str(category)), (0, index.mean()), xycoords=("axes fraction", "data"),
                    xytext=(-16, 0), textcoords="offset points", ha="right", va="center", fontsize=10)
    ax.annotate(title, (0, 0.5), xycoords="axes fraction", xytext=(-180, 0), textcoords="offset points",
                rotation=90, ha="right", va="center", fontsize=18)

    epochs, starts = (pivot.columns.get_level_values(level) for level in (0, 1))
    if top and epochs.nunique() > 1:
        for x, epoch in enumerate(epochs):
            ax.text(x, -0.7, side_label(epoch), ha="center", va="bottom", fontweight="bold")
    edges = [*np.unique(starts), table["time_bin_stop"].max()]
    labels = [f"{round(edge, 1):g}" for edge in edges]
    ax.set_xticks(np.arange(len(edges)) * epochs.nunique() - 0.5, [] if top else labels, rotation=0 if epochs.nunique() > 1 else 90)
    ax.set_xlabel("" if top else "time (s)")
    ax.tick_params(axis="x", length=3 * (not top))
    for spine in ax.spines.values():
        spine.set_visible(False)


def stimulus_figure(stimulus: str, bouts: pd.DataFrame, saccades: pd.DataFrame) -> plt.Figure:
    kind = saccade_kind()
    rows = [BOUT_CLASSIC_ROWS, classic_rows(kind)]
    columns = bouts[["epoch_name", "time_bin_start"]].drop_duplicates().shape[0]
    heights = [CELL_IN * len(r) for r in rows]
    fig = plt.figure(figsize=(CELL_IN * columns, sum(heights) + GAP_IN))
    axes = [fig.add_axes((0, (heights[1] + GAP_IN) / fig.get_figheight(), 1, heights[0] / fig.get_figheight())),
            fig.add_axes((0, 0, 1, heights[1] / fig.get_figheight()))]
    panel(fig, axes[0], BOUTS, rows[0], bouts, "bouts", True)
    panel(fig, axes[1], kind, rows[1], saccades, "saccades", False)
    return fig


def main(bouts_csv: Path, saccades_csv: Path, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    bouts, saccades = pd.read_csv(bouts_csv), pd.read_csv(saccades_csv)
    for stimulus in bouts["stim_name"].unique():
        fig = stimulus_figure(stimulus, bouts[bouts.stim_name == stimulus], saccades[saccades.stim_name == stimulus])
        path = output / f"heatmap_{stimulus.replace(' ', '_').replace('|', '').replace('>', '')}.svg"
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {path}")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:4]))
