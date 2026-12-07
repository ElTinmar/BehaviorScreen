"""
Trial-averaged bout and saccade frequencies from the classic heatmap tables of bout_heatmap and saccade_heatmap, rows:
category and side.
- One figure per stimulus, columns: time bins with the stimulus sides (L, R) side by side.
- One summary figure, columns: each stimulus's sides, averaged over its response window (WINDOWS_S), the stimuli in
  protocol order.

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
from BehaviorScreen.preprocessing.protocol import protocol

VMAX = {"bout": 0.3, "saccade": 0.2}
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
EPOCH_SIDES = {"left": "L", "right": "R", "clockwise": "↻", "counter-clockwise": "↺"}
WINDOWS_S = {  # the summary's averaging window (s) per stimulus, bins inside it, weighted by duration; others: all bins
    "prey": (0, 1.56),  # the first cycle
    "dark | bright": (0, 1),  # the first two bins
    "looming": (4.6, 5.3),  # the escape
    "bright -> dark": (0, 0.5),  # the O-bends: the first bin
}
CELL_IN = 0.23  # side of a heatmap cell (A0 poster: printed at this size, imported at 100%)
GAP_IN = 0.3  # between the bout and saccade heatmaps
BAR_ROWS = 7  # color bar height, in cells
plt.rcParams.update({"svg.fonttype": "none", "font.size": 14})
TITLE_PT = 20  # "bouts", "saccades"
plt.rcParams["image.cmap"] = "inferno"


def side_label(epoch: str) -> str:
    return EPOCH_SIDES.get(epoch.split()[-1], "")


def figure(columns: int) -> tuple[plt.Figure, list[plt.Axes]]:
    """Bout heatmap above the saccade one, square cells."""
    heights = [CELL_IN * len(BOUT_CLASSIC_ROWS), CELL_IN * len(classic_rows(saccade_kind()))]
    fig = plt.figure(figsize=(CELL_IN * columns, sum(heights) + GAP_IN))
    return fig, [fig.add_axes((0, (heights[1] + GAP_IN) / fig.get_figheight(), 1, heights[0] / fig.get_figheight())),
                 fig.add_axes((0, 0, 1, heights[1] / fig.get_figheight()))]


def panel(fig: plt.Figure, ax: plt.Axes, kind: EventKind, rows: list, values: np.ndarray, title: str) -> None:
    """The heatmap (NaN: white), its color bar and its row labels; the columns are labeled by the caller."""
    cmap = plt.get_cmap().with_extremes(bad="white")
    image = ax.imshow(values, aspect="auto", cmap=cmap, vmin=0, vmax=VMAX[kind.name], interpolation="none")
    height = min(BAR_ROWS, len(rows)) / len(rows)
    bar = fig.colorbar(image, cax=ax.inset_axes([1 + 0.6 / values.shape[1], 1 - height, 0.6 / values.shape[1], height]), extend="max")
    bar.set_label(f"{kind.name} frequency (s$^{{-1}}$)")
    bar.outline.set_visible(False)

    ax.set_yticks(range(len(rows)), [{"LEFT": "L", "RIGHT": "R"}.get(side, "") for _, side in rows], fontweight="bold")
    ax.tick_params(axis="y", length=0)
    categories = [category for category, _ in rows]
    for category in dict.fromkeys(categories):
        index = np.flatnonzero(np.array(categories, dtype=object) == category)
        ax.annotate(NAMES.get(category, str(category)), (0, index.mean()), xycoords=("axes fraction", "data"),
                    xytext=(-26, 0), textcoords="offset points", ha="right", va="center")
    ax.annotate(title, (0, 0.5), xycoords="axes fraction", xytext=(-200, 0), textcoords="offset points",
                rotation=90, ha="right", va="center", fontsize=TITLE_PT)
    ax.set_xticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def stimulus_figure(bouts: pd.DataFrame, saccades: pd.DataFrame) -> plt.Figure:
    kind = saccade_kind()
    pivots = [build_classic_matrix(k, table, rows, [table["stim_name"].iloc[0]])[0]
              for k, table, rows in ((BOUTS, bouts, BOUT_CLASSIC_ROWS), (kind, saccades, classic_rows(kind)))]
    fig, axes = figure(pivots[0].shape[1])
    panel(fig, axes[0], BOUTS, BOUT_CLASSIC_ROWS, pivots[0].to_numpy(float), "bouts")
    panel(fig, axes[1], kind, classic_rows(kind), pivots[1].to_numpy(float), "saccades")

    epochs, starts = (pivots[0].columns.get_level_values(level) for level in (0, 1))
    if epochs.nunique() > 1:
        for x, epoch in enumerate(epochs):
            axes[0].text(x, -0.7, side_label(epoch), ha="center", va="bottom", fontweight="bold")
    edges = [*np.unique(starts), bouts["time_bin_stop"].max()]
    axes[1].set_xticks(np.arange(len(edges)) * epochs.nunique() - 0.5, [f"{round(edge, 1):g}" for edge in edges],
                       rotation=0 if epochs.nunique() > 1 else 90)
    axes[1].set_xlabel("time (s)")
    axes[1].tick_params(axis="x", length=3)
    return fig


def window_average(kind: EventKind, rows: list, table: pd.DataFrame) -> pd.DataFrame:
    """Frequencies averaged over the stimulus's window (WINDOWS_S), weighted by bin duration, rows: rows, columns: epochs."""
    stimulus = table["stim_name"].iloc[0]
    pivot = build_classic_matrix(kind, table, rows, [stimulus])[0]
    low, high = WINDOWS_S.get(stimulus, (0, np.inf))
    stops = dict(zip(table["time_bin_start"], table["time_bin_stop"]))
    kept = [(epoch, start) for epoch, start in pivot.columns if start >= low - 1e-6 and stops[start] <= high + 1e-6]
    widths = pd.Series([stops[start] - start for _, start in kept], index=pd.MultiIndex.from_tuples(kept))
    return (pivot[kept] * widths).T.groupby(level=0).sum(min_count=1).T / widths.groupby(level=0).sum()


def summary_figure(bouts: pd.DataFrame, saccades: pd.DataFrame) -> plt.Figure:
    """Every stimulus's window average, in protocol order, one white column between stimuli."""
    first = {epoch.name: index for index, epoch in reversed(list(enumerate(protocol)))}
    stimuli = sorted(bouts["stim_name"].unique(), key=lambda s: min(first[e] for e in bouts.loc[bouts.stim_name == s, "epoch_name"].unique()))
    kind = saccade_kind()
    blocks = {k.name: [window_average(k, rows, table[table.stim_name == s]) for s in stimuli]
              for k, table, rows in ((BOUTS, bouts, BOUT_CLASSIC_ROWS), (kind, saccades, classic_rows(kind)))}
    gap = lambda block: np.full((block.shape[0], 1), np.nan)
    values = {k: np.hstack([part for block in parts for part in (gap(block), block.to_numpy(float))][1:]) for k, parts in blocks.items()}

    fig, axes = figure(values["bout"].shape[1])
    panel(fig, axes[0], BOUTS, BOUT_CLASSIC_ROWS, values["bout"], "bouts")
    panel(fig, axes[1], kind, classic_rows(kind), values["saccade"], "saccades")
    x = 0
    for stimulus, block in zip(stimuli, blocks["bout"]):
        for column, epoch in enumerate(block.columns):
            if block.shape[1] > 1:
                axes[0].text(x + column, -0.7, side_label(epoch), ha="center", va="bottom", fontweight="bold")
        axes[0].text(x + (block.shape[1] - 1) / 2, -2.2, stimulus, rotation=90, ha="center", va="bottom")
        x += block.shape[1] + 1
    return fig


def save(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")


def main(bouts_csv: Path, saccades_csv: Path, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    bouts, saccades = pd.read_csv(bouts_csv), pd.read_csv(saccades_csv)
    for stimulus in bouts["stim_name"].unique():
        name = stimulus.replace(" ", "_").replace("|", "").replace(">", "")
        save(stimulus_figure(bouts[bouts.stim_name == stimulus], saccades[saccades.stim_name == stimulus]), output / f"heatmap_{name}.svg")
    save(summary_figure(bouts, saccades), output / "heatmap_summary.svg")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:4]))
