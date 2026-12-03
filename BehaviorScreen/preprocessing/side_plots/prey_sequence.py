"""
One-off figure helper: prey capture sequences (convergent saccade, J-turns, divergent saccade).

    python prey_sequence.py find <bouts.csv> <saccades.csv>                  # ranked candidates -> prey_sequences.csv
    python prey_sequence.py plot <screen root> <saccades.csv> <line> <condition> <fish> <start_s> <stop_s>

The tables are the merged ones (line, condition, file / fish columns); times are seconds from the first video frame.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from megabouts.utils import bouts_category_color, bouts_category_name, bouts_category_name_short

from BehaviorScreen.core import SACCADE_CLASS_COLORS, SACCADE_CLASS_NAMES
from BehaviorScreen.preprocessing.load import Directories, find_files
from BehaviorScreen.preprocessing.overlay import Tracks, load_tracks
from BehaviorScreen.preprocessing.recording import Recording
from BehaviorScreen.preprocessing.rig import SACCADE_NAMES

CONVERGENT = {c for c, name in SACCADE_CLASS_NAMES.items() if "onvergent" in name and not name.startswith("Miniature")}
DIVERGENT = {c for c, name in SACCADE_CLASS_NAMES.items() if name == "Divergent"}
J_TURN = bouts_category_name.index("J_turn")
PREY_EPOCH = r"prey capture (left|right)$"
MAX_SEQUENCE_S = 8.0
MARGIN_S = (0.5, 1.0)  # shown before the convergent and after the divergent saccade
EYE_COLORS = {"left": "#3c96f0", "right": "#f07846"}


def find(bouts_csv: Path, saccades_csv: Path) -> pd.DataFrame:
    """
    Each convergent saccade in a prey epoch followed within MAX_SEQUENCE_S by a divergent one with at least two J-turns
    between them; the purest (every bout a J-turn) and shortest first.
    """
    bouts, saccades = pd.read_csv(bouts_csv), pd.read_csv(saccades_csv)
    saccades = saccades.rename(columns={"fish": "file"}) if "file" not in saccades else saccades
    saccades = saccades[saccades.epoch_name.astype(str).str.match(PREY_EPOCH)]
    rows = []
    for (line, condition, fish), events in saccades.groupby(["line", "condition", "file"]):
        swims = bouts[bouts.file == fish].sort_values("time_start")
        onsets, clusters = events.onset_time_s.to_numpy(float), events.cluster.to_numpy(int)
        divergent = np.sort(onsets[np.isin(clusters, list(DIVERGENT))])
        for t0 in np.sort(onsets[np.isin(clusters, list(CONVERGENT))]):
            after = divergent[(divergent > t0) & (divergent < t0 + MAX_SEQUENCE_S)]
            if not len(after):
                continue
            between = swims[(swims.time_start > t0) & (swims.time_start < after[0])]
            n_j = int((between.category == J_TURN).sum())
            if n_j >= 2:
                rows.append({
                    "line": line, "condition": condition, "file": fish, "start_s": t0, "stop_s": after[0],
                    "duration_s": after[0] - t0, "j_turns": n_j, "bouts": len(between), "purity": n_j / len(between),
                    "mean_proba": between.proba.mean(), "sequence": " ".join(bouts_category_name_short[c] for c in between.category),
                })
    return pd.DataFrame(rows).sort_values(["purity", "j_turns", "duration_s"], ascending=[False, False, True], ignore_index=True)


def draw(tracks: Tracks, start: float, stop: float, title: str) -> plt.Figure:
    """The tail angle over the two eye angles, with megabouts' bouts (shaded, named) and the classified saccades (lines)."""
    first, last = np.searchsorted(tracks.time_s, [start, stop])
    window = slice(first, last)
    t = tracks.time_s[window] - start
    fig, (ax_tail, ax_eyes) = plt.subplots(2, 1, sharex=True, figsize=(7, 3.6), gridspec_kw={"height_ratios": [1, 1.2]})
    ax_tail.plot(t, tracks.tail_angle[window], color="black", lw=0.8)
    for b in tracks.bouts[(tracks.bouts.offset > first) & (tracks.bouts.onset < last)].itertuples():
        x0, x1 = tracks.time_s[b.onset] - start, tracks.time_s[min(b.offset, len(tracks.time_s) - 1)] - start
        ax_tail.axvspan(x0, x1, color=bouts_category_color[b.category], alpha=0.3, lw=0)
        ax_tail.text(x0, 1.02, bouts_category_name_short[b.category], color=bouts_category_color[b.category], fontsize=7,
                     transform=ax_tail.get_xaxis_transform(), va="bottom")
    for side, angle in tracks.eye_angle.items():
        ax_eyes.plot(t, np.where(tracks.eye_ok[side][window], angle[window], np.nan), color=EYE_COLORS[side], lw=0.9, label=f"{side} eye")
    for s in tracks.saccades[(tracks.saccades.onset_s >= start) & (tracks.saccades.onset_s <= stop)].itertuples():
        color = SACCADE_CLASS_COLORS.get(int(s.cluster), "grey")
        ax_eyes.axvline(s.onset_s - start, color=color, lw=1.2)
        ax_eyes.text(s.onset_s - start, 1.02, SACCADE_NAMES.get(int(s.cluster), str(s.cluster)), color=color, fontsize=7,
                     transform=ax_eyes.get_xaxis_transform(), va="bottom")
    ax_tail.set_ylabel("tail angle (°)", fontsize=8)
    ax_eyes.set_ylabel("eye angle (°)", fontsize=8)
    ax_eyes.set_xlabel("time (s)", fontsize=8)
    ax_eyes.legend(frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    ax_eyes.set_xlim(0, stop - start)
    for ax in (ax_tail, ax_eyes):
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=7)
    fig.suptitle(title, fontsize=8, y=1.0)
    fig.tight_layout()
    return fig


def plot(root: Path, saccades_csv: Path, line: str, condition: str, fish: str, start: float, stop: float) -> Path:
    folder = root / line / condition
    directories = Directories(folder, metadata="results", stimuli="results", tracking="results", full_tracking="lightning_pose",
                              eyes_tracking="lightning_pose", video="results", video_timestamp="results")
    files = [f for f in find_files(directories) if fish in f.metadata.stem]
    if len(files) != 1:
        raise FileNotFoundError(f"{len(files)} recordings match {fish!r} in {folder}")
    tracks = load_tracks(Recording(files[0]), pd.read_csv(saccades_csv))
    fig = draw(tracks, start - MARGIN_S[0], stop + MARGIN_S[1], f"{line} · {condition} · {fish} · {start:.1f}–{stop:.1f} s")
    output = Path(f"prey_sequence_{fish}_{start:.1f}s")
    for suffix in ("pdf", "png"):
        fig.savefig(output.with_suffix(f".{suffix}"), dpi=300, bbox_inches="tight")
    return output


if __name__ == "__main__":
    command, *args = sys.argv[1:]
    if command == "find":
        candidates = find(Path(args[0]), Path(args[1]))
        candidates.to_csv("prey_sequences.csv", index=False)
        print(candidates.head(20).to_string())
    else:
        root, saccades_csv, line, condition, fish, start, stop = args
        print(f"Saved {plot(Path(root), Path(saccades_csv), line, condition, fish, float(start), float(stop))}.pdf/.png")
