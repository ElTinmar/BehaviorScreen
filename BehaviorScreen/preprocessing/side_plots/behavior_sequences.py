"""
One-off figure helper: prey capture sequences (convergent saccade, J-turns, divergent saccade), looming escapes,
pinwheel trials full of contralateral saccades (the optokinetic fast phases) or grating and phototaxis trials full of
ipsilateral turns (high-angle and routine), over their first WINDOW_S.

    python behavior_sequences.py <prey|looming|pinwheel|grating|phototaxis|all> <screen root> <bouts.csv> <saccades.csv> <output folder>   # tables relative to the root (or absolute)

finds the sequences in the tables and, for each stimulus side, measures the traces (noise and artifacts) of those in
the recordings holding the best ones (MAX_RECORDINGS, or more for MIN_MEASURED), writes them to
<stimulus>_<side>_sequences.csv and draws the cleanest N_SHOWN in one grid, <stimulus>_<side>_sequences.svg / .png.

Megabouts results are read from the .npz, or from the old .pkl (in memory, nothing written) where not yet converted.

The tables are the merged ones (line, condition, file / fish columns); times are seconds from the first video frame.
"""
import pickle
from functools import partial
import sys
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import ConnectionPatch, Rectangle
import pandas as pd
from megabouts.utils import bouts_category_color, bouts_category_name, bouts_category_name_short
from tqdm import tqdm

from BehaviorScreen.core import SACCADE_CLASS_COLORS, SACCADE_CLASS_NAMES, EventDirection, Laterality
from BehaviorScreen.preprocessing import overlay
from BehaviorScreen.preprocessing.load import Directories, find_files
from BehaviorScreen.preprocessing.megabout_results import MegaboutResults, load_megabout, megabout_path
from BehaviorScreen.preprocessing.overlay import Tracks, load_tracks
from BehaviorScreen.preprocessing.protocol import EPOCH_LATERALITY
from BehaviorScreen.preprocessing.recording import Recording
from BehaviorScreen.preprocessing.rig import SACCADE_NAMES

CONVERGENT = {c for c, name in SACCADE_CLASS_NAMES.items() if "onvergent" in name and not name.startswith("Miniature")}
DIVERGENT = {c for c, name in SACCADE_CLASS_NAMES.items() if name == "Divergent"}
J_TURN = bouts_category_name.index("J_turn")
ESCAPES = {bouts_category_name.index(name) for name in ("short_latency_C_start", "long_latency_C_start")}
TURNS = {bouts_category_name.index(name) for name in ("high_angle_turn", "routine_turn")}
PREY_EPOCH, LOOMING_EPOCH = r"prey capture (left|right)$", r"looming (left|right)$"
PINWHEEL_EPOCH, GRATING_EPOCH = r"pinwheel (clockwise|counter-clockwise)$", r"grating (left|right)$"
PHOTOTAXIS_EPOCH = r"phototaxis bright (left|right)$"
WINDOW_S = 10.0  # looming, pinwheel, grating and phototaxis: the first seconds of the trial shown (all but looming: also searched)
MIN_EVENTS = 3  # pinwheel: contralateral saccades, grating and phototaxis: ipsilateral turns, in the window
LINES = ["WT"]  # searched lines; None for all
SIDES = ["left"]  # stimulus sides drawn (the epoch name's last word); None for all
MAX_SEQUENCE_S = 8.0
MARGIN_S = (0.5, 1.0)  # shown before the stimulus onset and after the sequence (prey: the divergent saccade)
MAX_DIVERGENT_GAP_S = 0.5  # looming: a divergent saccade at most this long before or after the escape
MAX_ONSET_LAG_S = 3.0  # the convergent saccade at most this long after the prey stimulus onset
N_SHOWN, N_COLUMNS = 20, 4
MIN_PROBA = 0.5  # mean bout classification confidence
MAX_RECORDINGS = 5  # at least this many loaded to measure traces, about a minute each
MIN_MEASURED = 2 * N_SHOWN  # more recordings loaded until this many candidates are measured
MIN_EYES_TRACKED = 0.95  # share of the window's samples with both eyes above the saccade detection's likelihood
TAIL_JUMP_DEG, EYE_JUMP_DEG = 10.0, 7.5  # a frame-to-frame step this large outside a bout / saccade is an artifact
FONT_PT, LABEL_PT = 14, 16  # printed sizes on the A0 poster (a cell imported at 100%): names, ticks and titles; axis labels
CELL_IN = (9.4, 5.5)  # one sequence (tail over eyes), printed size
MARGINS_IN = {"left": 1.3, "right": 0.4, "top": 1.4, "bottom": 1.1}  # around its axes: the arrow and y labels; the eye names; the title, bout names and stimulus bar; the time axis
ROW_PT = 16  # height of a row of bout names (and width of a saccade name), in points
ARROW_PT = 70  # the left-right arrow, left of the y axes (and their labels), in points
BAR_GAP_PT = 12  # between the stimulus bar and the bout names above it, or the eye plot above it
SACCADE_S = 0.1  # around a saccade onset, eye steps are movement, not noise
EYE_COLORS = {"left": "#3c96f0", "right": "#f07846"}
SHORT_WORDS = {"Biphasic": "Bi.", "convergent": "Conv.", "Convergent": "Conv.", "Divergent": "Div.", "Conjugate": "Conj.", "Miniature": "Mini",
               "left": "L", "right": "R"}
TAIL_LIM_DEG, EYE_LIM_DEG = 100, 50  # y axes (±) of every panel; traces beyond are drawn past them


class Saved(tuple):
    """Any old pickled MegaboutResults: its values in their saved order (or, pickled as a class, in its __dict__)."""

    def __new__(cls, *values: object) -> "Saved":
        return tuple.__new__(cls, values)


class Unpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> type:
        return Saved if name == "MegaboutResults" else super().find_class(module, name)


def load_npz_or_pickle(rec: Recording) -> MegaboutResults | None:
    """load_megabout, or where there is only the old .pkl, its content read as in megabouts_pkl_to_npz.py."""
    pkl = megabout_path(rec).with_suffix(".pkl")
    if megabout_path(rec).exists() or not pkl.exists():
        return load_megabout(rec)
    with pkl.open("rb") as f:
        saved = Unpickler(f).load()
    saved = tuple(saved) or tuple(vars(saved).values())  # a NamedTuple's values, or a dataclass's state
    by_class = {type(value).__name__: value for value in saved}
    segments = by_class.get("SegmentationResult") or by_class["EthogramFullTracking"].segments
    timestamp = next(v for v in saved if isinstance(v, np.ndarray))
    result = MegaboutResults.from_megabouts(timestamp, by_class["TailBouts"], segments, by_class["TailPreprocessingResult"], by_class["TrajPreprocessingResult"])
    n = min(len(result.timestamp), len(rec.frame_time_ns))
    if not np.array_equal(np.asarray(result.timestamp[:n], dtype=np.int64), rec.frame_time_ns[:n]):
        print(f"[detect] {rec.name}: {pkl.name} was computed on frames in a different order")
        return None
    return result


overlay.load_megabout = load_npz_or_pickle  # what load_tracks calls
plt.rcParams["svg.fonttype"] = "none"  # text kept as text, editable


def find_prey(bouts_csv: Path, saccades_csv: Path) -> pd.DataFrame:
    """
    Each convergent saccade in the first MAX_ONSET_LAG_S of a prey epoch (stimulus onset: epoch_s), followed within MAX_SEQUENCE_S by a divergent one with at least two J-turns
    between them, classified with a mean confidence of MIN_PROBA; the purest (every bout a J-turn) and shortest first.
    """
    bouts, saccades = pd.read_csv(bouts_csv, low_memory=False), pd.read_csv(saccades_csv, low_memory=False)
    swims_of = {fish: swims.sort_values("time_start") for fish, swims in bouts.groupby("file")}
    saccades = saccades.rename(columns={"fish": "file"}) if "file" not in saccades else saccades
    saccades = saccades[saccades.epoch_name.astype(str).str.match(PREY_EPOCH) & (LINES is None or saccades.line.isin(LINES))]
    rows = []
    groups = saccades.groupby(["line", "condition", "file"])
    for (line, condition, fish), events in tqdm(groups, total=groups.ngroups, desc="Searching recordings"):
        swims = swims_of.get(fish, bouts.iloc[:0])
        events = events.sort_values("onset_time_s")
        onsets, clusters = events.onset_time_s.to_numpy(float), events.cluster.to_numpy(int)
        divergent = onsets[np.isin(clusters, list(DIVERGENT))]
        early = events[np.isin(clusters, list(CONVERGENT)) & (events.trial_time <= MAX_ONSET_LAG_S)]
        for t0, lag, epoch in zip(early.onset_time_s, early.trial_time, early.epoch_name):
            after = divergent[(divergent > t0) & (divergent < t0 + MAX_SEQUENCE_S)]
            if not len(after):
                continue
            between = swims[(swims.time_start > t0) & (swims.time_start < after[0])]
            n_j = int((between.category == J_TURN).sum())
            if n_j >= 2 and between.proba.mean() >= MIN_PROBA:
                rows.append({
                    "line": line, "condition": condition, "file": fish, "epoch": epoch, "epoch_s": t0 - lag, "start_s": t0, "stop_s": after[0],
                    "duration_s": after[0] - t0, "j_turns": n_j, "bouts": len(between), "purity": n_j / len(between),
                    "mean_proba": between.proba.mean(), "sequence": " ".join(bouts_category_name_short[c] for c in between.category),
                })
    return pd.DataFrame(rows).sort_values(["purity", "j_turns", "duration_s"], ascending=[False, False, True], ignore_index=True)


def find_looming(bouts_csv: Path, saccades_csv: Path) -> pd.DataFrame:
    """
    The first escape (C-start classified with MIN_PROBA) of each looming epoch (stimulus onset: epoch_s) with a divergent
    saccade within MAX_DIVERGENT_GAP_S of it, with the bouts from the onset to it; the most confident first.
    """
    bouts, saccades = pd.read_csv(bouts_csv, low_memory=False), pd.read_csv(saccades_csv, low_memory=False)
    bouts = bouts[bouts.epoch_name.astype(str).str.match(LOOMING_EPOCH) & (LINES is None or bouts.line.isin(LINES))]
    bouts = bouts.assign(epoch_s=(bouts.time_start - bouts.trial_time).round(3)).sort_values("time_start")  # one key per epoch
    saccades = saccades.rename(columns={"fish": "file"}) if "file" not in saccades else saccades
    divergent_of = {fish: d.onset_time_s.to_numpy(float) for fish, d in saccades[saccades.cluster.isin(DIVERGENT)].groupby("file")}
    escapes = bouts[bouts.category.isin(ESCAPES) & (bouts.proba >= MIN_PROBA)].groupby(["file", "epoch_s"]).head(1)
    swims_of = dict(list(bouts.groupby(["file", "epoch_s"])))
    rows = []
    for e in tqdm(escapes.itertuples(), total=len(escapes), desc="Collecting escapes"):
        gaps = divergent_of.get(e.file, np.empty(0)) - e.time_start
        if not len(gaps) or np.abs(gaps).min() > MAX_DIVERGENT_GAP_S:
            continue
        before = swims_of[(e.file, e.epoch_s)]
        before = before[before.time_start <= e.time_start]
        rows.append({
            "line": e.line, "condition": e.condition, "file": e.file, "epoch": e.epoch_name, "epoch_s": e.epoch_s,
            "start_s": e.time_start, "stop_s": e.epoch_s + WINDOW_S, "latency_s": e.trial_time, "proba": e.proba,
            "divergent_gap_s": gaps[np.abs(gaps).argmin()], "sequence": " ".join(bouts_category_name_short[c] for c in before.category),
        })
    return pd.DataFrame(rows).sort_values("proba", ascending=False, ignore_index=True)


def short_saccade(cluster: int) -> str:
    return " ".join(SHORT_WORDS.get(w, w) for w in SACCADE_NAMES.get(int(cluster), str(cluster)).split())


def trial_windows(events: pd.DataFrame, time: str, epochs: str) -> pd.DataFrame:
    """The events of matching trials in their first WINDOW_S, with each trial's onset (epoch_s, one key per trial)."""
    events = events[events.epoch_name.astype(str).str.match(epochs) & (LINES is None or events.line.isin(LINES)) & (events.trial_time <= WINDOW_S)]
    return events.assign(epoch_s=(events[time] - events.trial_time).round(3)).sort_values(time)


def find_pinwheel(bouts_csv: Path, saccades_csv: Path) -> pd.DataFrame:
    """
    Pinwheel trials with at least MIN_EVENTS contralateral saccades (against the rotation: the optokinetic fast
    phases) in their first WINDOW_S; the purest (every lateralized saccade contralateral) and fullest first.
    """
    saccades = pd.read_csv(saccades_csv, low_memory=False)
    saccades = trial_windows(saccades.rename(columns={"fish": "file"}) if "file" not in saccades else saccades, "onset_time_s", PINWHEEL_EPOCH)
    rows = []
    for (line, condition, fish, epoch_s), trial in tqdm(saccades.groupby(["line", "condition", "file", "epoch_s"]), desc="Searching trials"):
        contra, lateral = (trial.laterality == Laterality.CONTRALATERAL).sum(), trial.laterality.isin([Laterality.CONTRALATERAL, Laterality.IPSILATERAL]).sum()
        if contra >= MIN_EVENTS:
            rows.append({"line": line, "condition": condition, "file": fish, "epoch": trial.epoch_name.iloc[0], "epoch_s": epoch_s,
                         "start_s": epoch_s, "stop_s": epoch_s + WINDOW_S, "contra": contra, "purity": contra / lateral,
                         "sequence": " ".join(short_saccade(c) for c in trial.cluster)})
    return pd.DataFrame(rows).sort_values(["purity", "contra"], ascending=False, ignore_index=True)


def find_turns(epochs: str, bouts_csv: Path, saccades_csv: Path) -> pd.DataFrame:
    """
    Trials of the epochs with at least MIN_EVENTS ipsilateral turns (high-angle and routine; grating: towards the
    motion, phototaxis: towards the bright side) in their first WINDOW_S, classified with a mean confidence of MIN_PROBA; the purest (every bout an
    ipsilateral turn) and fullest first.
    """
    bouts = trial_windows(pd.read_csv(bouts_csv, low_memory=False), "time_start", epochs)
    rows = []
    for (line, condition, fish, epoch_s), trial in tqdm(bouts.groupby(["line", "condition", "file", "epoch_s"]), desc="Searching trials"):
        turns = (trial.category.isin(TURNS) & (trial.laterality == Laterality.IPSILATERAL)).sum()
        if turns >= MIN_EVENTS and trial.proba.mean() >= MIN_PROBA:
            rows.append({"line": line, "condition": condition, "file": fish, "epoch": trial.epoch_name.iloc[0], "epoch_s": epoch_s,
                         "start_s": epoch_s, "stop_s": epoch_s + WINDOW_S, "turns": turns, "purity": turns / len(trial),
                         "mean_proba": trial.proba.mean(), "sequence": " ".join(bouts_category_name_short[c] for c in trial.category)})
    return pd.DataFrame(rows).sort_values(["purity", "turns"], ascending=False, ignore_index=True)


STIMULI = {  # how to find, then rank last
    "prey": (find_prey, ["purity", "j_turns"]), "looming": (find_looming, ["proba"]),
    "pinwheel": (find_pinwheel, ["purity", "contra"]), "grating": (partial(find_turns, GRATING_EPOCH), ["purity", "turns"]),
    "phototaxis": (partial(find_turns, PHOTOTAXIS_EPOCH), ["purity", "turns"]),
}


def trace_quality(tracks: Tracks, start: float, stop: float) -> dict:
    """
    Over the window, outside bouts (tail) and saccades (eyes): the median frame-to-frame step (noise, degrees) and the
    steps of at least TAIL_JUMP_DEG / EYE_JUMP_DEG (artifacts); and the share of samples with both eyes tracked.
    """
    first, last = np.searchsorted(tracks.time_s, [start, stop])
    in_bout = np.zeros(last - first, bool)
    for b in tracks.bouts[(tracks.bouts.offset > first) & (tracks.bouts.onset < last)].itertuples():
        in_bout[max(b.onset - first, 0):b.offset - first + 1] = True
    t = tracks.time_s[first:last]
    near_saccade = np.any(np.abs(t[:, None] - tracks.saccades.onset_s.to_numpy(float)[None, :]) < SACCADE_S, axis=1)
    tail_step, tail_rest = np.abs(np.diff(tracks.tail_angle[first:last])), ~(in_bout[1:] | in_bout[:-1])
    eye_ok = np.all([ok[first:last] for ok in tracks.eye_ok.values()], axis=0)
    eye_rest = ~(near_saccade[1:] | near_saccade[:-1]) & eye_ok[1:] & eye_ok[:-1]
    eye_steps = np.concatenate([np.abs(np.diff(angle[first:last]))[eye_rest] for angle in tracks.eye_angle.values()])
    return {
        "tail_noise": float(np.nanmedian(tail_step[tail_rest])), "tail_artifacts": int(np.sum(tail_step[tail_rest] >= TAIL_JUMP_DEG)),
        "eye_noise": float(np.nanmedian(eye_steps)), "eye_artifacts": int(np.sum(eye_steps >= EYE_JUMP_DEG)),
        "eyes_tracked": float(eye_ok.mean()),
    }


def window(tracks: Tracks, start: float, stop: float) -> Tracks:
    """The tracks between start and stop only (bout frames counted from the window's first), to keep many in memory."""
    first, last = np.searchsorted(tracks.time_s, [start, stop])
    cut = lambda values: values[first:last]
    bouts = tracks.bouts[(tracks.bouts.offset > first) & (tracks.bouts.onset < last)].copy()
    bouts[["onset", "offset"]] = (bouts[["onset", "offset"]] - first).clip(0, last - first - 1)
    return replace(tracks, time_s=cut(tracks.time_s), head=cut(tracks.head), tail=cut(tracks.tail), tail_angle=cut(tracks.tail_angle),
                   online=cut(tracks.online), tracking_ok=cut(tracks.tracking_ok), bouts=bouts,
                   eye_angle={k: cut(v) for k, v in tracks.eye_angle.items()}, eye_ok={k: cut(v) for k, v in tracks.eye_ok.items()},
                   eyes={k: cut(v) for k, v in tracks.eyes.items()})


def measure(root: Path, candidates: pd.DataFrame, saccades: pd.DataFrame) -> tuple:
    """trace_quality of the candidates and their windowed tracks, in the recordings of the best ones: at least
    MAX_RECORDINGS, more until MIN_MEASURED candidates are measured."""
    rows, windows = [], {}
    groups = list(candidates.groupby(["line", "condition", "file"], sort=False))
    enough = np.searchsorted(np.cumsum([len(sequences) for _, sequences in groups]), MIN_MEASURED) + 1
    groups = groups[:max(MAX_RECORDINGS, enough)]
    for (line, condition, fish), sequences in tqdm(groups, desc="Measuring recordings"):
        tracks, epoch_stops = recording_tracks(root, line, condition, fish, saccades)
        left = tail_left(tracks)
        for c in sequences.itertuples():
            start, stop = bounds(c)
            row = {**c._asdict(), "tail_left": left, "epoch_stop_s": epoch_stops.iloc[np.argmin(np.abs(epoch_stops.index - c.epoch_s))], **trace_quality(tracks, start, stop)}
            rows.append(row)
            windows[c.Index] = window(tracks, start, stop)
            tqdm.write(f"{fish} {c.start_s:.1f} s: {c.sequence} | tail noise {row['tail_noise']:.2f}°, {row['tail_artifacts']} artifacts | "
                       f"eye noise {row['eye_noise']:.2f}°, {row['eye_artifacts']} artifacts, {row['eyes_tracked']:.0%} tracked")
    return pd.DataFrame(rows).set_index("Index"), windows


def rank(measured: pd.DataFrame, last: list) -> pd.DataFrame:
    """
    The fewest artifacts first, then those with the eyes tracked (MIN_EYES_TRACKED), then the least noisy (the sum of
    the tail and eye noise, each over its median), then the highest in the columns `last` (prey: the purest and longest
    sequences; looming: the most confident escapes).
    """
    ranked = measured.assign(
        artifacts=measured.tail_artifacts + measured.eye_artifacts, eyes_lost=measured.eyes_tracked < MIN_EYES_TRACKED,
        noise=measured.tail_noise / measured.tail_noise.median() + measured.eye_noise / measured.eye_noise.median(),
    )
    return ranked.sort_values(["artifacts", "eyes_lost", "noise", *last], ascending=[True, True, True] + [False] * len(last))


def bounds(candidate: tuple) -> tuple:
    """The window shown: from MARGIN_S before the stimulus onset to MARGIN_S after the sequence's end (stop_s)."""
    return candidate.epoch_s - MARGIN_S[0], candidate.stop_s + MARGIN_S[1]


def points(ax: plt.Axes, pt: float) -> float:
    """pt points in fractions of the axes' height."""
    return pt * ax.figure.dpi / 72 / ax.get_window_extent().height


def place(text: plt.Text, positions: list, placed: list) -> int:
    """
    text at the first of positions (x, y, ha) where it overlaps none of the extents placed (the first if none is
    free), its extent added to placed; the index of the position.
    """
    renderer = text.figure.canvas.get_renderer()
    free = lambda: not any(text.get_window_extent(renderer).overlaps(other) for other in placed)
    for index, (x, y, ha) in enumerate(positions):
        text.set_position((x, y)), text.set_ha(ha)
        if free():
            break
    else:
        index, (x, y, ha) = 0, positions[0]
        text.set_position((x, y)), text.set_ha(ha)
    placed.append(text.get_window_extent(renderer))
    return index


def draw(
    ax_tail: plt.Axes, ax_eyes: plt.Axes, tracks: Tracks, start: float, stop: float, epoch: str, epoch_s: float, epoch_stop_s: float, tail_left: float
) -> None:
    """
    The tail angle over the two eye angles, with megabouts' bouts (shaded, named, their classification probability as a
    bar below, as in the overlay), the classified saccades (ticks, named above), each eye named at its trace's end and the stimulus onset at time 0; a grey
    patch while the stimulus is on, above the bout names for a stimulus on the left or without a side, below the eye
    traces for one on the right. Leftward is up in both panels (tail_left: the sign of the tail angle of leftward
    bouts), as the arrow left of the y axes says. Names that would overlap are moved to a free row or side.
    """
    first, last = np.searchsorted(tracks.time_s, [start, stop])
    window = slice(first, last)
    t = tracks.time_s[window] - epoch_s
    ax_eyes.set_xlim(start - epoch_s, stop - epoch_s)
    on_x = ax_tail.get_xaxis_transform()
    ax_tail.plot(t, tail_left * tracks.tail_angle[window], color="black", lw=0.75, clip_on=False)  # leftward up, as the eyes
    names, rows = [], 1
    for b in tracks.bouts[(tracks.bouts.offset > first) & (tracks.bouts.onset < last)].itertuples():
        x0, x1 = tracks.time_s[b.onset] - epoch_s, tracks.time_s[min(b.offset, len(tracks.time_s) - 1)] - epoch_s
        color = bouts_category_color[b.category]
        ax_tail.axvspan(x0, x1, color=color, alpha=0.3, lw=0)
        name = ax_tail.text(x0, 1, bouts_category_name_short[b.category], color=color, fontsize=FONT_PT, transform=on_x, va="bottom")
        rows = max(rows, 1 + place(name, [(x0, 1 + points(ax_tail, 2 + ROW_PT * row), "left") for row in range(3)], names))
        for width, shade in ((x1 - x0, "0.85"), (b.proba * (x1 - x0), color)):
            ax_tail.add_patch(Rectangle((x0, -points(ax_tail, 10)), width, points(ax_tail, 5), transform=on_x, color=shade, lw=0, clip_on=False))
    for side, angle in tracks.eye_angle.items():
        ax_eyes.plot(t, np.where(tracks.eye_ok[side][window], angle[window], np.nan), color=EYE_COLORS[side], lw=0.75, clip_on=False)
    on_eyes_x, labels = ax_eyes.get_xaxis_transform(), []
    for s in tracks.saccades[(tracks.saccades.onset_s >= start) & (tracks.saccades.onset_s <= stop)].itertuples():
        x, color = s.onset_s - epoch_s, SACCADE_CLASS_COLORS.get(int(s.cluster), "grey")
        ax_eyes.axvline(x, 1 + points(ax_eyes, 4), 1 + points(ax_eyes, 12), color=color, lw=2, clip_on=False)
        label = ax_eyes.text(x, 1, short_saccade(s.cluster), color=color, fontsize=FONT_PT, transform=on_eyes_x, va="bottom")
        place(label, [(x, 1 + points(ax_eyes, 14 + ROW_PT * row), "center") for row in range(2)], labels)
    ax_tail.set_ylim(-TAIL_LIM_DEG, TAIL_LIM_DEG)
    ax_eyes.set_ylim(-EYE_LIM_DEG, EYE_LIM_DEG)
    ends, deg_per_pt = [], 2 * EYE_LIM_DEG / (ax_eyes.get_window_extent().height * 72 / ax_eyes.figure.dpi)
    for side, angle in tracks.eye_angle.items():
        shown = angle[window][tracks.eye_ok[side][window]]
        if len(shown):
            end = ax_eyes.text(1, shown[-1], side[0].upper(), color=EYE_COLORS[side], fontsize=FONT_PT, transform=ax_eyes.get_yaxis_transform(), va="center")
            place(end, [(1.01, shown[-1] + k * ROW_PT * deg_per_pt, "left") for k in (0, 1, -1, 2, -2)], ends)
    side = EPOCH_LATERALITY.get((epoch, EventDirection.LEFT), Laterality.NONDIRECTIONAL)  # the rig's mirroring included
    up = side != Laterality.CONTRALATERAL  # a stimulus on the left (its leftward events ipsilateral) or without a side
    top = 2 + ROW_PT * rows + BAR_GAP_PT
    ax_bar, bar = (ax_tail, 1 + points(ax_tail, top)) if up else (ax_eyes, -points(ax_eyes, BAR_GAP_PT + 5))
    ax_bar.add_patch(Rectangle((0, bar), min(epoch_stop_s, stop) - epoch_s, points(ax_bar, 5), transform=ax_bar.get_xaxis_transform(),
                               color="0.6", lw=0, clip_on=False))
    x_arrow = -ARROW_PT * ax_tail.figure.dpi / 72 / ax_tail.get_window_extent().width
    ax_eyes.add_artist(ConnectionPatch((x_arrow, 1), (x_arrow, 0), "axes fraction", "axes fraction", axesA=ax_tail, axesB=ax_eyes, arrowstyle="<|-|>",
                                       mutation_scale=12, lw=1, color="black", clip_on=False))
    for ax, y, side, va in ((ax_tail, 1, "L", "bottom"), (ax_eyes, 0, "R", "top")):
        ax.annotate(side, (x_arrow, y), xycoords="axes fraction", xytext=(0, 2 if va == "bottom" else -2), textcoords="offset points",
                    fontsize=FONT_PT, ha="center", va=va)
    for ax in (ax_tail, ax_eyes):
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=FONT_PT, length=4)
    ax_tail.spines["bottom"].set_visible(False)
    ax_tail.xaxis.set_visible(False)
    ax_eyes.spines["bottom"].set_position(("outward", 30))


def tail_left(tracks: Tracks) -> float:
    """The sign of the tail angle in leftward bouts (megabouts' direction, LEFT = -1), over the whole recording."""
    return -np.sign(sum(b.sign * np.nanmean(tracks.tail_angle[b.onset:b.offset + 1]) for b in tracks.bouts.itertuples() if b.sign in (-1, 1)))


def recording_tracks(root: Path, line: str, condition: str, fish: str, saccades: pd.DataFrame) -> tuple:
    """The recording's tracks, and the end of each epoch by its start (both in seconds from the first video frame)."""
    folder = root / line / condition
    directories = Directories(folder, metadata="results", stimuli="results", tracking="results", full_tracking="lightning_pose",
                              eyes_tracking="lightning_pose", video="results", video_timestamp="results")
    files = [f for f in find_files(directories) if fish in f.metadata.stem]
    if len(files) != 1:
        raise FileNotFoundError(f"{len(files)} recordings match {fish!r} in {folder}")
    rec = Recording(files[0])
    tracks = load_tracks(rec, saccades)
    if tracks.bouts.empty:
        raise FileNotFoundError(f"no megabouts results for {fish}: neither .npz nor .pkl")
    seconds = lambda ns: (ns - rec.frame_time_ns[0]) * 1e-9
    return tracks, pd.Series(seconds(rec.trials.stop_timestamp.to_numpy()), index=seconds(rec.trials.start_timestamp.to_numpy()))


def plot_grid(candidates: pd.DataFrame, windows: dict) -> plt.Figure:
    """The candidates in a grid, ranked row by row: each a tail panel over an eye panel, titled with its rank and recording."""
    n_rows = -(-len(candidates) // N_COLUMNS)
    fig = plt.figure(figsize=(CELL_IN[0] * N_COLUMNS, CELL_IN[1] * n_rows))
    cells = np.atleast_1d(fig.subfigures(n_rows, N_COLUMNS, wspace=0.06, hspace=0.12)).ravel()
    for rank, (c, cell) in enumerate(zip(candidates.itertuples(), cells), start=1):
        ax_tail, ax_eyes = cell.subplots(2, 1, sharex=True, gridspec_kw={"height_ratios": [1, 1.2], "hspace": 0.95})
        cell.subplots_adjust(left=MARGINS_IN["left"] / CELL_IN[0], right=1 - MARGINS_IN["right"] / CELL_IN[0], top=1 - MARGINS_IN["top"] / CELL_IN[1], bottom=MARGINS_IN["bottom"] / CELL_IN[1])
        draw(ax_tail, ax_eyes, windows[c.Index], *bounds(c), c.epoch, c.epoch_s, c.epoch_stop_s, c.tail_left)
        cell.suptitle(f"{rank}. {c.line} · {c.condition} · {c.start_s:.1f} s\n{c.file}", fontsize=FONT_PT, y=0.99)
        ax_tail.set_ylabel("tail (°)", fontsize=LABEL_PT)
        ax_eyes.set_ylabel("eyes (°)", fontsize=LABEL_PT)
        ax_eyes.set_xlabel("time from stimulus onset (s)", fontsize=LABEL_PT)
        cell.align_ylabels([ax_tail, ax_eyes])
    return fig


def run(stimulus: str, root: Path, bouts_csv: Path, saccades_csv: Path, output: Path) -> None:
    """Each stimulus side (the epoch name's last word) on its own: <stimulus>_<side>_sequences.csv, .svg and .png in output."""
    find, last = STIMULI[stimulus]
    candidates, saccades = find(bouts_csv, saccades_csv), pd.read_csv(saccades_csv, low_memory=False)
    for side, found in candidates.groupby(candidates.epoch.str.split().str[-1]):
        if SIDES is not None and side not in SIDES:
            continue
        name = output / f"{stimulus}_{side}"
        measured, windows = measure(root, found, saccades)
        ranked = rank(measured, last)
        measured.to_csv(f"{name}_sequences.csv", index=False)
        print(f"{name}: {(ranked.artifacts == 0).sum()} of the {len(measured)} measured sequences ({len(found)} found) have no artifact")
        print(ranked.head(N_SHOWN).to_string(index=False))
        fig = plot_grid(ranked.head(N_SHOWN), windows)
        for suffix in ("svg", "png"):
            fig.savefig(f"{name}_sequences.{suffix}", dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {name}_sequences.csv, .svg and .png")


if __name__ == "__main__":
    stimulus, root, output = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[5])
    bouts_csv, saccades_csv = (root / name for name in sys.argv[3:5])
    output.mkdir(parents=True, exist_ok=True)
    for name in STIMULI if stimulus == "all" else [stimulus]:
        run(name, root, bouts_csv, saccades_csv, output)
