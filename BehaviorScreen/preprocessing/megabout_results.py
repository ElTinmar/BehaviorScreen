"""
The saved Megabouts results: one .npz of plain arrays per fish, next to its metadata, and the dataclasses it loads
into. Needs only numpy and pandas, so reading results never imports Megabouts.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, is_dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, get_type_hints

import numpy as np
import pandas as pd

from BehaviorScreen.preprocessing.recording import Recording


@dataclass(frozen=True)
class SegmentationConfig:
    """Megabouts' tail segmentation settings."""

    fps: float
    bout_duration_ms: float
    first_half_beat_loc_ms: float
    min_bout_duration_ms: float
    threshold: float


@dataclass(frozen=True)
class Bouts:
    """
    Per bout: onset, offset and first half-beat (frames); Megabouts category, subcategory, sign (-1 / 1) and
    classification confidence; its tail angles (bouts x segments x frames, rad) and trajectory (bouts x [x, y, yaw] x
    frames) from the onset.
    """

    onset: np.ndarray
    offset: np.ndarray
    HB1: np.ndarray
    category: np.ndarray
    subcategory: np.ndarray
    sign: np.ndarray
    proba: np.ndarray
    tail: np.ndarray
    traj: np.ndarray


@dataclass(frozen=True)
class Segments:
    """Per segment: onset, offset, first half-beat and duration (frames); T: frames in the recording."""

    onset: np.ndarray
    offset: np.ndarray
    HB1: np.ndarray
    duration: np.ndarray
    T: int
    config: SegmentationConfig


@dataclass(frozen=True)
class Tail:
    """Per frame and tail segment: raw, baseline and smoothed baseline-subtracted angles (rad); per frame: vigor, untracked."""

    angle: np.ndarray
    angle_baseline: np.ndarray
    angle_smooth: np.ndarray
    vigor: np.ndarray
    no_tracking: np.ndarray


@dataclass(frozen=True)
class Trajectory:
    """Per frame: position (mm) and heading (rad), raw and smoothed; axial, lateral and yaw speed; vigor; untracked."""

    x: np.ndarray
    y: np.ndarray
    yaw: np.ndarray
    x_smooth: np.ndarray
    y_smooth: np.ndarray
    yaw_smooth: np.ndarray
    axial_speed: np.ndarray
    lateral_speed: np.ndarray
    yaw_speed: np.ndarray
    vigor: np.ndarray
    no_tracking: np.ndarray


@dataclass(frozen=True)
class MegaboutResults:
    """
    A Megabouts full-tracking run: everything it returns (its ethogram is a table built from these), saved as one .npz
    of plain arrays per fish, keyed by field ("bouts.onset", "segments.config.threshold"), which loads without
    Megabouts' or BehaviorScreen's classes.
    """

    timestamp: np.ndarray
    bouts: Bouts
    segments: Segments
    tail: Tail
    traj: Trajectory

    @classmethod
    def from_megabouts(cls, timestamp: np.ndarray, bouts: Any, segments: Any, tail: Any, traj: Any) -> MegaboutResults:
        """From Megabouts' own results (TailBouts, SegmentationResult, TailPreprocessingResult, TrajPreprocessingResult)."""
        return kept(cls, SimpleNamespace(timestamp=timestamp, bouts=bouts, segments=segments, tail=tail, traj=traj))

    def save(self, path: Path) -> None:
        arrays = flat(self)
        if objects := [key for key, value in arrays.items() if value.dtype == object]:
            raise TypeError(f"not plain arrays, would need pickle: {objects}")
        with path.open("wb") as f:
            np.savez_compressed(f, **arrays)

    @classmethod
    def load(cls, path: Path) -> MegaboutResults:
        with np.load(path) as arrays:
            return built(cls, arrays)


def kept(kind: type, result: Any) -> Any:
    """
    kind's fields taken from a Megabouts result object, nested ones as their own kind; refused if the result has an
    attribute kind does not keep, so nothing Megabouts adds is lost unnoticed (its DataFrames are built from the rest).
    """
    hints = get_type_hints(kind)
    if not is_dataclass(result) and (extra := {n for n, v in vars(result).items() if not isinstance(v, pd.DataFrame)} - hints.keys()):
        raise ValueError(f"{type(result).__name__} has {sorted(extra)}, which {kind.__name__} does not keep")
    return kind(**{name: kept(hint, getattr(result, name)) if is_dataclass(hint) else typed(hint, getattr(result, name))
                   for name, hint in hints.items()})


def flat(value: Any, prefix: str = "") -> dict[str, np.ndarray]:
    """A results dataclass as {"bouts.onset": array, "segments.config.threshold": array, ...}."""
    arrays = {}
    for field in fields(value):
        item = getattr(value, field.name)
        arrays |= flat(item, f"{prefix}{field.name}.") if is_dataclass(item) else {f"{prefix}{field.name}": np.asarray(item)}
    return arrays


def built(kind: type, arrays: Any, prefix: str = "") -> Any:
    """The kind of dataclass flat gave arrays for."""
    return kind(**{name: built(hint, arrays, f"{prefix}{name}.") if is_dataclass(hint) else typed(hint, arrays[f"{prefix}{name}"])
                   for name, hint in get_type_hints(kind).items()})


def typed(hint: type, value: Any) -> Any:
    return np.asarray(value) if hint is np.ndarray else hint(value)


def megabout_path(rec: Recording) -> Path:
    return rec.files.metadata.with_suffix(".npz")


def load_megabout(rec: Recording) -> MegaboutResults | None:
    """
    Saved Megabouts result, or None (with the reason printed) if it is missing
    or was computed on frames in a different order than the current frame clock.
    """
    path = megabout_path(rec)
    if not path.exists():
        print(f"[detect] {rec.name}: no {path.name}")
        return None

    megabout = MegaboutResults.load(path)
    clock = rec.frame_time_ns
    n = min(len(megabout.timestamp), len(clock))
    if not np.array_equal(np.asarray(megabout.timestamp[:n], dtype=np.int64), clock[:n]):
        print(f"[detect] {rec.name}: {path.name} was computed on frames in a different order")
        return None
    return megabout
