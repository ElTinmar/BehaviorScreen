from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from BehaviorScreen.preprocessing.megabout_results import MegaboutResults, Trajectory, flat
from BehaviorScreen.preprocessing.load import write_complete


@dataclass
class TailSegmentationConfig:
    fps: int = 400
    bout_duration_ms: float = 200
    first_half_beat_loc_ms: float = 36
    min_bout_duration_ms: float = 85
    threshold: float = 7.5


def result(rng: np.random.Generator, **shapes: tuple) -> SimpleNamespace:
    """Stand-in for a Megabouts result: its arrays, and a DataFrame built from them."""
    return SimpleNamespace(**{name: rng.random(shape) for name, shape in shapes.items()}, df=pd.DataFrame({"x": [1.0]}))


def megabouts_output(rng: np.random.Generator) -> tuple:
    bouts = result(rng, onset=4, offset=4, HB1=4, category=4, subcategory=4, sign=4, proba=4, tail=(4, 10, 80), traj=(4, 3, 80))
    segments = result(rng, onset=4, offset=4, HB1=4, duration=4)
    segments.T, segments.config = 50, TailSegmentationConfig()
    tail = result(rng, angle=(50, 10), angle_baseline=(50, 10), angle_smooth=(50, 10), vigor=50, no_tracking=50)
    traj = result(rng, **{name: 50 for name in Trajectory.__dataclass_fields__})
    return bouts, segments, tail, traj


def test_everything_megabouts_returned_survives_a_save_and_load(tmp_path: Path) -> None:
    parts = megabouts_output(np.random.default_rng(0))
    result = MegaboutResults.from_megabouts(np.arange(50, dtype=np.int64) * 2_500_000, *parts)
    path = tmp_path / "fish_0.npz"
    write_complete(path, result.save)
    loaded = MegaboutResults.load(path)
    assert sorted(p.name for p in tmp_path.iterdir() if p.is_file()) == ["fish_0.npz"]
    assert loaded.segments.T == 50 and loaded.segments.config.threshold == 7.5 and loaded.timestamp.dtype == np.int64
    expected, actual = flat(result), flat(loaded)
    assert expected.keys() == actual.keys() and "segments.config.fps" in actual
    for key, values in expected.items():
        np.testing.assert_array_equal(actual[key], values)


def test_an_attribute_megabouts_adds_is_not_dropped_silently() -> None:
    bouts, segments, tail, traj = megabouts_output(np.random.default_rng(0))
    traj.jerk = np.zeros(50)
    with pytest.raises(ValueError, match="jerk"):
        MegaboutResults.from_megabouts(np.arange(50), bouts, segments, tail, traj)
