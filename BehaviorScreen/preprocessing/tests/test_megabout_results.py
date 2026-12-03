from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from BehaviorScreen.preprocessing.bouts import MegaboutResults
from BehaviorScreen.preprocessing.load import write_complete


@dataclass
class Config:
    fps: float = 400.0
    threshold: float = 7.5


class Result:
    """Stand-in for a Megabouts result: arrays, a scalar, a configuration, None and a DataFrame built from the arrays."""

    def __init__(self, rng: np.random.Generator, **shapes: tuple) -> None:
        for name, shape in shapes.items():
            setattr(self, name, rng.random(shape))
        self.T, self.config, self.HB1_pending, self.df = 50, Config(), None, pd.DataFrame({"x": [1.0]})


def megabouts_output(rng: np.random.Generator) -> tuple:
    bouts = Result(rng, onset=4, offset=4, HB1=4, category=4, subcategory=4, sign=4, proba=4, tail=(4, 10, 80), traj=(4, 3, 80))
    segments = Result(rng, onset=4, offset=4, HB1=4, duration=4)
    tail = Result(rng, angle=(50, 10), angle_baseline=(50, 10), angle_smooth=(50, 10), vigor=50, no_tracking=50)
    traj = Result(rng, **{name: 50 for name in ("x", "y", "yaw", "x_smooth", "y_smooth", "yaw_smooth", "axial_speed", "lateral_speed",
                                                "yaw_speed", "vigor", "no_tracking")})
    return bouts, segments, tail, traj


def test_everything_megabouts_returned_survives_a_save_and_load(tmp_path: Path) -> None:
    parts = megabouts_output(np.random.default_rng(0))
    path = tmp_path / "fish_0.npz"
    write_complete(path, MegaboutResults.of(np.arange(50, dtype=np.int64) * 2_500_000, *parts).save)
    loaded = MegaboutResults.load(path)
    assert sorted(p.name for p in tmp_path.iterdir() if p.is_file()) == ["fish_0.npz"]
    assert loaded.timestamp.dtype == np.int64
    for name, original in zip(("bouts", "segments", "tail", "traj"), parts):
        part = getattr(loaded, name)
        for attribute, value in vars(original).items():
            if attribute == "config":
                assert {k: float(v) for k, v in vars(part.config).items()} == vars(value)
            elif value is None or isinstance(value, pd.DataFrame):
                assert not hasattr(part, attribute)
            else:
                np.testing.assert_array_equal(getattr(part, attribute), value)


def test_values_that_would_need_pickle_are_refused(tmp_path: Path) -> None:
    bouts, segments, tail, traj = megabouts_output(np.random.default_rng(0))
    bouts.labels = [{"a": 1}]
    with pytest.raises(TypeError, match="bouts.labels"):
        MegaboutResults.of(np.arange(50), bouts, segments, tail, traj).save(tmp_path / "fish_0.npz")
