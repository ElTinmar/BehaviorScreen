"""Trials without a bout (side_analysis/empty_trials.py): those the fish did not swim in, and those whose bouts the filters removed."""
from pathlib import Path

import pytest

from BehaviorScreen.core import Stim
from BehaviorScreen.screen.side_analysis import empty_trials
from BehaviorScreen.screen.tests.test_loader import write_screen


def test_empty_trials_tell_filtered_bouts_from_no_bouts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    write_screen(tmp_path)
    selection = dict(stim=Stim.OMR, t_start=0.0, t_end=24.0)
    monkeypatch.setattr(empty_trials, "get_model_config", lambda: {"omr": {"events": "bouts", "dataset": selection}})
    monkeypatch.setattr(empty_trials, "EVENT_TABLES", {"bouts": dict(event_filters={"distance_center": {"<=": 10}}, recording_filters={"dpf": {"==": 7}})})
    monkeypatch.setattr(empty_trials, "control_loader", lambda loader: loader)
    with pytest.warns(UserWarning):
        table = empty_trials.stream_bouts("omr", tmp_path).set_index(["file", "epoch_name", "trial_num"])
    assert table.loc[("A", "left", 1), ["raw", "kept", "rejected_distance_center"]].tolist() == [1, 0, 1]  # filtered out
    assert table.loc[("A", "left", 0), ["raw", "kept"]].tolist() == [1, 1]  # its bout after the window does not count
    assert table.loc[("C", "left", 0), ["raw", "kept"]].tolist() == [0, 0]  # no bout at all
    assert table.loc["C", "fish_empty_trials"].iloc[0] == 4 and len(table.loc["B"]) == 2  # B: its two usable trials
