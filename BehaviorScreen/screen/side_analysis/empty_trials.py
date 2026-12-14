"""
The control trials of an experiment without any bout in the window: whether the fish did not swim or its bouts were
filtered out. For each usable trial, its bouts before and after the event filters; for the empty ones (no bout left),
how many raw bouts each filter rule rejected, and how its fish swims otherwise.

    python -m BehaviorScreen.screen.side_analysis.empty_trials phototaxis_bouts -d <data root> -o empty_trials.csv
"""
import argparse
from pathlib import Path

import pandas as pd

from BehaviorScreen.filters import parse_rules
from BehaviorScreen.screen.control_models.model_config import EVENT_TABLES, control_loader, get_model_config
from BehaviorScreen.screen.loader import BehavioralDataLoader
from BehaviorScreen.screen.side_analysis.expected_counts import EVENTS_CSV

KEYS = ["file", "epoch_name", "trial_num"]


def stream_bouts(experiment: str, data_root: Path) -> pd.DataFrame:
    """Per usable trial of the experiment's control fish: its bouts in the window before (raw) and after the filters (kept), and those each rule rejects."""
    config = get_model_config()[experiment]
    tables, selection = EVENT_TABLES[config["events"]], config["dataset"]
    loader = control_loader(BehavioralDataLoader(
        events_csv=data_root / EVENTS_CSV[config["events"]], valid_trials_csvs=[data_root / "valid_trials_all.csv"],
        qc_csvs=[data_root / "qc_all.csv"], **{**tables, "event_filters": None}))
    trials, _ = loader._condition_trials(selection.get("stim"), selection.get("epoch_name"), selection.get("trial_filters"))
    streams = trials.loc[trials["presented"] & trials[loader.tracking_column], [*KEYS, "trial"]]
    events = loader.events[(loader.events["trial_time"] >= selection["t_start"]) & (loader.events["trial_time"] < selection["t_end"])]
    events = events.merge(streams[KEYS], on=KEYS)
    rules = parse_rules(tables["event_filters"]).rules
    rejected = pd.DataFrame({f"rejected_{r.column}": ~r.get_mask(events).fillna(False).astype(bool) for r in rules})
    per_event = pd.concat([events[KEYS], rejected.assign(raw=1, kept=~rejected.any(axis=1))], axis=1)
    counts = per_event.groupby(KEYS).sum(numeric_only=True)
    table = streams.set_index(KEYS).join(counts).fillna(0).reset_index()
    by_fish = table.groupby("file")["kept"]
    return table.assign(fish_median_kept=by_fish.transform("median"), fish_empty_trials=by_fish.transform(lambda k: int((k == 0).sum())))


def main(experiment: str, data_root: Path, out: Path) -> None:
    table = stream_bouts(experiment, data_root)
    empty = table[table["kept"] == 0].sort_values(["fish_empty_trials", "file", "trial"], ascending=[False, True, True])
    empty.to_csv(out, index=False)
    filtered_out = empty["raw"] > 0
    print(f"{len(empty)} of {len(table)} usable trials ({len(empty) / len(table):.1%}) without a bout in the window, "
          f"in {empty['file'].nunique()} of {table['file'].nunique()} fish")
    print(f"  {filtered_out.sum()} of them had raw bouts, all filtered out; raw bouts in those: {int(empty['raw'].sum())}, rejected by:")
    print(empty.filter(like="rejected_").sum().astype(int).to_string())
    print("\nEmpty trials per fish (fish: how many):")
    print(empty.groupby("file").size().value_counts().sort_index().to_string())
    print("\nEmpty trials by trial index:")
    print(empty["trial"].value_counts().sort_index().to_string())
    print(f"\n-> {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiment", help="An experiment of model_config, e.g. phototaxis_bouts.")
    parser.add_argument("-d", "--data-root", type=Path, required=True, help="Folder of the events table, valid_trials_all.csv and qc_all.csv.")
    parser.add_argument("-o", "--out", type=Path, default=Path("empty_trials.csv"))
    args = parser.parse_args()
    main(args.experiment, args.data_root, args.out)
