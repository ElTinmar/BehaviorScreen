"""
Whether a rung's surplus of simulated bouts (its goodness of fit's mean_stream_count) comes from the fit
or from simulating freely: its expected bouts given each fish's observed bouts (fish and trial gains at
their mean, 1, the time-of-day factor applied), against the observed, overall and by fish activity. Then
each fish's implied gain (observed / expected) against the fitted fish gain (its atoms, if discrete). Last, the
same table on a dataset simulated from the rung (the data's design, the other bouts simulated with the events,
competing.py): if simulated fish expect more
bouts than real ones of the same activity, the surplus comes from the bout dynamics, not from the gains. And how
close events come to the other bouts (not events): a real fish cannot start another bout right before or after an event.

    python -m BehaviorScreen.screen.side_analysis.expected_counts -d <data root> control_fits/phototaxis/models/11_...
"""
import argparse
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

from BehaviorScreen.point_process.competing import CompetingBouts
from BehaviorScreen.point_process.dataset import PointProcessDataset
from BehaviorScreen.point_process.point_process import PointProcess
from BehaviorScreen.screen.control_models.model_config import EVENT_TABLES, control_loader, get_model_config
from BehaviorScreen.screen.line_tests.screen_setup import EVENTS_CSV
from BehaviorScreen.screen.loader import BehavioralDataLoader


def load_rung(rung_dir: Path) -> tuple:
    """The rung's experiment config and its model with the fitted parameters of the folder."""
    config = get_model_config()[rung_dir.parent.parent.name]
    model = config["models"][int(rung_dir.name.split("_")[0])]
    params = pd.read_csv(rung_dir / "parameters.csv")
    if list(params["parameter"]) != model.param_names:
        raise ValueError(f"{rung_dir.name}: its parameters are not those of rung {model.name} in this code version")
    model.set_params(params["value"].to_numpy())
    return config, model


def control_dataset(data_root: Path, config: dict) -> PointProcessDataset:
    """The experiment's control dataset, as its fits had it."""
    events = config["events"]
    loader = BehavioralDataLoader(events_csv=data_root / EVENTS_CSV[events], valid_trials_csvs=[data_root / "valid_trials_all.csv"],
                                  qc_csvs=[data_root / "qc_all.csv"], **EVENT_TABLES[events])
    return control_loader(loader).prepare_dataset(**config["dataset"])


def expected_by_fish(model: PointProcess, dataset: PointProcessDataset) -> np.ndarray:
    """Expected bouts of each fish given its observed bouts, at gain 1: time-of-day factor x driven exposure + bursts."""
    _, _, _, _, drive, burst = model.base_process.drive_likelihood_terms(dataset, model._base_params(model.params_))
    hour = model._hour_factor(model.params_, dataset) if getattr(model, "time_of_day", False) else np.ones(dataset.num_fish)
    return hour * drive.sum(axis=1) + burst.sum(axis=1)


def by_activity(observed: np.ndarray, expected: np.ndarray, streams: np.ndarray) -> pd.DataFrame:
    """Observed and expected (gain 1) bouts per stream, means over quintiles of fish by observed bouts."""
    fish = pd.DataFrame({"observed": observed / streams, "expected": expected / streams})
    fish["activity"] = pd.qcut(fish["observed"].rank(method="first"), 5, labels=["quietest", "2", "3", "4", "most active"])
    table = fish.groupby("activity", observed=True)[["observed", "expected"]].mean()
    return table.assign(ratio=table["expected"] / table["observed"]).round(3)


def other_bout_lags(dataset: PointProcessDataset) -> Tuple[np.ndarray, np.ndarray]:
    """Per event, the time to the stream's next other bout and since its previous one (inf if none)."""
    after, before = [], []
    for f, t, events in dataset.iter_streams():
        others = dataset.other_times(f, t)
        i = np.searchsorted(others, events)
        after.append(np.r_[others, np.inf][i] - events)
        before.append(events - np.r_[-np.inf, others][i])
    return np.concatenate(after), np.concatenate(before)


def main(data_root: Path, rung_dir: Path) -> None:
    config, model = load_rung(rung_dir)
    dataset = control_dataset(data_root, config)
    observed, expected = dataset.event_counts_per_stream().sum(axis=1), expected_by_fish(model, dataset)
    streams = dataset.fish_trial_mask.sum(axis=1)
    print(f"{model.name}\n{dataset.num_fish} fish, {streams.sum()} streams")
    print(f"bouts per stream: observed {observed.sum() / streams.sum():.3f}, expected given the observed bouts {expected.sum() / streams.sum():.3f}")
    print("\nper stream, by fish activity (quintiles of observed bouts):")
    print(by_activity(observed, expected, streams).to_string())

    implied, gain = observed / expected, model._gain()
    fitted = gain.draw(np.random.default_rng(0), (200_000, 1)).ravel()
    q = np.array([0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95])
    print(f"\nfish gains: implied (observed / expected) vs the fitted {model.gains.word} fish gain;"
          f" the implied ones also hold trial gains and Poisson noise, {1 / np.median(expected):.3f} in variance at the median fish")
    if hasattr(gain, "gains"):  # discrete: its atoms
        print("atoms:", " ".join(f"{g:.3g} ({w:.0%})" for g, w in zip(gain.gains, np.exp(gain.log_weights))))
    summary = lambda g: np.r_[g.mean(), g.var(), np.quantile(g, q), np.mean(g < 0.25)]
    print(pd.DataFrame({"implied": summary(implied), "fitted": summary(fitted)},
                       index=["mean", "variance", *(f"{x:.0%}" for x in q), "share below 0.25"]).round(3).to_string())

    model.competing = CompetingBouts.fit(dataset)
    print("\nother bouts' model:", ", ".join(f"{n} {v:.3g}" for n, v in model.competing.model.param_dict_.items()))
    simulated = model.simulate_dataset(dataset, np.random.default_rng(0))
    sim_observed, sim_expected = simulated.event_counts_per_stream().sum(axis=1), expected_by_fish(model, simulated)
    print(f"\nsimulated: bouts per stream {sim_observed.sum() / streams.sum():.3f}, expected given its bouts {sim_expected.sum() / streams.sum():.3f}")
    print("per stream, by fish activity, simulated:")
    print(by_activity(sim_observed, sim_expected, streams).to_string())

    rows = {}
    for name, d in [("observed", dataset), ("simulated", simulated)]:
        after, before = other_bout_lags(d)
        rows[name] = {f"next other bout within {w} s": np.mean(after < w) for w in (0.25, 0.5)} | {
            f"previous other bout within {w} s": np.mean(before < w) for w in (0.25, 0.5)} | {"median to next other bout (s)": np.median(after)}
    print("\nevents next to the other bouts:")
    print(pd.DataFrame(rows).round(3).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-d", "--data-root", type=Path, required=True, help="Folder of bouts_all.csv, valid_trials_all.csv and qc_all.csv.")
    parser.add_argument("rung_dir", type=Path, help="The rung's folder: control_fits/<experiment>/models/<rung>_..., with parameters.csv.")
    args = parser.parse_args()
    main(args.data_root, args.rung_dir)
