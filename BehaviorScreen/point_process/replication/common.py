"""Shared by the replications: the published data (downloaded once), datasets from streams, standard errors."""
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple
from urllib.request import urlretrieve

import numpy as np
import rdata

from BehaviorScreen.point_process.dataset import PointProcessDataset
from BehaviorScreen.point_process.point_process import PointProcess

DATA = Path(__file__).parent / "data"
RDATASETS = "https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/csv"
Stream = Tuple[int, int, Sequence[float]]  # fish, trial, event times


def fetch(url: str) -> Path:
    path = DATA / url.rsplit("/", 1)[-1]
    if not path.exists():
        DATA.mkdir(exist_ok=True)
        urlretrieve(url, path)
    return path


def read_rda(url: str) -> Dict[str, Any]:
    return rdata.conversion.convert(rdata.parser.parse_file(fetch(url)))


def make_dataset(streams: Sequence[Stream], num_fish: int, num_trials: int, duration_s: float,
                 history: Optional[Sequence[Stream]] = None) -> PointProcessDataset:
    """Every listed (fish, trial) is a recorded stream, empty or not."""
    mask = np.zeros((num_fish, num_trials), dtype=bool)
    for f, t, _ in streams:
        mask[f, t] = True
    return PointProcessDataset(
        event_times=np.concatenate([np.asarray(ev, float) for _, _, ev in streams]),
        event_trials_idx=np.concatenate([np.full(len(ev), t) for _, t, ev in streams]).astype(int),
        event_fish_idx=np.concatenate([np.full(len(ev), f) for f, _, ev in streams]).astype(int),
        fish_trial_mask=mask, fish_ids=np.arange(num_fish), duration_s=duration_s,
        history=None if history is None else make_dataset(history, num_fish, num_trials, duration_s))


def standard_errors(model: PointProcess, dataset: PointProcessDataset) -> np.ndarray:
    """From the inverse Hessian of the free parameters (NaN for those at a bound)."""
    hessian = model.estimate_hessian(dataset)
    free = ~np.isnan(np.diag(hessian))
    se = np.full(len(hessian), np.nan)
    se[free] = np.sqrt(np.diag(np.linalg.inv(hessian[np.ix_(free, free)])))
    return se


def report(title: str, published: Dict[str, float], ours: Dict[str, float]) -> None:
    print(f"--- {title}")
    for name, value in published.items():
        print(f"{name:<14} published {value:>12.6g}   ours {ours[name]:>12.6g}   rel. diff {abs(ours[name] - value) / abs(value):6.2%}")
