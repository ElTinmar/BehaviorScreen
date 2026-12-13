"""Other bouts simulated with the events (competing.py): both recover from each other, and their model is fitted from the data's."""
import numpy as np
import pytest

from BehaviorScreen.point_process.competing import CompetingBouts, other_bouts_dataset
from BehaviorScreen.point_process.dataset import PointProcessDataset
from BehaviorScreen.point_process.frailty import GammaMixedEffectsProcess
from BehaviorScreen.point_process.poisson_process import RateKernelFactory
from BehaviorScreen.point_process.renewal_process import RenewalKernelFactory, RenewalProcess

DEAD = 0.4  # every bout: no other one for 0.4 s


def data(rng: np.random.Generator, n_fish: int = 20, n_trials: int = 10) -> PointProcessDataset:
    """Bouts every 0.4 s + Exp(0.8 s), half of them events."""
    events, bouts = [], []
    for f in range(n_fish):
        for t in range(n_trials):
            b = np.cumsum(DEAD + rng.exponential(0.8, 40)) - 1.0  # with the last bout before the window, as the loader gives
            b = b[(b < 24.0) & ((b >= 0) | (b == b[b < 0].max(initial=-np.inf)))]
            events.append((f, t, b[(rng.random(len(b)) < 0.5) & (b >= 0)]))
            bouts.append((f, t, b))

    def make(streams: list) -> dict:
        return dict(event_times=np.concatenate([e for *_, e in streams]),
                    event_trials_idx=np.concatenate([np.full(len(e), t) for _, t, e in streams]).astype(int),
                    event_fish_idx=np.concatenate([np.full(len(e), f) for f, _, e in streams]).astype(int),
                    fish_trial_mask=np.ones((n_fish, n_trials), bool), fish_ids=np.arange(n_fish), duration_s=24.0)

    return PointProcessDataset(**make(events), history=PointProcessDataset(**make(bouts)))


def test_the_other_bouts_are_the_history_in_the_window_without_the_events() -> None:
    dataset = data(np.random.default_rng(0))
    others = other_bouts_dataset(dataset)
    assert len(others.event_times) + len(dataset.event_times) + np.sum(dataset.history.event_times < 0) == len(dataset.history.event_times)
    f, t, events = next(dataset.iter_streams())
    assert np.intersect1d(others.event_times[(others.event_fish_idx == f) & (others.event_trials_idx == t)], events).size == 0
    assert others.event_times.min() >= 0  # the bouts before the window stay history


def test_simulated_events_and_other_bouts_keep_their_dead_time() -> None:
    rng = np.random.default_rng(1)
    dataset = data(rng)
    model = GammaMixedEffectsProcess(RenewalProcess(RateKernelFactory.homogeneous_poisson(), RenewalKernelFactory.weibull_recovery()))
    model.fit(dataset)
    model.competing = CompetingBouts.fit(dataset)
    simulated = model.simulate_dataset(dataset, rng)
    gaps = [np.diff(np.sort(simulated.history_times(f, t))) for f, t, _ in simulated.iter_streams()]
    assert np.quantile(np.concatenate(gaps), 0.01) > 0.8 * DEAD  # with the other bouts kept, events land right before them
    n_bouts = len(simulated.history.event_times) / simulated.fish_trial_mask.sum()
    assert n_bouts == pytest.approx(len(dataset.history.event_times) / dataset.fish_trial_mask.sum(), rel=0.1)
    assert np.sum(simulated.history.event_times < 0) == np.sum(dataset.history.event_times < 0)  # kept
