"""
The bouts that are not events, simulated together with them. Keeping a recording's other bouts at their real times
around simulated events breaks the refractoriness between them: a simulated event lands right before a kept bout
that the fish could not have started then. A simulation with history therefore draws the other bouts too, as a
competing process: a constant rate times their own recovery from the stream's last bout of either kind, scaled by
gains of their own (a Gamma per fish and per trial), independent of the events' gains.
"""
from dataclasses import dataclass

import numpy as np

from .dataset import PointProcessDataset
from .frailty import GammaMixedEffectsProcess
from .point_process import CompetingStream
from .poisson_process import RateKernelFactory
from .renewal_process import RenewalKernelFactory, RenewalProcess


def other_bouts_dataset(dataset: PointProcessDataset) -> PointProcessDataset:
    """dataset's other bouts in the window as the events, with the same history (every bout, the last before the window too)."""
    within = lambda times: times[(times >= 0) & (times < dataset.duration_s)]
    streams = [(f, t, within(dataset.other_times(f, t))) for f, t, _ in dataset.iter_streams()]
    return PointProcessDataset(
        event_times=np.concatenate([[]] + [ev for _, _, ev in streams]).astype(float),
        event_trials_idx=np.concatenate([[]] + [np.full(len(ev), t) for _, t, ev in streams]).astype(int),
        event_fish_idx=np.concatenate([[]] + [np.full(len(ev), f) for f, _, ev in streams]).astype(int),
        fish_trial_mask=dataset.fish_trial_mask, fish_ids=dataset.fish_ids, fish_hours=dataset.fish_hours,
        duration_s=dataset.duration_s, binning_dt=dataset.binning_dt, history=dataset.history,
    )


@dataclass
class CompetingBouts:
    """The other bouts' model: a constant rate, Weibull recovery from any bout, a Gamma fish gain and trial gain."""

    model: GammaMixedEffectsProcess

    @classmethod
    def fit(cls, dataset: PointProcessDataset) -> "CompetingBouts":
        model = GammaMixedEffectsProcess(
            RenewalProcess(RateKernelFactory.homogeneous_poisson(), RenewalKernelFactory.weibull_recovery()), trial_gain=True)
        model.fit(other_bouts_dataset(dataset))
        return cls(model)

    def fish_gains(self, num_fish: int, rng: np.random.Generator) -> np.ndarray:
        return self.model._fish_gains(num_fish, rng)

    def stream(self, fish_gain: float, rng: np.random.Generator, before: np.ndarray) -> CompetingStream:
        """One stream's, from its bouts before the window (kept: the recovery at its start)."""
        base = self.model.base_process
        rate_params, recovery_params, _ = base._split(self.model._base_params(self.model.params_))
        r_trial = self.model.param_dict_["r_trial"]
        rate = rate_params[0] * fish_gain * rng.gamma(r_trial, 1 / r_trial)
        recovery = lambda lag: np.asarray(base.renewal_kernel.evaluate(lag, recovery_params))
        return CompetingStream(rate, recovery, rate * max(1.0, float(np.max(recovery(np.linspace(0.0, 30.0, 3001))))), list(np.sort(before)))
