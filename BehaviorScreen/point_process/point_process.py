"""PointProcess: parameters, likelihood interface, compensator and simulation."""
from dataclasses import dataclass, field
from typing import Any, Callable, ClassVar, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy.stats import norm

from .backend import Arrays, compiled, jnp
from .dataset import PointProcessDataset
from .diagnostics import DiagnosticsMixin
from .gof import GOFMixin
from .inference import InferenceMixin

StreamTaus = Dict[Tuple[int, int], List[Tuple[float, bool]]]


@dataclass
class CompetingStream:
    """One stream's other bouts while they are simulated: rate (its gains included), recovery, the bouts so far."""

    rate: float
    recovery: Callable[[np.ndarray], np.ndarray]
    upper: float
    times: List[float] = field(default_factory=list)

    def intensity(self, t: np.ndarray, last_event: float) -> np.ndarray:
        last = max(last_event, self.times[-1] if self.times else -np.inf)
        return self.rate * (self.recovery(t - last) if np.isfinite(last) else np.ones(len(t)))


def thin(
    intensity: Callable[[np.ndarray, List[float]], np.ndarray],
    upper_bound: Callable[[float, List[float]], float],
    duration_s: float,
    rng: np.random.Generator,
    first_only: bool = False,
    memoryless: bool = False,
    batch: int = 64,
) -> np.ndarray:
    """
    Ogata thinning: event times on [0, duration_s) of a process whose
    conditional intensity(times, events so far) stays below upper_bound(t, events)
    from t until the next event. Candidates are drawn and tested in batches:
    the intensity at each depends only on the events before it, so the first
    accepted one is the next event and the later ones are discarded. memoryless:
    the intensity ignores the events, so all candidates are tested at once.
    """
    if memoryless:
        upper = max(upper_bound(0.0, []), 1e-12)
        candidates = np.sort(rng.uniform(0.0, duration_s, rng.poisson(upper * duration_s)))
        events = candidates[rng.uniform(size=len(candidates)) * upper <= intensity(candidates, [])]
        return events[:1] if first_only else events
    events: List[float] = []
    t = 0.0
    while True:
        upper = max(upper_bound(t, events), 1e-12)
        candidates = t + np.cumsum(rng.exponential(1.0 / upper, batch))
        candidates = candidates[candidates < duration_s]
        accepted = np.flatnonzero(rng.uniform(size=len(candidates)) * upper <= intensity(candidates, events)) if len(candidates) else []
        if len(accepted):
            t = float(candidates[accepted[0]])
            events.append(t)
            if first_only:
                break
        elif len(candidates) < batch:
            break
        else:
            t = float(candidates[-1])
    return np.array(events)


def thin_competing(
    intensity: Callable[[np.ndarray, List[float]], np.ndarray], upper: float, competitor: CompetingStream, duration_s: float,
    rng: np.random.Generator, batch: int = 64,
) -> np.ndarray:
    """
    Ogata thinning of the events and the competitor's bouts together, at their summed rates: each accepted
    candidate is an event or a competing bout in proportion to their rates there (both recover from it).
    intensity(times, events so far) reads competitor.times as the other bouts. Returns the events.
    """
    events: List[float] = []
    t, bound = 0.0, upper + competitor.upper
    while True:
        candidates = t + np.cumsum(rng.exponential(1.0 / bound, batch))
        candidates = candidates[candidates < duration_s]
        if not len(candidates):
            return np.asarray(events)
        own = intensity(candidates, events)
        u = rng.uniform(size=len(candidates)) * bound
        accepted = np.flatnonzero(u <= own + competitor.intensity(candidates, events[-1] if events else -np.inf))
        if not len(accepted):
            t = float(candidates[-1])
            continue
        i = accepted[0]
        t = float(candidates[i])
        (events if u[i] <= own[i] else competitor.times).append(t)


class PointProcess(InferenceMixin, GOFMixin, DiagnosticsMixin):
    # Headroom on a grid maximum used as the thinning upper bound: the
    # continuous maximum can lie between grid points.
    _THINNING_SAFETY_MARGIN: ClassVar[float] = 1.1
    competing: Any = None  # a CompetingBouts (competing.py): a simulation draws the other bouts with the events

    def __init__(self, integration_dt: float = 0.02) -> None:
        self.name: str = ""
        self.latex_formula = ""
        self.integration_dt = integration_dt
        self.fit_result = None
        self.params_: Optional[np.ndarray] = None
        self.param_dict_: Dict[str, float] = {}
        self.initial_guesses: List[float] = []
        self.bounds: List[Tuple[Optional[float], Optional[float]]] = []
        self.param_names: List[str] = []

    def _require_fitted(self) -> None:
        if self.params_ is None:
            raise ValueError(f"{self.name}: fit the model or set its parameters first.")

    def _nll(self, params: List[float], dataset: PointProcessDataset) -> float:
        raise NotImplementedError

    def supports_jax(self) -> bool:
        """Whether jax_arrays and jax_nll (a JAX likelihood, so exact gradients) are defined."""
        return False

    def jax_arrays(self, dataset: PointProcessDataset) -> Arrays:
        raise NotImplementedError

    def jax_nll(self, params: jnp.ndarray, arrays: Arrays) -> jnp.ndarray:
        raise NotImplementedError

    def _jax_key(self) -> Tuple:
        """What jax_nll depends on besides its arguments: one compiled likelihood per key."""
        return type(self).__name__, self.name, self.integration_dt, self._constants()

    def _constants(self) -> Tuple:
        """The `constants` of the kernels and gain family, and those of the processes under this one."""
        return tuple(c for part in vars(self).values()
                     for c in (part._constants() if isinstance(part, PointProcess) else getattr(part, "constants", ())))

    def _arrays(self, dataset: PointProcessDataset) -> Arrays:
        return dataset.cached(("jax",) + self._jax_key(), lambda: self.jax_arrays(dataset))

    def nll(self, params: List[float], dataset: PointProcessDataset) -> float:
        """The NLL: by the JAX likelihood where there is one."""
        return self.jax_value(params, dataset) if self.supports_jax() else self._nll(list(params), dataset)

    def jax_value(self, params: List[float], dataset: PointProcessDataset) -> float:
        return float(compiled(self._jax_key(), self.jax_nll)[0](jnp.asarray(params, dtype=float), self._arrays(dataset)))

    def nll_and_grad(self, params: List[float], dataset: PointProcessDataset) -> Tuple[float, np.ndarray]:
        value, grad = compiled(self._jax_key(), self.jax_nll)[1](jnp.asarray(params, dtype=float), self._arrays(dataset))
        return float(value), np.asarray(grad)

    def jax_hessian(self, params: List[float], dataset: PointProcessDataset) -> np.ndarray:
        return np.array(compiled(self._jax_key(), self.jax_nll)[2](jnp.asarray(params, dtype=float), self._arrays(dataset)))

    def set_params(self, params: np.ndarray) -> None:
        self.params_ = np.asarray(params, dtype=float)
        self.param_dict_ = dict(zip(self.param_names, self.params_))

    def _split_params(self, params: List[float]) -> Tuple[List[float], List[float]]:
        """Rate-kernel parameters and the rest (history, renewal, ...)."""
        n = len(self.kernel.param_names)
        return list(params[:n]), list(params[n:])

    def compute_expected_rate(self, dataset: PointProcessDataset) -> np.ndarray:
        raise NotImplementedError

    def conditional_rate(self, dataset: PointProcessDataset, side: Optional[int] = None) -> Optional[np.ndarray]:
        """Rate given each fish's observed bouts and its own gains; None where not defined (Frailty)."""
        return None

    def simulated_rate(
        self, dataset: PointProcessDataset, side: Optional[int] = None, n_fish: int = 3000, seed: int = 0, gains: Optional[np.ndarray] = None,
        mark: str = "laterality", criteria: Optional[Dict[str, Union[int, Sequence[int]]]] = None,
    ) -> np.ndarray:
        """
        Event rate (Hz, trial x time bin) the model produces on dataset's design, the
        mean of enough simulations of it for about n_fish simulated fish (at least 3),
        of all events or of those whose mark (laterality: one side's) is side, or that match criteria (dataset.matches).
        The rate of models whose intensity depends on each fish's own bouts: rates
        computed from the observed bouts at the mean gain overshoot, a quiet fish being
        rested most of the time. gains: each fish's (own_gains), instead of drawn. The simulations are cached for the
        last call's other arguments, so that the rates of several selections come from the same ones.
        """
        key = (id(dataset), dataset.num_fish, len(dataset.event_times), tuple(self.params_), n_fish, seed, None if gains is None else tuple(gains))
        if getattr(self, "_simulated_rates", (None,))[0] != key:
            rng = np.random.default_rng(seed)
            sims = [self.simulate_dataset(dataset, rng, gains=gains) for _ in range(max(3, -(-n_fish // dataset.num_fish)))]
            self._simulated_rates = (key, sims, {})
        _, sims, rates = self._simulated_rates
        criteria = criteria or ({} if side is None else {mark: int(side)})
        selection = tuple(sorted((name, tuple(np.atleast_1d(values).tolist())) for name, values in criteria.items()))
        if selection not in rates:
            rates[selection] = np.mean([x.select(**criteria).time_trial_histogram_hz if set(criteria) <= set(x.marks) else 0.0 * x.time_trial_histogram_hz
                                        for x in sims], axis=0)
        return rates[selection]

    def cumulative_integrated_intensity(self, t_events: np.ndarray, trial: float) -> np.ndarray:
        raise NotImplementedError

    def predict(self, t: np.ndarray, trial: np.ndarray, **kwargs: Any) -> np.ndarray:
        raise NotImplementedError

    def estimate_fish_gains(self, dataset: PointProcessDataset) -> pd.DataFrame:
        raise NotImplementedError

    def own_gains(self, dataset: PointProcessDataset) -> Optional[np.ndarray]:
        """Each fish's posterior mean gain (1 for a fish without trials); None for a model without fish gains."""
        try:
            table = self.estimate_fish_gains(dataset)
        except NotImplementedError:
            return None
        gains = np.ones(dataset.num_fish)
        gains[table["fish_idx"].to_numpy()] = table["estimated_gain"].to_numpy()
        return gains

    def population_survival_curve(
        self, dataset: PointProcessDataset, trial: Optional[int] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Model first-event survival S(t); only processes without self-history define it."""
        raise NotImplementedError

    def mixed_effects_likelihood_terms(
        self, dataset: PointProcessDataset, params: List[float]
    ) -> Tuple[float, np.ndarray, np.ndarray]:
        """
        (sum of log base intensities, events per fish, exposure per fish):
        the sufficient statistics of a fish gain multiplying the whole intensity.
        """
        raise NotImplementedError

    def simulate_stream(
        self, dataset: PointProcessDataset, t_idx: int, gain: float, rng: np.random.Generator
    ) -> np.ndarray:
        raise NotImplementedError

    def _intensity_upper_bound(self, dataset: PointProcessDataset, t_idx: int) -> float:
        """Thinning bound of the rate kernel over [0, duration_s]."""
        grid = np.arange(0.0, dataset.duration_s + self.integration_dt, self.integration_dt)
        kernel_params, _ = self._split_params(self.params_)
        values = self.kernel.evaluate(grid, np.full_like(grid, t_idx), kernel_params)
        return float(np.max(values)) * self._THINNING_SAFETY_MARGIN

    def _draw_fish_gains(self, num_fish: int, n_sims: int, rng: np.random.Generator) -> np.ndarray:
        """No frailty: every gain is 1."""
        return np.ones((num_fish, n_sims))

    def _fish_gains(
        self, num_fish: int, rng: np.random.Generator, latent: Optional[np.ndarray] = None, gains: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        One gain per fish. latent (a standard normal value per fish, dependent between fish):
        each fish's gain is the quantile of the gain distribution its latent value has in the
        normal one, so the gains keep their distribution and take the dependence of latent.
        gains: each fish's own, taken as they are instead of drawn.
        """
        if gains is not None:
            return np.asarray(gains, dtype=float)
        if latent is None:
            return self._draw_fish_gains(num_fish, 1, rng)[:, 0]
        return np.quantile(self._draw_fish_gains(4096, 1, rng)[:, 0], norm.cdf(latent))

    def _fish_draws(
        self, num_fish: int, rng: np.random.Generator, dataset: Optional[PointProcessDataset] = None, latent: Optional[np.ndarray] = None,
        gains: Optional[np.ndarray] = None,
    ) -> list:
        """What simulate_stream gets per fish: its gain (pairs of gain and side shift for SideFrailty); dataset: the fish's covariates."""
        return [float(g) for g in self._fish_gains(num_fish, rng, latent, gains)]

    def simulate_dataset(
        self, template: PointProcessDataset, rng: Optional[np.random.Generator] = None, latent: Optional[np.ndarray] = None,
        gains: Optional[np.ndarray] = None,
    ) -> PointProcessDataset:
        """
        One dataset from the current parameters with the design of `template`
        (fish, trials, mask, duration): one gain per fish shared by its
        trials, history reset in every trial. A marked process's streams come
        as (times, marks) and keep their marks. The template's other bouts (not
        events) are kept as they are, around the simulated events, as history; with competing (a CompetingBouts,
        competing.py), simulated with the events instead.
        latent: dependence between the fish's gains (_fish_gains); None: independent.
        gains: each fish's gain (own_gains), instead of drawn from the model's distribution.
        """
        self._require_fitted()
        rng = rng or np.random.default_rng()
        draws = self._fish_draws(template.num_fish, rng, template, latent, gains)
        competing = self.competing if self.uses_history else None
        other_gains = None if competing is None else competing.fish_gains(template.num_fish, rng)

        def other_bouts(f_idx: int, t_idx: int) -> Any:
            """The stream's other bouts, kept; with competing, to simulate (those before the window kept)."""
            kept = template.other_times(f_idx, t_idx)
            return kept if competing is None else competing.stream(other_gains[f_idx], rng, before=kept[kept < 0])

        others = {(f_idx, t_idx): other_bouts(f_idx, t_idx) for f_idx, t_idx, _ in template.iter_streams()} if self.uses_history else {}

        streams = [
            (f_idx, t_idx, self.simulate_stream(template, t_idx, draws[f_idx], rng, **({"others": others[f_idx, t_idx]} if others else {})))
            for f_idx, t_idx, _ in template.iter_streams()
        ]
        marks = [ev[1] for _, _, ev in streams if isinstance(ev, tuple)]
        streams = [(f, t, ev[0] if isinstance(ev, tuple) else ev) for f, t, ev in streams]
        simulated = PointProcessDataset(
            event_times=np.concatenate([[]] + [ev for _, _, ev in streams]).astype(float),
            event_trials_idx=np.concatenate([[]] + [np.full(len(ev), t) for _, t, ev in streams]).astype(int),
            event_fish_idx=np.concatenate([[]] + [np.full(len(ev), f) for f, _, ev in streams]).astype(int),
            fish_trial_mask=template.fish_trial_mask.copy(),
            fish_ids=template.fish_ids.copy(),
            fish_hours=template.fish_hours,
            category_label=template.category_label,
            laterality=template.laterality,
            duration_s=template.duration_s,
            binning_dt=template.binning_dt,
            marks={key: np.concatenate([m[key] for m in marks]) for key in (marks[0] if marks else {})},
        )
        if competing is None:
            return simulated.with_history_from(template)
        return simulated.with_other_bouts({key: np.asarray(stream.times) for key, stream in others.items()})

    def stream_compensator_profile(
        self, t_ev: np.ndarray, trial: float, duration_s: float, history: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, np.ndarray, bool, float]:
        """
        (probe times, compensator at the probes, last probe censored, total
        exposure) for one recurrent stream: each event ends an exact interval
        and trial end one censored interval. history: every bout of the stream,
        for processes that use it (uses_history).
        """
        self._require_fitted()
        probes = np.append(np.sort(np.asarray(t_ev, dtype=float)), float(duration_s))
        cumulative = self.cumulative_integrated_intensity(probes, trial)
        return probes, cumulative, True, float(cumulative[-1])

    def _stream_tau_values(self, dataset: PointProcessDataset) -> StreamTaus:
        """
        Time-rescaled intervals (residual, censored) per stream. Valid when
        cumulative_integrated_intensity is a predictable compensator; frailty
        models override it.
        """
        result: StreamTaus = {}
        for f_idx, t_idx, t_ev in dataset.iter_streams():
            _, cum, last_censored, _ = self.stream_compensator_profile(
                t_ev, t_idx, dataset.duration_s, history=dataset.history_times(f_idx, t_idx)
            )
            pairs = [(float(d), False) for d in np.diff(cum, prepend=0.0)]
            if last_censored:
                pairs[-1] = (pairs[-1][0], True)
            result[(f_idx, t_idx)] = pairs
        return result

    @property
    def dispersion_r(self) -> float:
        return np.inf

    @property
    def stream_gain_variance(self) -> float:
        """Variance of a stream's (fish x trial) gain on the rate; 0 without gains."""
        return 0.0

    @property
    def overdispersion_index(self) -> float:
        r = self.dispersion_r
        return 0.0 if np.isinf(r) else 1.0 / r

    @property
    def is_survival(self) -> bool:
        return False

    def described(self, dataset: PointProcessDataset) -> PointProcessDataset:
        """The events the model describes, what compute_expected_rate is compared with: a survival model's first ones."""
        return dataset.first_events() if self.is_survival else dataset

    @property
    def uses_history(self) -> bool:
        """Whether the intensity depends on the stream's bouts outside the events (dataset.history)."""
        return False

    @property
    def gain_scales_drive_only(self) -> bool:
        """Whether a fish gain scales only part of the intensity (drive_likelihood_terms) instead of all of it."""
        return False
