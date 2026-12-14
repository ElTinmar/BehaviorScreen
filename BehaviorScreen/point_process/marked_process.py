"""
Every bout of a fish, and which bout it is.

MarkedRenewalProcess: one renewal process for all bouts, a rate kernel of time in trial and trial
times a recovery from the last bout, and each bout then a turn with probability sigmoid(z_turn(t, m))
and, if a turn, ipsi with probability sigmoid(z_side(t, m)). A stimulus can change how often fish
swim (the rate) and which bouts they do (the log odds) separately: at the onset of phototaxis every
bout stalls briefly while the turns swing to the light side. The events are every bout, the turns
those with a side (laterality IPSI or CONTRA), the others NONDIRECTIONAL (prepare_dataset(all_bouts=True)).
MarkedPoissonProcess: the same without the recovery (bouts independent of each other).

The side log odds take the place of the sided processes' log(lambda_ipsi / lambda_contra), on turns
only: SideFrailty shifts them per fish, and the sides' plots and diagnostics read them as for those.
TurnSideFrailty shifts the turn log odds per fish as well: fish differ in how often their bouts are turns.
"""
from dataclasses import replace
from typing import List, Optional, Tuple, Union

import numpy as np
from scipy.special import expit, logit

from . import gains_jax
from .backend import Arrays, jnp, pad, xp
from .dataset import PointProcessDataset
from .frailty import SideFrailty, log_sigmoid
from .kernel_shapes import peak_normalized_pulse
from .point_process import PointProcess
from .poisson_process import PoissonProcess, RateKernel, event_arrays
from .renewal_process import RenewalKernel, RenewalProcess
from .sided_process import CONTRA, IPSI, NONDIRECTIONAL, SidedRenewalProcess, type_share

class LogOdds:
    """Kernels of log odds z(t, m) (RateKernel: only evaluate is used)."""

    @staticmethod
    def constant() -> RateKernel:
        return RateKernel(name="Constant", func=lambda t, trial, p: p[0] + 0.0 * (t + trial), param_names=["z0"],
                          initial_guesses=[0.0], bounds=[(-10.0, 10.0)], latex_formula=r"$z = z_0$")

    @staticmethod
    def trend() -> RateKernel:
        return RateKernel(name="Trend", func=lambda t, trial, p: p[0] + p[1] * trial + 0.0 * t, param_names=["z0", "alpha"],
                          initial_guesses=[0.0, 0.0], bounds=[(-10.0, 10.0), (-1.0, 1.0)], latex_formula=r"$z = z_0 + \alpha m$")

    @staticmethod
    def onset_pulse() -> RateKernel:
        """z0 + alpha m + A e^(alpha_A m) pulse(t; t_peak, k): a transient after onset (peak_normalized_pulse), A of either sign."""

        def _func(t: np.ndarray, trial: np.ndarray, p: List[float]) -> np.ndarray:
            z0, alpha, A, alpha_A, t_peak, k = p
            return z0 + alpha * trial + A * xp.exp(alpha_A * trial) * peak_normalized_pulse(t, t_peak, k)

        return RateKernel(
            name="OnsetPulse", func=_func, param_names=["z0", "alpha", "A", "alpha_A", "t_peak", "k"],
            initial_guesses=[0.0, 0.0, 1.5, 0.0, 0.2, 1.5],
            bounds=[(-10.0, 10.0), (-1.0, 1.0), (-10.0, 10.0), (-1.0, 1.0), (0.02, 3.0), (0.3, 20.0)],
            latex_formula=r"$z = z_0 + \alpha m + A e^{\alpha_A m} p(t; t_{peak}, k)$",
        )


class BoutTypes:
    """
    Which bout a fish does: a turn with log odds z_turn(t, m), ipsi among turns with log odds
    z_side(t, m). Its methods take the parameters of the rate kernel first (offset of them), then its own.
    """

    def __init__(self, turn: RateKernel, side: RateKernel, offset: int) -> None:
        self.turn, self.side, self.offset = turn, side, offset
        self.param_names = [f"turn_{n}" for n in turn.param_names] + [f"side_{n}" for n in side.param_names]
        self.initial_guesses = list(turn.initial_guesses) + list(side.initial_guesses)
        self.bounds = list(turn.bounds) + list(side.bounds)
        rhs = lambda k: k.latex_formula.strip("$").split("=", 1)[-1].strip()
        self.latex_formula = rf"P_{{turn}} = \sigma({rhs(turn)}),\ P_{{ipsi | turn}} = \sigma({rhs(side)})"
        self.params_: Optional[List[float]] = None

    def set_params(self, params: List[float]) -> None:
        self.params_ = list(params)

    def _split(self, params: List[float]) -> Tuple[List[float], List[float]]:
        n = self.offset + len(self.turn.param_names)
        return list(params[self.offset : n]), list(params[n:])

    @staticmethod
    def kinds(dataset: PointProcessDataset) -> Tuple[np.ndarray, np.ndarray]:
        """Per event: whether it is a turn (has a side), whether it is ipsi."""
        sides = np.asarray(dataset.marks["laterality"])
        return dataset.cached("bout_types", lambda: (np.isin(sides, [IPSI, CONTRA]), sides == IPSI))

    def log_likelihood(self, dataset: PointProcessDataset, params: List[float]) -> float:
        """Log probability of every bout's type: turn or not, and each turn's side."""
        is_turn, _ = self.kinds(dataset)
        z = self.turn.evaluate(dataset.event_times, dataset.event_trials_idx, self._split(params)[0])
        _, log_odds, is_ipsi = self.side_terms(dataset, params)
        return float(np.sum(log_sigmoid(np.where(is_turn, z, -z))) + np.sum(log_sigmoid(np.where(is_ipsi, log_odds, -log_odds))))

    def side_terms(self, dataset: PointProcessDataset, params: List[float]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Every turn: (fish, log odds of ipsi, is ipsi)."""
        is_turn, is_ipsi = self.kinds(dataset)
        t, m = dataset.event_times[is_turn], dataset.event_trials_idx[is_turn]
        return dataset.event_fish_idx[is_turn], self.side.evaluate(t, m, self._split(params)[1]), is_ipsi[is_turn]

    def turn_terms(self, dataset: PointProcessDataset, params: List[float]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Every bout: (fish, log odds of a turn, is a turn)."""
        z = self.turn.evaluate(dataset.event_times, dataset.event_trials_idx, self._split(params)[0])
        return dataset.event_fish_idx, z, self.kinds(dataset)[0]

    def jax_turn_terms(self, params: jnp.ndarray, a: Arrays) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        return a["fish"], self.turn.evaluate(a["t"], a["trial"], self._split(params)[0]), a["turn"]

    def jax_side_arrays(self, dataset: PointProcessDataset) -> Arrays:
        """event_arrays, every event's kind, and its fish as a turn's (a phantom fish, num_fish, for the other bouts)."""
        arrays = event_arrays(dataset)
        is_turn, is_ipsi = (pad(k, len(arrays["t"]), False) for k in self.kinds(dataset))
        return Arrays({**arrays, "turn": jnp.asarray(is_turn), "ipsi": jnp.asarray(is_ipsi),
                       "side_fish": jnp.where(jnp.asarray(is_turn), arrays["fish"], dataset.num_fish)}, {"num_fish": dataset.num_fish})

    def jax_log_likelihood(self, params: jnp.ndarray, a: Arrays) -> jnp.ndarray:
        """log_likelihood in JAX."""
        turn_p, side_p = self._split(params)
        z, log_odds = self.turn.evaluate(a["t"], a["trial"], turn_p), self.side.evaluate(a["t"], a["trial"], side_p)
        turns = -jnp.logaddexp(0.0, jnp.where(a["turn"], -z, z))
        sides = jnp.where(a["turn"], -jnp.logaddexp(0.0, jnp.where(a["ipsi"], -log_odds, log_odds)), 0.0)
        return jnp.sum(jnp.where(a["valid"], turns + sides, 0.0))

    def jax_side_terms(self, params: jnp.ndarray, a: Arrays) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        return a["side_fish"], self.side.evaluate(a["t"], a["trial"], self._split(params)[1]), a["ipsi"]

    def turn_probability(self, t: np.ndarray, trial: np.ndarray) -> np.ndarray:
        return expit(self.turn.evaluate(t, trial, self._split(self.params_)[0]))

    def ipsi_probability(self, t: np.ndarray, trial: np.ndarray) -> np.ndarray:
        """Probability that a turn at (t, trial) is ipsi."""
        return expit(self.side.evaluate(t, trial, self._split(self.params_)[1]))


def with_types(kernel: RateKernel, types: BoutTypes) -> RateKernel:
    """kernel taking the bout types' parameters after its own, unused: the ground process's methods take the whole parameter vector."""
    n = len(kernel.param_names)
    return replace(
        kernel, name=f"{kernel.name} (bout types: {types.turn.name} | {types.side.name})",
        func=lambda t, trial, p: kernel.func(t, trial, p[:n]),
        integral_func=None if kernel.integral_func is None else (lambda a, b, trial, p: kernel.integral_func(a, b, trial, p[:n])),
        param_names=kernel.param_names + types.param_names,
        initial_guesses=list(kernel.initial_guesses) + types.initial_guesses,
        bounds=list(kernel.bounds) + types.bounds,
    )


def type_rate(types: BoutTypes, total: np.ndarray, dataset: PointProcessDataset, side: Optional[int]) -> np.ndarray:
    """Rate of one type of bout (type_share) out of total (trial x time bin)."""
    t, m = dataset.t_centers[None, :], np.arange(dataset.num_trials)[:, None]
    return total * type_share(types.turn_probability(t, m), types.ipsi_probability(t, m), side)


def draw_types(types: BoutTypes, times: np.ndarray, t_idx: int, rng: np.random.Generator, side_shift: float, turn_shift: float) -> dict:
    """Each bout's type (laterality mark); side_shift is added to the turns' log odds of ipsi, turn_shift to the log odds of a turn."""
    trial = np.full_like(times, t_idx)
    turn = rng.random(len(times)) < expit(logit(types.turn_probability(times, trial)) + turn_shift)
    ipsi = rng.random(len(times)) < expit(logit(types.ipsi_probability(times, trial)) + side_shift)
    return {"laterality": np.where(turn, np.where(ipsi, IPSI, CONTRA), NONDIRECTIONAL)}


class MarkedRenewalProcess(SidedRenewalProcess):
    """
    lambda(t, m) = rho(t - last bout) * kernel(t, m) for every bout, each one a turn with probability
    sigmoid(z_turn(t, m)), ipsi with probability sigmoid(z_side(t, m)) if a turn. A SidedRenewalProcess
    whose ground process counts every bout (its rate kernel takes the bout types' parameters too, unused,
    so that the ground's methods take the whole parameter vector) and whose sides are the turns'.
    """

    def __init__(
        self, kernel: RateKernel, turn: RateKernel, side: RateKernel, renewal_kernel: RenewalKernel, integration_dt: float = 0.02, gain_on_drive: bool = False,
    ) -> None:
        """gain_on_drive: the gain wrappers take the whole rate as driven (the same model, without bursts), for what needs a driven rate: engagement, an active state."""
        PointProcess.__init__(self, integration_dt)
        self._gain_on_drive = gain_on_drive
        self.sides = BoutTypes(turn, side, len(kernel.param_names))
        self._n_sides = len(kernel.param_names) + len(self.sides.param_names)
        self.ground = RenewalProcess(with_types(kernel, self.sides), renewal_kernel, integration_dt=integration_dt)
        self.param_names, self.initial_guesses, self.bounds = self.ground.param_names, self.ground.initial_guesses, self.ground.bounds
        self.name = f"MarkedRenewal[{kernel.name}, history: {renewal_kernel.name}, turns: {turn.name}, sides: {side.name}]"
        self._kernel = kernel
        self.latex_formula = self.latex_with_gain("")

    def latex_with_gain(self, gain: str) -> str:
        rhs = self._kernel.latex_formula.strip("$").split("=", 1)[-1].strip()
        return "$" + r";\ ".join([rf"\lambda = \rho(\Delta t_b)\,{gain}\lambda_{{all}}", rf"\lambda_{{all}} = {rhs}", self.sides.latex_formula]
                                 + self.ground.history_latex()[:1]) + "$"

    def _side_log_likelihood(self, dataset: PointProcessDataset, params: List[float]) -> float:
        return self.sides.log_likelihood(dataset, list(params[: self._n_sides]))

    def _jax_side_log_likelihood(self, params: jnp.ndarray, a: Arrays) -> jnp.ndarray:
        return self.sides.jax_log_likelihood(params[: self._n_sides], a["sides"])

    @property
    def gain_scales_drive_only(self) -> bool:
        return self._gain_on_drive

    def _constants(self) -> Tuple:
        return self._gain_on_drive, *super()._constants()  # the wrappers compile another likelihood for each

    def turn_terms(self, dataset: PointProcessDataset, params: List[float]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        return self.sides.turn_terms(dataset, list(params[: self._n_sides]))

    def jax_turn_terms(self, params: jnp.ndarray, a: Arrays) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        return self.sides.jax_turn_terms(params[: self._n_sides], a["sides"])

    def turn_probability(self, t: np.ndarray, trial: np.ndarray) -> np.ndarray:
        return self.sides.turn_probability(t, trial)

    def compute_expected_rate(self, dataset: PointProcessDataset, side: Optional[int] = None) -> np.ndarray:
        """Rate of all bouts (None) or of one side's turns, given each stream's observed bouts."""
        return type_rate(self.sides, self.ground.compute_expected_rate(dataset), dataset, side)

    def simulate_stream(
        self, dataset: PointProcessDataset, t_idx: int, gain: Union[float, np.ndarray], rng: np.random.Generator,
        others: Optional[np.ndarray] = None, side_shift: float = 0.0, turn_shift: float = 0.0,
    ) -> Tuple[np.ndarray, dict]:
        """Every bout given those before the window (others), then each one's type."""
        times = self.ground.simulate_stream(dataset, t_idx, gain, rng, others=others)
        return times, draw_types(self.sides, times, t_idx, rng, side_shift, turn_shift)


class MarkedPoissonProcess(PoissonProcess):
    """lambda(t, m) = kernel(t, m) for every bout, independent of the others; the bout types as in MarkedRenewalProcess."""

    def __init__(self, kernel: RateKernel, turn: RateKernel, side: RateKernel, integration_dt: float = 0.02) -> None:
        self.sides = BoutTypes(turn, side, len(kernel.param_names))
        super().__init__(with_types(kernel, self.sides), integration_dt)
        self.name = f"MarkedPoisson[{kernel.name}, turns: {turn.name}, sides: {side.name}]"
        rhs = kernel.latex_formula.strip("$").split("=", 1)[-1].strip()
        self.latex_formula = rf"$\lambda_{{all}} = {rhs};\ {self.sides.latex_formula}$"

    def set_params(self, params: np.ndarray) -> None:
        super().set_params(params)
        self.sides.set_params(self.params_)

    def _nll(self, params: List[float], dataset: PointProcessDataset) -> float:
        return super()._nll(params, dataset) - self.sides.log_likelihood(dataset, params)

    def jax_arrays(self, dataset: PointProcessDataset) -> Arrays:
        return Arrays({"ground": super().jax_arrays(dataset), "sides": self.sides.jax_side_arrays(dataset)}, {})

    def jax_stream_terms(self, params: jnp.ndarray, a: Arrays) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        log_rates, n, expected = super().jax_stream_terms(params, a["ground"])
        return log_rates + self.sides.jax_log_likelihood(params, a["sides"]), n, expected

    def stream_likelihood_terms(self, dataset: PointProcessDataset, params: List[float]) -> Tuple[float, np.ndarray, np.ndarray]:
        log_rates, n, expected = super().stream_likelihood_terms(dataset, params)
        return log_rates + self.sides.log_likelihood(dataset, params), n, expected

    def mixed_effects_likelihood_terms(self, dataset: PointProcessDataset, params: List[float]) -> Tuple[float, np.ndarray, np.ndarray]:
        log_rates, n, expected = super().mixed_effects_likelihood_terms(dataset, params)
        return log_rates + self.sides.log_likelihood(dataset, params), n, expected

    def side_terms(self, dataset: PointProcessDataset, params: List[float]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        return self.sides.side_terms(dataset, params)

    def jax_side_terms(self, params: jnp.ndarray, a: Arrays) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        return self.sides.jax_side_terms(params, a["sides"])

    def turn_terms(self, dataset: PointProcessDataset, params: List[float]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        return self.sides.turn_terms(dataset, params)

    def jax_turn_terms(self, params: jnp.ndarray, a: Arrays) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        return self.sides.jax_turn_terms(params, a["sides"])

    def ipsi_probability(self, t: np.ndarray, trial: np.ndarray) -> np.ndarray:
        return self.sides.ipsi_probability(t, trial)

    def turn_probability(self, t: np.ndarray, trial: np.ndarray) -> np.ndarray:
        return self.sides.turn_probability(t, trial)

    def compute_expected_rate(self, dataset: PointProcessDataset, side: Optional[int] = None) -> np.ndarray:
        return type_rate(self.sides, super().compute_expected_rate(dataset), dataset, side)

    def simulate_stream(
        self, dataset: PointProcessDataset, t_idx: int, gain: float, rng: np.random.Generator, side_shift: float = 0.0, turn_shift: float = 0.0,
    ) -> Tuple[np.ndarray, dict]:
        """Every bout, then each one's type."""
        times = super().simulate_stream(dataset, t_idx, gain, rng)
        return times, draw_types(self.sides, times, t_idx, rng, side_shift, turn_shift)


class TurnSideFrailty(SideFrailty):
    """
    SideFrailty of a model of every bout and its type, with a third fish effect: how often its bouts are
    turns, v_f ~ N(0, s_turn^2) on the log odds of a turn (as u_f on those of ipsi), by Gauss-Hermite
    quadrature. Independent of the gain and the side preference: B and z_turn describe the typical fish
    (v = 0), the turn shares this model reports average over v.
    """

    def __init__(self, base_process: PointProcess, s_turn_init: float = 0.5, **side_frailty: object) -> None:
        super().__init__(base_process, **side_frailty)
        self._turn_idx = len(self.param_names)
        self.param_names = self.param_names + ["s_turn"]
        self.initial_guesses = self.initial_guesses + [s_turn_init]
        self.bounds = self.bounds + [(1e-3, 5.0)]
        self._turn_mode = np.zeros(0)
        self.name = self.name.replace("SideMixedEffects", "TurnSideMixedEffects", 1)
        self.latex_formula = self.latex_formula.replace(
            r",\ u_f\sim N(0,s^2)", r",\ P_{turn} = \sigma(z_{turn} + v_f),\ u_f\sim N(0,s^2),\ v_f\sim N(0,s_{turn}^2)", 1)

    @property
    def starts_from(self) -> Optional[str]:
        """With engagement or an active state, as SideFrailty; else the same model without the turn effect."""
        return super().starts_from if (self.engagement or self.active_state or self.ceiling) else self.name.replace("TurnSide", "Side", 1)

    def _nll(self, params: List[float], dataset: PointProcessDataset) -> float:
        fish, log_odds, is_turn = self.base_process.turn_terms(dataset, self._base_params(params))
        turns, self._turn_mode = self._log_mixture(dataset, fish, log_odds, is_turn, params[self._turn_idx], self._turn_mode)
        return super()._nll(params, dataset) - float(np.sum(turns))

    def jax_nll(self, params: jnp.ndarray, a: Arrays) -> jnp.ndarray:
        fish, log_odds, is_turn = self.base_process.jax_turn_terms(params[: self._n_base], a["base"])
        turns = gains_jax.side_mixture(fish, log_odds, is_turn, params[self._turn_idx], a["num_fish"], jnp.asarray(self._nodes), jnp.asarray(self._log_weights))
        return super().jax_nll(params, a) - jnp.sum(turns)

    def turn_at_nodes(self, t: np.ndarray, trial: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Probability that a bout is a turn at each quadrature node of v_f (last axis), and the nodes' weights."""
        z = logit(self.base_process.turn_probability(t, trial))
        return expit(z[..., None] + self.params_[self._turn_idx] * self._nodes), np.exp(self._log_weights)

    def turn_probability(self, t: np.ndarray, trial: np.ndarray) -> np.ndarray:
        """Probability that a bout is a turn, averaged over fish."""
        q, w = self.turn_at_nodes(t, trial)
        return q @ w

    def compute_expected_rate(self, dataset: PointProcessDataset, side: Optional[int] = None) -> np.ndarray:
        if self.uses_history or side is None:
            return super().compute_expected_rate(dataset, side)
        t, m = dataset.t_centers[None, :], np.arange(dataset.num_trials)[:, None]
        return super().compute_expected_rate(dataset) * type_share(self.turn_probability(t, m), self.ipsi_probability(t, m), side)

    def _fish_draws(
        self, num_fish: int, rng: np.random.Generator, dataset: Optional[PointProcessDataset] = None, latent: Optional[np.ndarray] = None,
        gains: Optional[np.ndarray] = None,
    ) -> list:
        """(gain, side shift u, turn shift v) per fish."""
        draws = super()._fish_draws(num_fish, rng, dataset, latent, gains)
        return [(*draw, v) for draw, v in zip(draws, rng.normal(0.0, self.params_[self._turn_idx], num_fish))]

    def simulate_stream(self, dataset: PointProcessDataset, t_idx: int, draw: Tuple[float, float, float], rng: np.random.Generator, **history: np.ndarray) -> Tuple[np.ndarray, dict]:
        gain, u, v = draw
        gain = np.atleast_1d(gain)[t_idx % np.size(gain)]
        return self.base_process.simulate_stream(dataset, t_idx, self._stream_gain(gain, rng), rng, side_shift=u, turn_shift=v, **history)
