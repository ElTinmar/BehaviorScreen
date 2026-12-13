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
"""
from dataclasses import replace
from typing import List, Optional, Tuple, Union

import numpy as np
from scipy.special import expit, logit

from BehaviorScreen.core import Laterality

from .backend import Arrays, jnp, pad, xp
from .dataset import PointProcessDataset
from .frailty import log_sigmoid
from .kernel_shapes import peak_normalized_pulse
from .point_process import PointProcess
from .poisson_process import PoissonProcess, RateKernel, event_arrays
from .renewal_process import RenewalKernel, RenewalProcess
from .sided_process import CONTRA, IPSI, SidedRenewalProcess

NONDIRECTIONAL = int(Laterality.NONDIRECTIONAL)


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
    """Rate of all bouts (None), or of one side's turns: its share of total (trial x time bin)."""
    if side is None:
        return total
    t, m = dataset.t_centers[None, :], np.arange(dataset.num_trials)[:, None]
    p_ipsi = types.ipsi_probability(t, m)
    return total * types.turn_probability(t, m) * (p_ipsi if side == IPSI else 1 - p_ipsi)


def draw_types(types: BoutTypes, times: np.ndarray, t_idx: int, rng: np.random.Generator, side_shift: float) -> dict:
    """Each bout's type (laterality mark); side_shift is added to the turns' log odds of ipsi."""
    trial = np.full_like(times, t_idx)
    turn = rng.random(len(times)) < types.turn_probability(times, trial)
    ipsi = rng.random(len(times)) < expit(logit(types.ipsi_probability(times, trial)) + side_shift)
    return {"laterality": np.where(turn, np.where(ipsi, IPSI, CONTRA), NONDIRECTIONAL)}


class MarkedRenewalProcess(SidedRenewalProcess):
    """
    lambda(t, m) = rho(t - last bout) * kernel(t, m) for every bout, each one a turn with probability
    sigmoid(z_turn(t, m)), ipsi with probability sigmoid(z_side(t, m)) if a turn. A SidedRenewalProcess
    whose ground process counts every bout (its rate kernel takes the bout types' parameters too, unused,
    so that the ground's methods take the whole parameter vector) and whose sides are the turns'.
    """

    def __init__(self, kernel: RateKernel, turn: RateKernel, side: RateKernel, renewal_kernel: RenewalKernel, integration_dt: float = 0.02) -> None:
        PointProcess.__init__(self, integration_dt)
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

    def turn_probability(self, t: np.ndarray, trial: np.ndarray) -> np.ndarray:
        return self.sides.turn_probability(t, trial)

    def compute_expected_rate(self, dataset: PointProcessDataset, side: Optional[int] = None) -> np.ndarray:
        """Rate of all bouts (None) or of one side's turns, given each stream's observed bouts."""
        return type_rate(self.sides, self.ground.compute_expected_rate(dataset), dataset, side)

    def simulate_stream(
        self, dataset: PointProcessDataset, t_idx: int, gain: Union[float, np.ndarray], rng: np.random.Generator,
        others: Optional[np.ndarray] = None, side_shift: float = 0.0,
    ) -> Tuple[np.ndarray, dict]:
        """Every bout given those before the window (others), then each one's type."""
        times = self.ground.simulate_stream(dataset, t_idx, gain, rng, others=others)
        return times, draw_types(self.sides, times, t_idx, rng, side_shift)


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

    def ipsi_probability(self, t: np.ndarray, trial: np.ndarray) -> np.ndarray:
        return self.sides.ipsi_probability(t, trial)

    def turn_probability(self, t: np.ndarray, trial: np.ndarray) -> np.ndarray:
        return self.sides.turn_probability(t, trial)

    def compute_expected_rate(self, dataset: PointProcessDataset, side: Optional[int] = None) -> np.ndarray:
        return type_rate(self.sides, super().compute_expected_rate(dataset), dataset, side)

    def simulate_stream(
        self, dataset: PointProcessDataset, t_idx: int, gain: float, rng: np.random.Generator, side_shift: float = 0.0,
    ) -> Tuple[np.ndarray, dict]:
        """Every bout, then each one's type."""
        times = super().simulate_stream(dataset, t_idx, gain, rng)
        return times, draw_types(self.sides, times, t_idx, rng, side_shift)
