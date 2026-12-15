"""
Every bout of a fish, and which bout it is.

The events are every bout; the selected ones (prepare_dataset(all_bouts=True): those of the requested
categories and lateralities, mark "selected") are of the experiment's type, e.g. its turns, the others
not. Each bout is of the type with probability sigmoid(z_type(t, m)) and, for sided types, ipsi with
probability sigmoid(z_side(t, m)).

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
TypedRenewalProcess: the same with a type without sides (e.g. forward swims), TypeFrailty its fish gain
and fish effect on the type. A subtype takes the place of the side: whether a bout of the type is also of
some of its categories (mark "subtype", e.g. the burst swims among the forward swims), with its own log odds. MarkedPoissonProcess, TypedPoissonProcess: the same without the recovery.
"""
from dataclasses import replace
from typing import List, Optional, Tuple, Union

import numpy as np
from scipy.special import expit, logit

from . import gains_jax
from .backend import Arrays, jnp, pad, xp
from .dataset import PointProcessDataset
from .frailty import Frailty, GammaFamily, GainFamily, SideFrailty, log_binary_mixture, log_sigmoid
from .kernel_shapes import peak_normalized_pulse
from .point_process import PointProcess
from .poisson_process import PoissonProcess, RateKernel, event_arrays
from .renewal_process import RenewalKernel, RenewalProcess
from .sided_process import CONTRA, IPSI, NONDIRECTIONAL, GroundRenewalProcess, SideView, SidedRenewalProcess, type_name, type_share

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
    def onset_pulse(A_init: float = 1.5, k: Optional[float] = None) -> RateKernel:
        """
        z0 + alpha m + A e^(alpha_A m) pulse(t; t_peak, k): a transient after onset (peak_normalized_pulse), A of either
        sign (A_init: its expected sign); k fitted, or fixed at k (1: t e^(-t / t_peak)).
        """
        names = ["z0", "alpha", "A", "alpha_A", "t_peak"] + (["k"] if k is None else [])

        def _func(t: np.ndarray, trial: np.ndarray, p: List[float]) -> np.ndarray:
            z0, alpha, A, alpha_A, t_peak = p[:5]
            return z0 + alpha * trial + A * xp.exp(alpha_A * trial) * peak_normalized_pulse(t, t_peak, p[5] if k is None else k)

        return RateKernel(
            name="OnsetPulse" if k is None else f"OnsetPulse(k={k:g})", func=_func, param_names=names,
            initial_guesses=[0.0, 0.0, A_init, 0.0, 0.2, 1.5][: len(names)],
            bounds=[(-10.0, 10.0), (-1.0, 1.0), (-10.0, 10.0), (-1.0, 1.0), (0.02, 3.0), (0.3, 20.0)][: len(names)],
            latex_formula=r"$z = z_0 + \alpha m + A e^{\alpha_A m} p(t; t_{peak}, k)$",
        )

    @staticmethod
    def gated_pulse(A_init: float = 1.5) -> RateKernel:
        """
        onset_pulse switched on from no bias at onset with time constant tau_s: the bouts started before the
        stimulus acted are not biased by it ((1 - e^(-t / tau_s)) (z0 + alpha m + A e^(alpha_A m) pulse)).
        """
        pulse = LogOdds.onset_pulse(A_init)

        def _func(t: np.ndarray, trial: np.ndarray, p: List[float]) -> np.ndarray:
            return (1.0 - xp.exp(-t / p[-1])) * pulse.func(t, trial, p[:-1])

        return RateKernel(
            name="GatedPulse", func=_func, param_names=[*pulse.param_names, "tau_s"],
            initial_guesses=[*pulse.initial_guesses, 0.1], bounds=[*pulse.bounds, (0.01, 2.0)],
            latex_formula=r"$z = (1 - e^{-t/\tau_s}) (z_0 + \alpha m + A e^{\alpha_A m} p(t; t_{peak}, k))$",
        )

    @staticmethod
    def settling_step(tau_init: float = 0.1, A_init: float = 1.0) -> RateKernel:
        """
        z_inf + alpha m - A e^(alpha_A m) e^(-t / tau): the lasting log odds z_inf, reached from z_inf - A at onset
        with time constant tau (A: how far the bouts started before the stimulus acted fall short of it; A_init < 0
        where they start above it).
        """

        def _func(t: np.ndarray, trial: np.ndarray, p: List[float]) -> np.ndarray:
            z_inf, alpha, A, alpha_A, tau = p
            return z_inf + alpha * trial - A * xp.exp(alpha_A * trial) * xp.exp(-t / tau)

        return RateKernel(
            name="SettlingStep", func=_func, param_names=["z_inf", "alpha", "A", "alpha_A", "tau"],
            initial_guesses=[0.0, 0.0, A_init, 0.0, tau_init],
            bounds=[(-10.0, 10.0), (-1.0, 1.0), (-10.0, 10.0), (-1.0, 1.0), (0.01, 20.0)],
            latex_formula=r"$z = z_\infty + \alpha m - A e^{\alpha_A m} e^{-t/\tau}$",
        )

    @staticmethod
    def oscillating(base: RateKernel, frequency: float, init: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)) -> RateKernel:
        """
        base + e^(alpha_osc m) (a1 cos wt + b1 sin wt + a2 cos 2wt + b2 sin 2wt), w = 2 pi frequency: log odds that follow a
        stimulus oscillating at frequency (the prey moving back and forth), both harmonics with their own amplitude and phase
        in linear coefficients (no circular parameter), and the locking changing across trials (alpha_osc). init: (a1, b1, a2, b2).
        """
        n, w = len(base.param_names), 2.0 * np.pi * frequency

        def _func(t: np.ndarray, trial: np.ndarray, p: List[float]) -> np.ndarray:
            a1, b1, a2, b2, alpha = p[n:]
            wave = a1 * xp.cos(w * t) + b1 * xp.sin(w * t) + a2 * xp.cos(2 * w * t) + b2 * xp.sin(2 * w * t)
            return base.func(t, trial, p[:n]) + xp.exp(alpha * trial) * wave

        rhs = base.latex_formula.strip("$").split("=", 1)[-1].strip()
        return RateKernel(
            name=f"Oscillating({base.name})", func=_func, constants=(frequency, *base.constants),
            param_names=[*base.param_names, "osc_a1", "osc_b1", "osc_a2", "osc_b2", "osc_alpha"],
            initial_guesses=[*base.initial_guesses, *init, 0.0], bounds=[*base.bounds, *[(-5.0, 5.0)] * 4, (-1.0, 1.0)],
            latex_formula=rf"$z = {rhs} + e^{{\alpha_{{osc}} m}}\sum_{{h=1,2}}(a_h \cos h\omega t + b_h \sin h\omega t),\ \omega = 2\pi \times {frequency:.3g}\,\mathrm{{Hz}}$",
        )


class BoutTypes:
    """
    Which bout a fish does: of the type (name, e.g. turn) with log odds z_type(t, m) and, if side, ipsi
    among those with log odds z_side(t, m); with subtype (its name), side is instead the log odds that a bout
    of the type is of the subtype (mark subtype): the methods named for the side serve both. Its methods take
    the parameters of the rate kernel first (offset of them), then its own.
    """

    def __init__(self, kind: RateKernel, side: Optional[RateKernel], offset: int, name: str = "turn", subtype: Optional[str] = None) -> None:
        self.kind, self.side, self.offset, self.name, self.subtype = kind, side, offset, name, subtype
        sides = [] if side is None else [side]
        second = subtype or "side"
        self.param_names = [f"{name}_{n}" for n in kind.param_names] + [f"{second}_{n}" for k in sides for n in k.param_names]
        self.initial_guesses = list(kind.initial_guesses) + [g for k in sides for g in k.initial_guesses]
        self.bounds = list(kind.bounds) + [b for k in sides for b in k.bounds]
        rhs = lambda k: k.latex_formula.strip("$").split("=", 1)[-1].strip()
        self.latex_formula = rf"P_{{{name}}} = \sigma({rhs(kind)})" + ("" if side is None else rf",\ P_{{{subtype or 'ipsi'} | {name}}} = \sigma({rhs(side)})")
        self.params_: Optional[List[float]] = None

    def set_params(self, params: List[float]) -> None:
        self.params_ = list(params)

    def _split(self, params: List[float]) -> Tuple[List[float], List[float]]:
        """The type's and the side's parameters, out of any vector that starts with the rate kernel's and then the types'."""
        n = self.offset + len(self.kind.param_names)
        return list(params[self.offset : n]), list(params[n : self.offset + len(self.param_names)])

    def kinds(self, dataset: PointProcessDataset) -> Tuple[np.ndarray, np.ndarray]:
        """Per event: whether it is of the type (selected), whether it is ipsi (or of the subtype)."""
        second = lambda: np.asarray(dataset.marks["subtype"], bool) if self.subtype else np.asarray(dataset.marks["laterality"]) == IPSI
        return dataset.cached(("bout_types", self.subtype), lambda: (np.asarray(dataset.marks["selected"], bool), second()))

    def log_likelihood(self, dataset: PointProcessDataset, params: List[float]) -> float:
        """Log probability of every bout's type, and of the side of those of the type."""
        _, z, is_type = self.type_terms(dataset, params)
        types = float(np.sum(log_sigmoid(np.where(is_type, z, -z))))
        if self.side is None:
            return types
        _, log_odds, is_ipsi = self.side_terms(dataset, params)
        return types + float(np.sum(log_sigmoid(np.where(is_ipsi, log_odds, -log_odds))))

    def side_terms(self, dataset: PointProcessDataset, params: List[float]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Every bout of the type: (fish, log odds of ipsi, is ipsi)."""
        is_type, is_ipsi = self.kinds(dataset)
        t, m = dataset.event_times[is_type], dataset.event_trials_idx[is_type]
        return dataset.event_fish_idx[is_type], self.side.evaluate(t, m, self._split(params)[1]), is_ipsi[is_type]

    def type_terms(self, dataset: PointProcessDataset, params: List[float]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Every bout: (fish, log odds of the type, is of the type)."""
        z = self.kind.evaluate(dataset.event_times, dataset.event_trials_idx, self._split(params)[0])
        return dataset.event_fish_idx, z, self.kinds(dataset)[0]

    def jax_arrays(self, dataset: PointProcessDataset) -> Arrays:
        """event_arrays, every event's kind, and its fish as one of the type's (a phantom fish, num_fish, for the others)."""
        arrays = event_arrays(dataset)
        is_type, is_ipsi = (pad(k, len(arrays["t"]), False) for k in self.kinds(dataset))
        return Arrays({**arrays, "type": jnp.asarray(is_type), "ipsi": jnp.asarray(is_ipsi),
                       "side_fish": jnp.where(jnp.asarray(is_type), arrays["fish"], dataset.num_fish)}, {"num_fish": dataset.num_fish})

    def jax_type_terms(self, params: jnp.ndarray, a: Arrays) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        return a["fish"], self.kind.evaluate(a["t"], a["trial"], self._split(params)[0]), a["type"]

    def jax_side_terms(self, params: jnp.ndarray, a: Arrays) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        return a["side_fish"], self.side.evaluate(a["t"], a["trial"], self._split(params)[1]), a["ipsi"]

    def jax_log_likelihood(self, params: jnp.ndarray, a: Arrays) -> jnp.ndarray:
        """log_likelihood in JAX."""
        _, z, is_type = self.jax_type_terms(params, a)
        terms = -jnp.logaddexp(0.0, jnp.where(is_type, -z, z))
        if self.side is not None:
            _, log_odds, is_ipsi = self.jax_side_terms(params, a)
            terms = terms + jnp.where(is_type, -jnp.logaddexp(0.0, jnp.where(is_ipsi, -log_odds, log_odds)), 0.0)
        return jnp.sum(jnp.where(a["valid"], terms, 0.0))

    def type_probability(self, t: np.ndarray, trial: np.ndarray) -> np.ndarray:
        return expit(self.kind.evaluate(t, trial, self._split(self.params_)[0]))

    def ipsi_probability(self, t: np.ndarray, trial: np.ndarray) -> np.ndarray:
        """Probability that a bout of the type at (t, trial) is ipsi (or of the subtype)."""
        return expit(self.side.evaluate(t, trial, self._split(self.params_)[1]))

    def draw(self, times: np.ndarray, t_idx: int, rng: np.random.Generator, side_shift: float, type_shift: float) -> dict:
        """Each bout's marks; side_shift is added to the log odds of ipsi, type_shift to those of the type."""
        trial = np.full_like(times, t_idx)
        selected = rng.random(len(times)) < expit(logit(self.type_probability(times, trial)) + type_shift)
        if self.side is None:
            return {"selected": selected, "laterality": np.full(len(times), NONDIRECTIONAL)}
        ipsi = rng.random(len(times)) < expit(logit(self.ipsi_probability(times, trial)) + side_shift)
        if self.subtype:
            return {"selected": selected, "laterality": np.full(len(times), NONDIRECTIONAL), "subtype": selected & ipsi}
        return {"selected": selected, "laterality": np.where(selected, np.where(ipsi, IPSI, CONTRA), NONDIRECTIONAL)}


def subtype_name(model: PointProcess) -> Optional[str]:
    """The subtype of a model of every bout and its type, or of the one under it (None without one)."""
    while not hasattr(model, "types"):
        model = model.base_process
    return model.types.subtype


def with_types(kernel: RateKernel, types: BoutTypes) -> RateKernel:
    """kernel taking the bout types' parameters after its own, unused: the ground process's methods take the whole parameter vector."""
    n = len(kernel.param_names)
    return replace(
        kernel, name=f"{kernel.name} (bout types: {types.kind.name}" + ("" if types.side is None else f" | {types.side.name}") + ")",
        func=lambda t, trial, p: kernel.func(t, trial, p[:n]),
        integral_func=None if kernel.integral_func is None else (lambda a, b, trial, p: kernel.integral_func(a, b, trial, p[:n])),
        param_names=kernel.param_names + types.param_names,
        initial_guesses=list(kernel.initial_guesses) + types.initial_guesses,
        bounds=list(kernel.bounds) + types.bounds,
    )


def type_rate(types: BoutTypes, total: np.ndarray, dataset: PointProcessDataset, side: Optional[int], mark: str) -> np.ndarray:
    """
    Rate of one kind of bout out of total (trial x time bin): by side (mark laterality: type_share), of the type
    or not (mark selected), of the subtype or not (mark subtype).
    """
    if side is None:
        return total
    t, m = dataset.t_centers[None, :], np.arange(dataset.num_trials)[:, None]
    p_type = types.type_probability(t, m)
    if mark != "laterality":
        p = p_type * types.ipsi_probability(t, m) if mark == "subtype" else p_type
        return total * (p if side else 1 - p)
    return total * type_share(p_type, types.ipsi_probability(t, m), side)


class _Typed:
    """
    A GroundRenewalProcess whose marks are BoutTypes (types, their parameters ending at _n_types): every
    bout one renewal process (kernel, recovery renewal_kernel), and its marks. gain_on_drive: the gain
    wrappers take the whole rate as driven (the same model, without bursts), for what needs a driven rate:
    engagement, an active state.
    """

    def _build(self, kernel: RateKernel, types: BoutTypes, renewal_kernel: RenewalKernel, integration_dt: float, gain_on_drive: bool) -> None:
        PointProcess.__init__(self, integration_dt)
        self._gain_on_drive, self.types, self._kernel = gain_on_drive, types, kernel
        self.type_name = types.name
        self._n_types = len(kernel.param_names) + len(types.param_names)
        self.ground = RenewalProcess(with_types(kernel, types), renewal_kernel, integration_dt=integration_dt)
        self.param_names, self.initial_guesses, self.bounds = self.ground.param_names, self.ground.initial_guesses, self.ground.bounds

    def latex_with_gain(self, gain: str) -> str:
        rhs = self._kernel.latex_formula.strip("$").split("=", 1)[-1].strip()
        return "$" + r";\ ".join([rf"\lambda = \rho(\Delta t_b)\,{gain}\lambda_{{all}}", rf"\lambda_{{all}} = {rhs}", self.types.latex_formula]
                                 + self.ground.history_latex()[:1]) + "$"

    def set_params(self, params: np.ndarray) -> None:
        super().set_params(params)
        self.types.set_params(self.params_)

    def _mark_log_likelihood(self, dataset: PointProcessDataset, params: List[float]) -> float:
        return self.types.log_likelihood(dataset, list(params[: self._n_types]))

    def _jax_mark_log_likelihood(self, params: jnp.ndarray, a: Arrays) -> jnp.ndarray:
        return self.types.jax_log_likelihood(params[: self._n_types], a["marks"])

    def _mark_arrays(self, dataset: PointProcessDataset) -> Arrays:
        return self.types.jax_arrays(dataset)

    @property
    def gain_scales_drive_only(self) -> bool:
        return self._gain_on_drive

    def _constants(self) -> Tuple:
        return self._gain_on_drive, *super()._constants()  # the wrappers compile another likelihood for each

    def type_terms(self, dataset: PointProcessDataset, params: List[float]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        return self.types.type_terms(dataset, list(params[: self._n_types]))

    def jax_type_terms(self, params: jnp.ndarray, a: Arrays) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        return self.types.jax_type_terms(params[: self._n_types], a["marks"])

    def type_probability(self, t: np.ndarray, trial: np.ndarray) -> np.ndarray:
        return self.types.type_probability(t, trial)

    def side_terms(self, dataset: PointProcessDataset, params: List[float]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Every bout of the type: (fish, log odds of its side or subtype, is ipsi or of the subtype)."""
        return self.types.side_terms(dataset, list(params[: self._n_types]))

    def jax_side_terms(self, params: jnp.ndarray, a: Arrays) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        return self.types.jax_side_terms(params[: self._n_types], a["marks"])

    def compute_expected_rate(self, dataset: PointProcessDataset, side: Optional[int] = None, mark: str = "laterality") -> np.ndarray:
        """Rate of all bouts (None) or of one kind (type_rate), given each stream's observed bouts."""
        return type_rate(self.types, self.ground.compute_expected_rate(dataset), dataset, side, mark)

    def simulate_stream(
        self, dataset: PointProcessDataset, t_idx: int, gain: Union[float, np.ndarray], rng: np.random.Generator,
        others: Optional[np.ndarray] = None, side_shift: float = 0.0, type_shift: float = 0.0,
    ) -> Tuple[np.ndarray, dict]:
        """Every bout given those before the window (others), then each one's marks."""
        times = self.ground.simulate_stream(dataset, t_idx, gain, rng, others=others)
        return times, self.types.draw(times, t_idx, rng, side_shift, type_shift)


class MarkedRenewalProcess(_Typed, SidedRenewalProcess):
    """
    lambda(t, m) = rho(t - last bout) * kernel(t, m) for every bout, each one a turn with probability
    sigmoid(z_turn(t, m)), ipsi with probability sigmoid(z_side(t, m)) if a turn: a SidedRenewalProcess
    whose ground process counts every bout and whose sides are the turns'.
    """

    def __init__(
        self, kernel: RateKernel, turn: RateKernel, side: RateKernel, renewal_kernel: RenewalKernel, integration_dt: float = 0.02, gain_on_drive: bool = False,
        type_name: str = "turn",
    ) -> None:
        """type_name: what the sided bouts are, e.g. turn, or swim when every swim has a side (OKR)."""
        self._build(kernel, BoutTypes(turn, side, len(kernel.param_names), type_name), renewal_kernel, integration_dt, gain_on_drive)
        self.sides, self._n_sides = self.types, self._n_types
        self.name = f"MarkedRenewal[{kernel.name}, history: {renewal_kernel.name}, {type_name}s: {turn.name}, sides: {side.name}]"
        self.latex_formula = self.latex_with_gain("")


class TypedRenewalProcess(_Typed, GroundRenewalProcess):
    """
    lambda(t, m) = rho(t - last bout) * kernel(t, m) for every bout, each one of the type (type_name) with probability
    sigmoid(z(t, m)); subtype (name, log odds): a bout of the type also of the subtype with probability sigmoid(z_sub(t, m)).
    """

    def __init__(
        self, kernel: RateKernel, kind: RateKernel, renewal_kernel: RenewalKernel, type_name: str, integration_dt: float = 0.02, gain_on_drive: bool = False,
        subtype: Optional[Tuple[str, RateKernel]] = None,
    ) -> None:
        sub_name, sub = subtype or (None, None)
        self._build(kernel, BoutTypes(kind, sub, len(kernel.param_names), type_name, sub_name), renewal_kernel, integration_dt, gain_on_drive)
        self.name = f"TypedRenewal[{kernel.name}, history: {renewal_kernel.name}, {type_name}: {kind.name}" + ("" if sub is None else f", {sub_name}: {sub.name}") + "]"
        self.latex_formula = self.latex_with_gain("")


class TypedPoissonProcess(PoissonProcess):
    """lambda(t, m) = kernel(t, m) for every bout, independent of the others; each one of the type (type_name) with probability sigmoid(z(t, m))."""

    def __init__(self, kernel: RateKernel, kind: RateKernel, type_name: str, integration_dt: float = 0.02, side: Optional[RateKernel] = None) -> None:
        self.types = BoutTypes(kind, side, len(kernel.param_names), type_name)
        self.type_name = type_name
        super().__init__(with_types(kernel, self.types), integration_dt)
        self.name = f"TypedPoisson[{kernel.name}, {type_name}: {kind.name}]"
        rhs = kernel.latex_formula.strip("$").split("=", 1)[-1].strip()
        self.latex_formula = rf"$\lambda_{{all}} = {rhs};\ {self.types.latex_formula}$"

    def set_params(self, params: np.ndarray) -> None:
        super().set_params(params)
        self.types.set_params(self.params_)

    def _nll(self, params: List[float], dataset: PointProcessDataset) -> float:
        return super()._nll(params, dataset) - self.types.log_likelihood(dataset, params)

    def jax_arrays(self, dataset: PointProcessDataset) -> Arrays:
        return Arrays({"ground": super().jax_arrays(dataset), "marks": self.types.jax_arrays(dataset)}, {})

    def jax_stream_terms(self, params: jnp.ndarray, a: Arrays) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        log_rates, n, expected = super().jax_stream_terms(params, a["ground"])
        return log_rates + self.types.jax_log_likelihood(params, a["marks"]), n, expected

    def stream_likelihood_terms(self, dataset: PointProcessDataset, params: List[float]) -> Tuple[float, np.ndarray, np.ndarray]:
        log_rates, n, expected = super().stream_likelihood_terms(dataset, params)
        return log_rates + self.types.log_likelihood(dataset, params), n, expected

    def mixed_effects_likelihood_terms(self, dataset: PointProcessDataset, params: List[float]) -> Tuple[float, np.ndarray, np.ndarray]:
        log_rates, n, expected = super().mixed_effects_likelihood_terms(dataset, params)
        return log_rates + self.types.log_likelihood(dataset, params), n, expected

    def type_terms(self, dataset: PointProcessDataset, params: List[float]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        return self.types.type_terms(dataset, params)

    def jax_type_terms(self, params: jnp.ndarray, a: Arrays) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        return self.types.jax_type_terms(params, a["marks"])

    def type_probability(self, t: np.ndarray, trial: np.ndarray) -> np.ndarray:
        return self.types.type_probability(t, trial)

    def compute_expected_rate(self, dataset: PointProcessDataset, side: Optional[int] = None, mark: str = "laterality") -> np.ndarray:
        return type_rate(self.types, super().compute_expected_rate(dataset), dataset, side, mark)

    def simulate_stream(
        self, dataset: PointProcessDataset, t_idx: int, gain: float, rng: np.random.Generator, side_shift: float = 0.0, type_shift: float = 0.0,
    ) -> Tuple[np.ndarray, dict]:
        """Every bout, then each one's marks."""
        times = super().simulate_stream(dataset, t_idx, gain, rng)
        return times, self.types.draw(times, t_idx, rng, side_shift, type_shift)


class MarkedPoissonProcess(TypedPoissonProcess):
    """lambda(t, m) = kernel(t, m) for every bout, independent of the others; the bout types as in MarkedRenewalProcess."""

    def __init__(self, kernel: RateKernel, turn: RateKernel, side: RateKernel, integration_dt: float = 0.02, type_name: str = "turn") -> None:
        super().__init__(kernel, turn, type_name, integration_dt, side)
        self.sides = self.types
        self.name = f"MarkedPoisson[{kernel.name}, {type_name}s: {turn.name}, sides: {side.name}]"

    def side_terms(self, dataset: PointProcessDataset, params: List[float]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        return self.types.side_terms(dataset, params)

    def jax_side_terms(self, params: jnp.ndarray, a: Arrays) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        return self.types.jax_side_terms(params, a["marks"])

    def ipsi_probability(self, t: np.ndarray, trial: np.ndarray) -> np.ndarray:
        return self.types.ipsi_probability(t, trial)


class _TypeEffect:
    """
    A fish effect on the base's bout type, v_f ~ N(0, s^2) ('s_<type>') on its log odds (as SideFrailty's u_f on
    those of ipsi), by Gauss-Hermite quadrature: independent of the gains and the side preference, so B and z_type
    describe the typical fish (v = 0) and the type shares this model reports average over v. For Frailty classes.
    """

    def _add_type_effect(self, s_init: float, tag: str, plain: str, n_nodes: int = 15) -> None:
        """tag: the name's part for the wrapper with the effect, plain: without it (starts_from)."""
        self._type_idx, self._tag, self._plain = len(self.param_names), tag, plain
        self.param_names = self.param_names + [f"s_{type_name(self.base_process)}"]
        self.initial_guesses = self.initial_guesses + [s_init]
        self.bounds = self.bounds + [(1e-3, 5.0)]
        nodes, weights = np.polynomial.hermite_e.hermegauss(n_nodes)
        self._type_nodes, self._type_log_weights = nodes, np.log(weights / weights.sum())
        self._type_mode = np.zeros(0)
        self.name = self.name.replace(plain, tag, 1)
        name = type_name(self.base_process)
        self.latex_formula = self.latex_formula.removesuffix("$") + rf",\ P_{{{name}}} = \sigma(z_{{{name}}} + v_f),\ v_f\sim N(0,s_{{{name}}}^2)$"

    def _constants(self) -> Tuple:
        return len(self._type_nodes), *super()._constants()

    @property
    def starts_from(self) -> Optional[str]:
        """With engagement, an active state or a ceiling, as the wrapper without the effect; else that wrapper."""
        return super().starts_from if (self.engagement or self.active_state or self.ceiling) else self.name.replace(self._tag, self._plain, 1)

    def _nll(self, params: List[float], dataset: PointProcessDataset) -> float:
        fish, log_odds, is_type = self.base_process.type_terms(dataset, self._base_params(params))
        types, self._type_mode = log_binary_mixture(
            dataset, fish, log_odds, is_type, params[self._type_idx], self._type_mode, self._type_nodes, self._type_log_weights)
        return super()._nll(params, dataset) - float(np.sum(types))

    def jax_nll(self, params: jnp.ndarray, a: Arrays) -> jnp.ndarray:
        fish, log_odds, is_type = self.base_process.jax_type_terms(params[: self._n_base], a["base"])
        types = gains_jax.side_mixture(fish, log_odds, is_type, params[self._type_idx], a["num_fish"],
                                       jnp.asarray(self._type_nodes), jnp.asarray(self._type_log_weights))
        return super().jax_nll(params, a) - jnp.sum(types)

    def type_at_nodes(self, t: np.ndarray, trial: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Probability that a bout is of the type at each quadrature node of v_f (last axis), and the nodes' weights."""
        z = logit(self.base_process.type_probability(t, trial))
        return expit(z[..., None] + self.params_[self._type_idx] * self._type_nodes), np.exp(self._type_log_weights)

    def type_probability(self, t: np.ndarray, trial: np.ndarray) -> np.ndarray:
        """Probability that a bout is of the type, averaged over fish."""
        q, w = self.type_at_nodes(t, trial)
        return q @ w

    def _fish_type_probability(self, t: np.ndarray, trial: int, fish: int) -> np.ndarray:
        """Probability that a fish's bout at t is of the type, at its posterior shift (mode, 0 before a NumPy fit)."""
        shift = self._type_mode[fish] if len(self._type_mode) > fish else 0.0
        return expit(logit(self.base_process.type_probability(t, trial)) + shift)

    def _fish_draws(
        self, num_fish: int, rng: np.random.Generator, dataset: Optional[PointProcessDataset] = None, latent: Optional[np.ndarray] = None,
        gains: Optional[np.ndarray] = None,
    ) -> list:
        """The wrapper's draws per fish, each with its type shift v last."""
        draws = super()._fish_draws(num_fish, rng, dataset, latent, gains)
        shifts = rng.normal(0.0, self.params_[self._type_idx], num_fish)
        return [(*draw, v) if isinstance(draw, tuple) else (draw, v) for draw, v in zip(draws, shifts)]


class TurnSideFrailty(_TypeEffect, SideFrailty):
    """SideFrailty of MarkedRenewalProcess with fish that differ in how often their bouts are turns (_TypeEffect: s_turn)."""

    def __init__(self, base_process: PointProcess, s_turn_init: float = 0.5, **side_frailty: object) -> None:
        super().__init__(base_process, **side_frailty)
        self._add_type_effect(s_turn_init, "TurnSideMixedEffects", "SideMixedEffects")

    def compute_expected_rate(self, dataset: PointProcessDataset, side: Optional[int] = None) -> np.ndarray:
        if self.uses_history or side is None:
            return super().compute_expected_rate(dataset, side)
        t, m = dataset.t_centers[None, :], np.arange(dataset.num_trials)[:, None]
        return super().compute_expected_rate(dataset) * type_share(self.type_probability(t, m), self.ipsi_probability(t, m), side)

    def side_share_cv2(self, dataset: PointProcessDataset, side: int) -> np.ndarray:
        """Squared CV across fish of the share of all bouts that are turns to one side: their side preference's and turn propensity's, independent."""
        q, w = self.type_at_nodes(dataset.t_centers[None, :], np.arange(dataset.num_trials)[:, None])
        return (1 + super().side_share_cv2(dataset, side)) * (q**2 @ w) / (q @ w) ** 2 - 1

    def simulate_stream(self, dataset: PointProcessDataset, t_idx: int, draw: Tuple[float, float, float], rng: np.random.Generator, **history: np.ndarray) -> Tuple[np.ndarray, dict]:
        gain, u, v = draw
        return Frailty.simulate_stream(self, dataset, t_idx, gain, rng, side_shift=u, type_shift=v, **history)


class TypeFrailty(_TypeEffect, Frailty):
    """Frailty of TypedRenewalProcess (fish gain g_f, Gamma by default) with fish that differ in how often their bouts are of the type (_TypeEffect)."""

    def __init__(self, base_process: PointProcess, r_init: float = 5.0, s_init: float = 0.5, gains: Optional[GainFamily] = None, **frailty: object) -> None:
        super().__init__(base_process, gains or GammaFamily(r_init), **frailty)
        self._add_type_effect(s_init, "TypeMixedEffects", "MixedEffects")

    def simulate_stream(self, dataset: PointProcessDataset, t_idx: int, draw: Tuple[float, float], rng: np.random.Generator, **history: np.ndarray) -> Tuple[np.ndarray, dict]:
        gain, v = draw
        return super().simulate_stream(dataset, t_idx, gain, rng, type_shift=v, **history)


class SubtypeFrailty(TypeFrailty):
    """
    TypeFrailty of a TypedRenewalProcess with a subtype, with fish that also differ in how often their bouts of the
    type are of the subtype: w_f ~ N(0, s^2) ('s_<subtype>') on its log odds, independent of the gains and of v_f
    (log_binary_mixture, as SideFrailty's u_f on the log odds of ipsi).
    """

    def __init__(self, base_process: PointProcess, s_subtype_init: float = 1.0, **type_frailty: object) -> None:
        super().__init__(base_process, **type_frailty)
        self._subtype_idx, self._subtype_mode = len(self.param_names), np.zeros(0)
        subtype = base_process.types.subtype
        self.param_names = self.param_names + [f"s_{subtype}"]
        self.initial_guesses = self.initial_guesses + [s_subtype_init]
        self.bounds = self.bounds + [(1e-3, 5.0)]
        self.name = self.name.replace("TypeMixedEffects", "SubtypeMixedEffects", 1)
        self.latex_formula = self.latex_formula.removesuffix("$") + rf",\ P_{{{subtype}}} = \sigma(z_{{{subtype}}} + w_f),\ w_f\sim N(0,s_{{{subtype}}}^2)$"

    @property
    def starts_from(self) -> Optional[str]:
        """As the same model without the effect on the subtype."""
        return self.name.replace("SubtypeMixedEffects", "TypeMixedEffects", 1)

    def _nll(self, params: List[float], dataset: PointProcessDataset) -> float:
        fish, log_odds, is_subtype = self.base_process.side_terms(dataset, self._base_params(params))
        subtypes, self._subtype_mode = log_binary_mixture(
            dataset, fish, log_odds, is_subtype, params[self._subtype_idx], self._subtype_mode, self._type_nodes, self._type_log_weights)
        return super()._nll(params, dataset) - float(np.sum(subtypes))

    def jax_nll(self, params: jnp.ndarray, a: Arrays) -> jnp.ndarray:
        fish, log_odds, is_subtype = self.base_process.jax_side_terms(params[: self._n_base], a["base"])
        subtypes = gains_jax.side_mixture(fish, log_odds, is_subtype, params[self._subtype_idx], a["num_fish"],
                                          jnp.asarray(self._type_nodes), jnp.asarray(self._type_log_weights))
        return super().jax_nll(params, a) - jnp.sum(subtypes)

    def subtype_at_nodes(self, t: np.ndarray, trial: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Probability that a bout of the type is of the subtype at each quadrature node of w_f (last axis), and the nodes' weights."""
        z = logit(self.base_process.types.ipsi_probability(t, trial))
        return expit(z[..., None] + self.params_[self._subtype_idx] * self._type_nodes), np.exp(self._type_log_weights)

    def subtype_probability(self, t: np.ndarray, trial: np.ndarray) -> np.ndarray:
        """Probability that a bout of the type is of the subtype, averaged over fish."""
        q, w = self.subtype_at_nodes(t, trial)
        return q @ w

    def _fish_draws(
        self, num_fish: int, rng: np.random.Generator, dataset: Optional[PointProcessDataset] = None, latent: Optional[np.ndarray] = None,
        gains: Optional[np.ndarray] = None,
    ) -> list:
        """TypeFrailty's draws per fish, each with its subtype shift w last."""
        draws = super()._fish_draws(num_fish, rng, dataset, latent, gains)
        return [(*draw, w) for draw, w in zip(draws, rng.normal(0.0, self.params_[self._subtype_idx], num_fish))]

    def simulate_stream(self, dataset: PointProcessDataset, t_idx: int, draw: Tuple[float, float, float], rng: np.random.Generator, **history: np.ndarray) -> Tuple[np.ndarray, dict]:
        gain, v, w = draw
        return Frailty.simulate_stream(self, dataset, t_idx, gain, rng, type_shift=v, side_shift=w, **history)


class TypeView(SideView):
    """The bouts of a model of every bout that are of its type (mark selected) or of its subtype (mark subtype), or not, with what the rate plots read."""

    def __init__(self, model: PointProcess, selected: bool, template: Optional[PointProcessDataset] = None, mark: str = "selected") -> None:
        super().__init__(model, int(selected), template)
        self.mark = mark
        self.name = f"{model.name} ({(type_name(model) if mark == 'selected' else subtype_name(model)) if selected else 'other'})"

    def compute_expected_rate(self, dataset: PointProcessDataset) -> np.ndarray:
        return self.model.compute_expected_rate(self._both_sides(dataset), side=self.side, mark=self.mark)

    def conditional_rate(self, dataset: PointProcessDataset) -> Optional[np.ndarray]:
        return None

    def simulated_rate(self, dataset: PointProcessDataset, gains: Optional[np.ndarray] = None) -> np.ndarray:
        return self.model.simulated_rate(self._both_sides(dataset), side=self.side, gains=gains, mark=self.mark)
