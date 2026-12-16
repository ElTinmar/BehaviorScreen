"""
Every bout as one renewal process, each of one of several sided bout types or none, asked in order: of the first
type (e.g. J-turns) or not; if not, of the second (routine turns) or not; and so on; a bout of a type then ipsi
or contra. Any categorical distribution of the marks can be written so; the order picks what the parameters mean:
the first type's log odds are its share of all bouts, a later type's its share of the bouts of no earlier type. With memory, a bout of the first type makes
the next ones more likely of it for a while (hunting sequences): its log odds get A p(time since the last one;
t_peak, k = 1). With side memory, a bout of the first type pulls the next ones of it to its side: their ipsi log
odds get +-A_s p(time since it; t_peak_s, 1) (+ after an ipsi one). With interval, each type's log odds also follow
the time since the bout before, of any type: beta log(gap / REF_GAP_S) (e.g. routine turns after long pauses).
Each bout's marks are then conditioned on the earlier ones, so the likelihood stays exact; these terms count the
window's bouts only.

TypedSidesProcess: the renewal process and the marks; TypedSidesFrailty: its fish gain and fish effects on the log
odds of chosen levels (each a mixture of its own, log_binary_mixture).
"""
from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy.special import expit

from . import gains_jax
from .backend import Arrays, jnp, pad, xp
from .dataset import PointProcessDataset
from .frailty import Frailty, GammaFamily, GainFamily, log_binary_mixture, log_sigmoid
from .kernel_shapes import peak_normalized_pulse
from .point_process import PointProcess
from .poisson_process import RateKernel, event_arrays
from .renewal_process import RenewalKernel, RenewalProcess
from .sided_process import CONTRA, IPSI, NONDIRECTIONAL, SIDE_NAMES, GroundRenewalProcess, SideView

NO_CATEGORY = -1  # the category of a simulated bout of no type
MEMORY_GUESSES, MEMORY_BOUNDS = [1.0, 0.22], [(-5.0, 10.0), (0.05, 2.0)]
REF_GAP_S = 0.5  # gap since the bout before at which the interval term is 0


@dataclass
class SidedType:
    """A bout type of a TypedSides: its name, its categories (codes of the dataset's category mark), the log odds of being of it and of ipsi."""
    name: str
    categories: Tuple[int, ...]
    kind: RateKernel
    side: RateKernel


class TypedSides:
    """
    The marks of a TypedSidesProcess: per level k, the log odds of type k among the bouts of no earlier type (key
    "<name>") and of ipsi among those of type k ("<name>_side"). Its methods take the parameters of the rate kernel
    first (offset of them), then its own.
    """

    def __init__(self, types: Sequence[SidedType], offset: int, memory: bool = False, side_memory: bool = False, interval: bool = False) -> None:
        self.types, self.offset = list(types), offset
        self.memory, self.side_memory, self.interval = memory, side_memory, interval
        self.kernels = {key: kernel for t in self.types for key, kernel in [(t.name, t.kind), (f"{t.name}_side", t.side)]}
        first = self.types[0].name
        extras = ([(f"{first}_memory_A", MEMORY_GUESSES[0], MEMORY_BOUNDS[0]), (f"{first}_memory_t_peak", MEMORY_GUESSES[1], MEMORY_BOUNDS[1])] if memory else []) \
            + ([(f"{first}_side_memory_A", 0.5, MEMORY_BOUNDS[0]), (f"{first}_side_memory_t_peak", 0.3, MEMORY_BOUNDS[1])] if side_memory else []) \
            + ([(f"{t.name}_interval", 0.0, (-5.0, 5.0)) for t in self.types] if interval else [])
        self.extra_names = [name for name, _, _ in extras]
        self.param_names = [f"{key}_{n}" for key, k in self.kernels.items() for n in k.param_names] + self.extra_names
        self.initial_guesses = [g for k in self.kernels.values() for g in k.initial_guesses] + [g for _, g, _ in extras]
        self.bounds = [b for k in self.kernels.values() for b in k.bounds] + [b for _, _, b in extras]
        self.constants = (memory, side_memory, interval, tuple(t.categories for t in self.types),
                          *(c for k in self.kernels.values() for c in k.constants))  # PointProcess._constants
        self.params_: Optional[List[float]] = None

    def set_params(self, params: List[float]) -> None:
        self.params_ = list(params)

    def _split(self, params: Sequence[float]) -> Tuple[Dict[str, Sequence[float]], Dict[str, float]]:
        """Each kernel's parameters and the extra terms' by name, out of a vector that starts with the rate kernel's and then the types'."""
        out, i = {}, self.offset
        for key, kernel in self.kernels.items():
            out[key], i = params[i : i + len(kernel.param_names)], i + len(kernel.param_names)
        return out, dict(zip(self.extra_names, params[i:]))

    def marks(self, dataset: PointProcessDataset) -> Dict[str, np.ndarray]:
        """
        Per event: its level (index of its type, -1 none), whether ipsi, and its history: the time since the stream's
        last earlier bout of the first type (lag) and that bout's side (side_sign, +1 ipsi, -1 contra), and the time
        since the bout before (gap); NaN (side_sign 0) where there is none.
        """

        def compute() -> Dict[str, np.ndarray]:
            category = np.asarray(dataset.marks["category"])
            level = np.full(len(category), -1)
            for k, t in enumerate(self.types):
                level[(level < 0) & np.isin(category, t.categories)] = k
            ipsi = np.asarray(dataset.marks["laterality"]) == IPSI
            stream = dataset.event_fish_idx * dataset.num_trials + dataset.event_trials_idx
            order = np.lexsort((dataset.event_times, stream))
            t, first = dataset.event_times[order], level[order] == 0
            by = lambda values: pd.Series(values).groupby(stream[order])
            last = pd.DataFrame({"t": np.where(first, t, np.nan), "sign": np.where(first, np.where(ipsi[order], 1.0, -1.0), np.nan)})
            last = last.groupby(stream[order]).shift(1).groupby(stream[order]).ffill()
            history = {"lag": t - last["t"].to_numpy(), "side_sign": last["sign"].fillna(0.0).to_numpy(), "gap": t - by(t).shift(1).to_numpy()}
            out = {key: np.empty(len(level)) for key in history}
            for key, values in history.items():
                out[key][order] = values
            return {"level": level, "ipsi": ipsi, **out}

        return dataset.cached(("typed_sides", tuple(t.categories for t in self.types)), compute)

    @staticmethod
    def _pulse(lag: np.ndarray, A: float, t_peak: float) -> np.ndarray:
        """A p(lag; t_peak, 1), 0 where lag is NaN (no such bout before)."""
        return xp.where(xp.isnan(lag), 0.0, A * peak_normalized_pulse(xp.where(xp.isnan(lag), 1.0, lag), t_peak, 1.0))

    def _history_terms(self, history: Dict[str, np.ndarray], extra: Dict[str, float]) -> Dict[str, np.ndarray]:
        """What the earlier bouts add to each key's log odds (memory, side memory, interval)."""
        first, out = self.types[0].name, {}
        if self.memory:
            out[first] = self._pulse(history["lag"], extra[f"{first}_memory_A"], extra[f"{first}_memory_t_peak"])
        if self.side_memory:
            out[f"{first}_side"] = history["side_sign"] * self._pulse(history["lag"], extra[f"{first}_side_memory_A"], extra[f"{first}_side_memory_t_peak"])
        if self.interval:
            log_gap = xp.where(xp.isnan(history["gap"]), 0.0, xp.log(xp.where(xp.isnan(history["gap"]), REF_GAP_S, history["gap"]) / REF_GAP_S))
            for t in self.types:
                out[t.name] = out.get(t.name, 0.0) + extra[f"{t.name}_interval"] * log_gap
        return out

    @property
    def frequency(self) -> Optional[float]:
        """The frequency of the kernels' oscillation (LogOdds.oscillating), if any."""
        return next((k.constants[0] for k in self.kernels.values() if k.name.startswith("Oscillating")), None)

    def log_odds(self, t: np.ndarray, trial: np.ndarray, history: Dict[str, np.ndarray], params: Sequence[float]) -> Dict[str, np.ndarray]:
        """Every key's log odds at (t, trial) after the earlier bouts' history (marks)."""
        kernels, extra = self._split(params)
        added = self._history_terms(history, extra)
        return {key: kernel.evaluate(t, trial, kernels[key]) + added.get(key, 0.0) for key, kernel in self.kernels.items()}

    def masks(self, level: np.ndarray, ipsi: np.ndarray) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
        """Per key, the events it is asked of and their answers."""
        out = {}
        for k, t in enumerate(self.types):
            out[t.name] = ((level < 0) | (level >= k), level == k)
            out[f"{t.name}_side"] = (level == k, ipsi)
        return out

    def terms(self, dataset: PointProcessDataset, params: Sequence[float]) -> Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Per key: (fish, log odds, answer) of the events it is asked of."""
        m = self.marks(dataset)
        z = self.log_odds(dataset.event_times, dataset.event_trials_idx, m, params)
        return {key: (dataset.event_fish_idx[asked], z[key][asked], answer[asked]) for key, (asked, answer) in self.masks(m["level"], m["ipsi"]).items()}

    def log_likelihood(self, dataset: PointProcessDataset, params: Sequence[float]) -> float:
        return float(sum(np.sum(log_sigmoid(np.where(y, z, -z))) for _, z, y in self.terms(dataset, params).values()))

    def jax_arrays(self, dataset: PointProcessDataset) -> Arrays:
        arrays = event_arrays(dataset)
        n, m = len(arrays["t"]), self.marks(dataset)
        fills = {"level": -1, "ipsi": False, "lag": np.nan, "side_sign": 0.0, "gap": np.nan}
        return Arrays({**arrays, **{key: jnp.asarray(pad(m[key], n, fill)) for key, fill in fills.items()}}, {"num_fish": dataset.num_fish})

    def jax_terms(self, params: jnp.ndarray, a: Arrays) -> Dict[str, Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]]:
        """terms over every (padded) event: the fish of an event not asked, or padded, is the phantom num_fish."""
        z = self.log_odds(a["t"], a["trial"], a, params)
        return {key: (jnp.where(asked & a["valid"], a["fish"], a["num_fish"]), z[key], answer)
                for key, (asked, answer) in self.masks(a["level"], a["ipsi"]).items()}

    def jax_log_likelihood(self, params: jnp.ndarray, a: Arrays) -> jnp.ndarray:
        total = 0.0
        for fish, z, y in self.jax_terms(params, a).values():
            total = total + jnp.sum(jnp.where(fish < a["num_fish"], -jnp.logaddexp(0.0, jnp.where(y, -z, z)), 0.0))
        return total

    def draw(self, times: np.ndarray, t_idx: int, rng: np.random.Generator, shifts: Dict[str, float]) -> dict:
        """Each bout's marks in order (the history terms need the earlier ones); shifts: added to the log odds of their keys."""
        kernels, extra = self._split(self.params_)
        z = {key: kernel.evaluate(times, np.full_like(times, t_idx), kernels[key]) + shifts.get(key, 0.0) for key, kernel in self.kernels.items()}
        category, side = np.full(len(times), NO_CATEGORY), np.full(len(times), NONDIRECTIONAL)
        last_first, sign, previous = np.nan, 0.0, np.nan
        for i, t in enumerate(times):
            added = self._history_terms({"lag": np.array([t - last_first]), "side_sign": np.array([sign]), "gap": np.array([t - previous])}, extra)
            at = lambda key: z[key][i] + float(np.asarray(added.get(key, 0.0)).ravel()[0])
            for k, sided in enumerate(self.types):
                if rng.random() < expit(at(sided.name)):
                    category[i] = sided.categories[0]
                    side[i] = IPSI if rng.random() < expit(at(f"{sided.name}_side")) else CONTRA
                    if k == 0:
                        last_first, sign = t, 1.0 if side[i] == IPSI else -1.0
                    break
            previous = t
        return {"category": category, "laterality": side, "selected": category != NO_CATEGORY}


class TypedSidesProcess(GroundRenewalProcess):
    """lambda(t, m) = rho(t - last bout) * kernel(t, m) for every bout, its marks a TypedSides of types (memory, side memory, interval: TypedSides)."""

    def __init__(
        self, kernel: RateKernel, types: Sequence[SidedType], renewal_kernel: RenewalKernel, memory: bool = False,
        side_memory: bool = False, interval: bool = False, integration_dt: float = 0.02, gain_on_drive: bool = False,
    ) -> None:
        PointProcess.__init__(self, integration_dt)
        self.typed_sides, self._gain_on_drive = TypedSides(types, len(kernel.param_names), memory, side_memory, interval), gain_on_drive
        self._n_marks = len(kernel.param_names) + len(self.typed_sides.param_names)
        n = len(kernel.param_names)
        with_marks = replace(
            kernel, func=lambda t, trial, p: kernel.func(t, trial, p[:n]),
            integral_func=None if kernel.integral_func is None else (lambda a, b, trial, p: kernel.integral_func(a, b, trial, p[:n])),
            param_names=kernel.param_names + self.typed_sides.param_names, initial_guesses=list(kernel.initial_guesses) + self.typed_sides.initial_guesses,
            bounds=list(kernel.bounds) + self.typed_sides.bounds,
        )
        self.ground = RenewalProcess(with_marks, renewal_kernel, integration_dt=integration_dt)
        self.param_names, self.initial_guesses, self.bounds = self.ground.param_names, self.ground.initial_guesses, self.ground.bounds
        types_name = ", ".join(f"{t.name}: {t.kind.name} | {t.side.name}" for t in types)
        terms = [f"{types[0].name} memory"] * memory + [f"{types[0].name} side memory"] * side_memory + ["interval"] * interval
        self.name = f"TypedSides[{kernel.name}, history: {renewal_kernel.name}, {', '.join([types_name, *terms])}]"
        rhs = kernel.latex_formula.strip("$").split("=", 1)[-1].strip()
        self.latex_formula = rf"$\lambda = \rho(\Delta t_b)\,\lambda_{{all}},\ \lambda_{{all}} = {rhs}$"

    def set_params(self, params: np.ndarray) -> None:
        super().set_params(params)
        self.typed_sides.set_params(self.params_)

    def _mark_log_likelihood(self, dataset: PointProcessDataset, params: List[float]) -> float:
        return self.typed_sides.log_likelihood(dataset, params[: self._n_marks])

    def _jax_mark_log_likelihood(self, params: jnp.ndarray, a: Arrays) -> jnp.ndarray:
        return self.typed_sides.jax_log_likelihood(params[: self._n_marks], a["marks"])

    def _mark_arrays(self, dataset: PointProcessDataset) -> Arrays:
        return self.typed_sides.jax_arrays(dataset)

    def mark_terms(self, dataset: PointProcessDataset, params: List[float]) -> Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        return self.typed_sides.terms(dataset, params[: self._n_marks])

    def jax_mark_terms(self, params: jnp.ndarray, a: Arrays) -> Dict[str, Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]]:
        return self.typed_sides.jax_terms(params[: self._n_marks], a["marks"])

    @property
    def gain_scales_drive_only(self) -> bool:
        return self._gain_on_drive

    def _constants(self) -> Tuple:
        return self._gain_on_drive, *super()._constants()

    def compute_expected_rate(self, dataset: PointProcessDataset) -> np.ndarray:
        return self.ground.compute_expected_rate(dataset)

    def simulate_stream(
        self, dataset: PointProcessDataset, t_idx: int, gain: Union[float, np.ndarray], rng: np.random.Generator,
        others: Optional[np.ndarray] = None, shifts: Optional[Dict[str, float]] = None,
    ) -> Tuple[np.ndarray, dict]:
        """Every bout given those before the window (others), then each one's marks in order."""
        times = self.ground.simulate_stream(dataset, t_idx, gain, rng, others=others)
        return times, self.typed_sides.draw(times, t_idx, rng, shifts or {})


class TypedSidesFrailty(Frailty):
    """
    Frailty of a TypedSidesProcess (fish gain, Gamma by default) with fish effects on the log odds of its levels:
    effects maps each effect's name to the keys it shifts (e.g. {"JT": ["JT"]}: fish that hunt more or less), each
    u_f ~ N(0, s^2) ('s_<name>'), independent of the gains and of each other, integrated by Gauss-Hermite quadrature.
    """

    def __init__(
        self, base_process: TypedSidesProcess, effects: Dict[str, Sequence[str]], r_init: float = 5.0, s_init: float = 0.5,
        gains: Optional[GainFamily] = None, n_nodes: int = 15, **frailty: object,
    ) -> None:
        super().__init__(base_process, gains or GammaFamily(r_init), **frailty)
        self.effects = {name: list(keys) for name, keys in effects.items()}
        self._effect_idx = {name: len(self.param_names) + i for i, name in enumerate(self.effects)}
        self.param_names = self.param_names + [f"s_{name}" for name in self.effects]
        self.initial_guesses = self.initial_guesses + [s_init] * len(self.effects)
        self.bounds = self.bounds + [(1e-3, 5.0)] * len(self.effects)
        nodes, weights = np.polynomial.hermite_e.hermegauss(n_nodes)
        self._nodes, self._log_weights, self._modes = nodes, np.log(weights / weights.sum()), {name: np.zeros(0) for name in self.effects}
        self.name = self.name.replace("MixedEffects", f"TypedSidesMixedEffects({', '.join(self.effects)})", 1)

    def _constants(self) -> Tuple:
        return len(self._nodes), tuple((name, tuple(keys)) for name, keys in self.effects.items()), *super()._constants()

    def _nll(self, params: List[float], dataset: PointProcessDataset) -> float:
        terms, total = self.base_process.mark_terms(dataset, self._base_params(params)), 0.0
        for name, keys in self.effects.items():
            fish, z, y = (np.concatenate(parts) for parts in zip(*(terms[key] for key in keys)))
            mixture, self._modes[name] = log_binary_mixture(dataset, fish, z, y, params[self._effect_idx[name]], self._modes[name], self._nodes, self._log_weights)
            total += float(np.sum(mixture))
        return super()._nll(params, dataset) - total

    def jax_nll(self, params: jnp.ndarray, a: Arrays) -> jnp.ndarray:
        terms, total = self.base_process.jax_mark_terms(params[: self._n_base], a["base"]), 0.0
        for name, keys in self.effects.items():
            fish, z, y = (jnp.concatenate(parts) for parts in zip(*(terms[key] for key in keys)))
            total = total + jnp.sum(gains_jax.side_mixture(fish, z, y, params[self._effect_idx[name]], a["num_fish"], jnp.asarray(self._nodes), jnp.asarray(self._log_weights)))
        return super().jax_nll(params, a) - total

    def _fish_draws(
        self, num_fish: int, rng: np.random.Generator, dataset: Optional[PointProcessDataset] = None, latent: Optional[np.ndarray] = None,
        gains: Optional[np.ndarray] = None,
    ) -> list:
        """Frailty's draws per fish, each with its shift per key of the effects."""
        draws = super()._fish_draws(num_fish, rng, dataset, latent, gains)
        shifts = {name: rng.normal(0.0, self.params_[self._effect_idx[name]], num_fish) for name in self.effects}
        return [(draw, {key: shifts[name][f] for name, keys in self.effects.items() for key in keys}) for f, draw in enumerate(draws)]

    def simulate_stream(self, dataset: PointProcessDataset, t_idx: int, draw: Tuple[float, Dict[str, float]], rng: np.random.Generator, **history: np.ndarray) -> Tuple[np.ndarray, dict]:
        gain, shifts = draw
        return super().simulate_stream(dataset, t_idx, gain, rng, shifts=shifts, **history)


def type_side_selections(types: Sequence[SidedType]) -> List[Tuple[str, Dict[str, Union[int, Tuple[int, ...]]]]]:
    """Each type and side ("JT_ipsi", ...) and the bouts of no type ("other"), with the marks that select their bouts, observed or simulated."""
    return [(f"{t.name}_{side_name}", {"category": t.categories, "laterality": side}) for t in types for side, side_name in SIDE_NAMES.items()] \
        + [("other", {"selected": 0})]


class TypedSideView(SideView):
    """The bouts of a TypedSidesProcess model of one type and side, or of no type (type_side_selections), with what the rate plots read: simulated, as the marks depend on the bouts before (memory)."""

    def __init__(self, model: PointProcess, label: str, criteria: Dict[str, Union[int, Tuple[int, ...]]], template: Optional[PointProcessDataset] = None) -> None:
        super().__init__(model, NONDIRECTIONAL, template)
        self.criteria, self.name = criteria, f"{model.name} ({label.replace('_', ' ')})"

    @property
    def uses_history(self) -> bool:
        return True

    def conditional_rate(self, dataset: PointProcessDataset) -> Optional[np.ndarray]:
        return None

    def simulated_rate(self, dataset: PointProcessDataset, gains: Optional[np.ndarray] = None) -> np.ndarray:
        return self.model.simulated_rate(self._both_sides(dataset), gains=gains, criteria=self.criteria)
