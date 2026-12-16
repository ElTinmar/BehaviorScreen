from collections import defaultdict
from dataclasses import dataclass
from typing import ClassVar, Dict, List, Optional, Tuple, Union

import jax
import numpy as np

from scipy.integrate import trapezoid

from .backend import Arrays, jnp, pad, padded, segment_sum, xp
from .dataset import PointProcessDataset
from .point_process import CompetingStream, PointProcess, thin, thin_competing
from .kernel_shapes import peak_normalized_pulse
from .lag_kernel import LagKernel
from .poisson_process import RateKernel

ACTIVE_CELL_S = 0.25  # a within-trial state's step (frailty.ActiveState): it switches at the edges of these cells


def active_cells(duration_s: float) -> int:
    """Cells of ACTIVE_CELL_S in a trial (the last one possibly shorter)."""
    return int(np.ceil(duration_s / ACTIVE_CELL_S - 1e-9))


@dataclass(frozen=True)
class RenewalKernel(LagKernel):
    """
    Multiplicative modulation rho(lag) >= 0 by the time since the stream's
    last event: suppressive (refractory), facilitating or bump-shaped. As a
    RenewalProcess excitation: an added rate, relative to the stimulus-driven one if relative.
    """

    relative: bool = False


class RenewalKernelFactory:

    @staticmethod
    def weibull_recovery() -> RenewalKernel:
        """
        rho(lag) = 1 - exp(-(lag / tau_r)^k): rho(0) = 0, recovering to 1 more sharply the
        larger k (exponential at k = 1), so intervals between bouts are more regular.
        """

        def _func(lag: np.ndarray, params: List[float]) -> np.ndarray:
            tau_r, k = params
            positive = lag > 0
            return xp.where(positive, 1.0 - xp.exp(-xp.power(xp.where(positive, lag, 1.0) / tau_r, k)), 0.0)

        return RenewalKernel(
            name="WeibullRecovery",
            func=_func,
            param_names=["tau_refractory", "k_refractory"],
            initial_guesses=[0.3, 2.0],
            bounds=[(0.001, 30.0), (0.5, 8.0)],
            latex_formula=r"$\rho(\Delta t) = 1 - e^{-(\Delta t/\tau_r)^k}$",
        )

    @staticmethod
    def no_recovery() -> RenewalKernel:
        """rho(lag) = 1: no dependence on the last event, a Poisson process (the reference of a renewal ladder)."""
        return RenewalKernel(name="NoRecovery", func=lambda lag, params: xp.ones_like(lag), param_names=[], initial_guesses=[], bounds=[],
                             latex_formula=r"$\rho(\Delta t) = 1$")

    @staticmethod
    def exponential_excitation() -> RenewalKernel:
        """
        rho(0) = 1 + A_exc, decaying to 1 with time constant tau_exc. A_exc >= 0,
        so it can only facilitate: a test of excitation by the previous event.
        """

        def _func(lag: np.ndarray, params: List[float]) -> np.ndarray:
            A_exc, tau_exc = params
            return 1.0 + A_exc * xp.exp(-lag / tau_exc)

        return RenewalKernel(
            name="ExponentialExcitation",
            func=_func,
            param_names=["A_excitation", "tau_excitation"],
            initial_guesses=[0.5, 0.2],
            bounds=[(0.0, 20.0), (0.02, 5.0)],
            latex_formula=r"$\rho(\Delta t) = 1 + A_{\text{exc}}\, e^{-\Delta t/\tau_{\text{exc}}}$",
        )

    @staticmethod
    def hard_absorption() -> RenewalKernel:
        """
        rho(lag) = 0 for all lag > 0: nothing after a stream's first bout, the survival
        hypothesis as a RenewalKernel, fitted on every event. For streams of at most one
        bout, RenewalProcess(kernel, hard_absorption) has SurvivalProcess(kernel)'s
        likelihood; a later event costs log(1e-300), the floor of RenewalProcess's log
        intensities, where SurvivalProcess drops it. Against the other renewal kernels
        (same events, so AIC compares them), it tests the absorbing assumption.
        """

        def _func(lag: np.ndarray, params: List[float]) -> np.ndarray:
            return xp.zeros_like(lag)

        return RenewalKernel(
            name="HardAbsorption",
            func=_func,
            param_names=[],
            initial_guesses=[],
            bounds=[],
            integral_func=lambda duration, params: 0.0
            * xp.asarray(duration, dtype=float),
            latex_formula=r"$\rho(\Delta t) = 0,\ \Delta t > 0$",
        )

    @staticmethod
    def refractory_delayed_excitation(
        shape_k: float = 2.0,
        tau_refractory_init: float = 0.10,
        excitation_init: float = 1.0,
        pulse_peak_lag_init: float = 0.25,
    ) -> RenewalKernel:
        """
        Smooth refractory recovery plus delayed excitation.

            rho(lag) = 1 - exp(-lag / tau_r)
                    + A_exc * pulse(lag; t_peak, k)

            pulse(lag; t_peak, k)
                = (lag / t_peak)^k
                * exp[k * (1 - lag / t_peak)]

        Properties
        ----------
        rho(0) = 0
            Complete instantaneous suppression.

        rho(lag) can exceed 1
            Delayed facilitation is possible.

        rho(lag) -> 1
            Event rate returns to the baseline rate at long lags.

        ``shape_k`` is fixed to reduce confounding between pulse width, location,
        and amplitude. ``pulse_peak_lag`` is the peak of the pulse component,
        not necessarily the exact maximum of the combined rho function.
        """
        if shape_k <= 0:
            raise ValueError("shape_k must be positive.")

        def _func(lag: np.ndarray, params: List[float]) -> np.ndarray:
            tau_refractory, A_excitation, pulse_peak_lag = params

            recovery = 1.0 - xp.exp(-lag / tau_refractory)

            pulse = peak_normalized_pulse(lag, pulse_peak_lag, shape_k)

            return recovery + A_excitation * pulse

        return RenewalKernel(
            name="RefractoryDelayedExcitation",
            func=_func,
            constants=(shape_k,),
            param_names=[
                "tau_refractory",
                "A_delayed_excitation",
                "pulse_peak_lag",
            ],
            initial_guesses=[
                tau_refractory_init,
                excitation_init,
                pulse_peak_lag_init,
            ],
            bounds=[
                (0.02, 1.0),
                (0.0, 20.0),
                (0.01, 2.0),
            ],
            latex_formula=(
                r"$\rho(\Delta t)=1-e^{-\Delta t/\tau_r}"
                r"+A_{\mathrm{exc}}"
                r"\left(\frac{\Delta t}{t_p}\right)^k"
                r"\exp\left[k\left(1-\frac{\Delta t}{t_p}\right)\right],\ k = " + f"{shape_k:g}$"
            ),
        )

    @staticmethod
    def delayed_excitation(
        shape_k: float = 2.0,
        excitation_init: float = 1.0,
        pulse_peak_lag_init: float = 1.0,
    ) -> RenewalKernel:
        """
        Delayed excitation without an estimated refractory-recovery term:

            rho(lag) = 1 + A_exc * pulse(lag; t_peak, k)

            pulse(lag; t_peak, k)
                = (lag / t_peak)^k
                * exp[k * (1 - lag / t_peak)]

        Properties
        ----------
        rho(0) = 1
            No fitted instantaneous suppression or excitation.

        rho(t_peak) = 1 + A_exc
            The pulse component reaches its maximum at ``t_peak``.

        rho(lag) -> 1
            The process returns to its baseline intensity at long lags.

        ``shape_k`` is fixed to reduce confounding among pulse width, location,
        and amplitude.
        """
        if shape_k <= 0:
            raise ValueError("shape_k must be positive.")

        def _func(lag: np.ndarray, params: List[float]) -> np.ndarray:
            A_excitation, pulse_peak_lag = params

            pulse = peak_normalized_pulse(lag, pulse_peak_lag, shape_k)

            return 1.0 + A_excitation * pulse

        return RenewalKernel(
            name=f"DelayedExcitation(k={shape_k:g})",
            func=_func,
            param_names=[
                "A_delayed_excitation",
                "pulse_peak_lag",
            ],
            initial_guesses=[
                excitation_init,
                pulse_peak_lag_init,
            ],
            bounds=[
                (0.0, 20.0),
                (0.02, 5.0),
            ],
            latex_formula=(
                r"$\rho(\Delta t)="
                r"1+A_{\mathrm{exc}}"
                r"\left(\frac{\Delta t}{t_p}\right)^k"
                r"\exp\left[k\left(1-\frac{\Delta t}{t_p}\right)\right],\ k = " + f"{shape_k:g}$"
            ),
        )


    @staticmethod
    def burst_excitation(
        shape_k: float = 2.0, rate_init: float = 0.5, peak_lag_init: float = 0.4, relative: bool = False
    ) -> RenewalKernel:
        """
        Extra rate after an event, added to the stimulus-driven rate:

            E(lag) = A_burst * pulse(lag; t_peak, k),  pulse(t_peak) = 1

        In Hz, or relative: a multiple of the stimulus-driven rate at that time
        (the bursts follow the stimulus). Either way a fish's gain scales what the
        stimulus drives, not its bursts, so no fish can run away into endless bursts.
        """
        def _func(lag: np.ndarray, params: List[float]) -> np.ndarray:
            A_burst, burst_peak_lag = params
            return A_burst * peak_normalized_pulse(lag, burst_peak_lag, shape_k)

        return RenewalKernel(
            name=f"{'Stimulus' if relative else ''}Burst(k={shape_k:g})",
            relative=relative,
            func=_func,
            param_names=["A_burst", "burst_peak_lag"],
            initial_guesses=[rate_init, peak_lag_init],
            bounds=[(0.0, 20.0), (0.1, 5.0)],  # peaks earlier hide in the refractory period, where they do nothing
            latex_formula=(
                r"$E(\Delta t)=A_{\mathrm{burst}}\,\frac{\Delta t}{t_p}\,e^{1-\Delta t/t_p}$" if shape_k == 1 else
                r"$E(\Delta t)=A_{\mathrm{burst}}\left(\frac{\Delta t}{t_p}\right)^k"
                r"\exp\left[k\left(1-\frac{\Delta t}{t_p}\right)\right],\ k = " + f"{shape_k:g}$"
            ),
        )

    @staticmethod
    def dead_time_delayed_excitation(
        dead_time_s: float,
        shape_k: float = 2.0,
        excitation_init: float = 1.0,
        pulse_peak_lag_init: float = 1.0,
        floor: float = 1e-3,
    ) -> RenewalKernel:
        """
        delayed_excitation with a fixed dead time d after every event:

            rho(lag) = floor                      for lag < d
            rho(lag) = 1 + A_exc * pulse(lag)     for lag >= d

        d is a constant, not a parameter: the likelihood jumps at every
        observed gap as d moves. floor keeps a rare gap shorter than d from
        having zero likelihood.
        """
        excitation = RenewalKernelFactory.delayed_excitation(shape_k, excitation_init, pulse_peak_lag_init)
        return RenewalKernel(
            name=f"DeadTime({dead_time_s:g}s)+{excitation.name}",
            func=lambda lag, params: xp.where(lag < dead_time_s, floor, excitation.func(lag, params)),
            constants=(floor,),
            param_names=excitation.param_names,
            initial_guesses=excitation.initial_guesses,
            bounds=excitation.bounds,
            latex_formula=(
                rf"$\rho(\Delta t)=[\Delta t\geq {dead_time_s:g}]\,("
                + excitation.latex_formula.strip("$").split("=", 1)[1].replace(r",\ k =", r"),\ k =")
                + "$"
            ),
        )


class RenewalProcess(PointProcess):
    """
    Modulated renewal process: a rate kernel of time in trial and trial number
    (as in PoissonProcess), plus optionally a burst rate after each event
    (selected bout), both times a recovery function of the time since the
    stream's last bout of any category or side (dataset.history):

        lambda(t | history) = renewal_kernel(t - t_last bout) * (kernel(t, m) + excitation(t - t_last event))
    (excitation times kernel(t, m) if the excitation is relative)

    The recovery describes refractoriness after any bout; the excitation
    (an absolute rate, e.g. RenewalKernelFactory.burst_excitation), bursts of the
    selected bouts such as hunting sequences of J-turns. Each is absent before the
    first bout or event of a trial. A fish gain scales kernel only
    (gain_scales_drive_only when there is an excitation).
    """

    _CHUNK: ClassVar[int] = 8192 #65536
    _JAX_CHUNK: ClassVar[int] = 65536
    _TABLE_STEPS: ClassVar[int] = 4  # kernel table points per integration step

    def __init__(
        self,
        kernel: RateKernel,
        renewal_kernel: RenewalKernel,
        excitation: Optional[RenewalKernel] = None,
        integration_dt: float = 0.02,
    ) -> None:
        super().__init__(integration_dt)
        self.kernel, self.renewal_kernel, self.excitation = kernel, renewal_kernel, excitation
        parts = [kernel, renewal_kernel] + ([excitation] if excitation is not None else [])
        self.name = f"Renewal rate: {kernel.name}, history: {renewal_kernel.name}" + (
            f", events: {excitation.name}" if excitation is not None else ""
        )
        self.latex_formula = self.latex_with_gain("")
        self.initial_guesses = sum((list(p.initial_guesses) for p in parts), [])
        self.bounds = sum((list(p.bounds) for p in parts), [])
        self.param_names = sum((list(p.param_names) for p in parts), [])

    def latex_with_gain(self, gain: str) -> str:
        """The formula with a gain (LaTeX) on the stimulus-driven rate."""
        rhs = lambda k: k.latex_formula.strip("$").split("=", 1)[-1].strip()
        if self._relative:
            total = rf"\lambda = \rho(\Delta t_b)\,\lambda_{{stim}}\,({gain or 1} + E(\Delta t_e))"
        else:
            excitation = r" + E(\Delta t_e)" if self.excitation is not None else ""
            total = rf"\lambda = \rho(\Delta t_b)\,({gain}\lambda_{{stim}}{excitation})"
        parts = [total, rf"\lambda_{{stim}} = {rhs(self.kernel)}"] + self.history_latex()
        return "$" + r";\ ".join(parts) + "$"

    def history_latex(self) -> List[str]:
        """The recovery and the excitation, each on its own clock (LaTeX, no $)."""
        on = lambda k, clock: k.latex_formula.strip("$").split("=", 1)[-1].strip().replace(r"\Delta t", rf"\Delta t_{clock}")
        parts = [rf"\rho(\Delta t_b) = {on(self.renewal_kernel, 'b')}"]
        if self.excitation is not None:
            parts.append(rf"E(\Delta t_e) = {on(self.excitation, 'e')}")
        parts.append(r"\Delta t_b, \Delta t_e\text{: time since the last bout, the last selected bout}")
        return parts

    @property
    def gain_scales_drive_only(self) -> bool:
        """A fish gain scales the stimulus-driven rate, not the bursts: not a gain on the whole intensity."""
        return self.excitation is not None

    @property
    def _relative(self) -> bool:
        """Bursts as a multiple of the stimulus-driven rate."""
        return self.excitation is not None and self.excitation.relative

    def _split(self, params: List[float]) -> Tuple[List[float], List[float], List[float]]:
        """(rate kernel, renewal kernel, excitation) parameters."""
        a = len(self.kernel.param_names)
        b = a + len(self.renewal_kernel.param_names)
        return list(params[:a]), list(params[a:b]), list(params[b:])

    def _excitation(self, lags: np.ndarray, params_excitation: List[float]) -> np.ndarray:
        """excitation(lag), and 0 without excitation or before the first event (lag NaN)."""
        result = np.zeros(np.shape(lags))
        prior = ~np.isnan(lags)
        if self.excitation is not None:
            result[prior] = self.excitation.evaluate(np.asarray(lags)[prior], params_excitation)
        return result

    def _segment_integrals(
        self, t0: float, t1: float, trial: float, params: List[float], t_bout: Optional[float], t_event: Optional[float]
    ) -> Tuple[float, float]:
        """Integrals over [t0, t1] of the driven and the burst intensity, the last bout at t_bout and the last event at t_event."""
        if t1 <= t0:
            return 0.0, 0.0
        params_base, params_renewal, params_excitation = self._split(params)
        grid = np.arange(t0, t1 + self.integration_dt, self.integration_dt)
        grid[-1] = min(grid[-1], t1)
        rho = np.ones_like(grid) if t_bout is None else self.renewal_kernel.evaluate(grid - t_bout, params_renewal)
        drive = rho * self.kernel.evaluate(grid, np.full_like(grid, trial), params_base)
        burst = (drive if self._relative else rho) * (self._excitation(grid - t_event, params_excitation) if t_event is not None else 0.0 * grid)
        return trapezoid(drive, grid), trapezoid(burst, grid)

    def _segment_integral(self, t0: float, t1: float, trial: float, params: List[float], t_bout: Optional[float], t_event: Optional[float]) -> float:
        return sum(self._segment_integrals(t0, t1, trial, params, t_bout, t_event))

    @staticmethod
    def _trapezoid_weights(grid: np.ndarray) -> np.ndarray:
        """Weights such that dot(weights, values) equals trapezoid(values, grid)."""
        grid = np.asarray(grid, dtype=float)
        if len(grid) < 2:
            return np.zeros_like(grid)
        weights = np.empty_like(grid)
        weights[0] = 0.5 * (grid[1] - grid[0])
        weights[-1] = 0.5 * (grid[-1] - grid[-2])
        if len(grid) > 2:
            weights[1:-1] = 0.5 * (grid[2:] - grid[:-2])
        return weights

    def _segment_grid(self, start: float, end: float) -> np.ndarray:
        """Integration grid on [start, end], including both endpoints."""
        if end <= start:
            return np.array([], dtype=float)
        grid = np.arange(start, end, self.integration_dt, dtype=float)
        if len(grid) == 0 or grid[0] != start:
            grid = np.insert(grid, 0, start)
        if grid[-1] < end:
            grid = np.append(grid, end)
        else:
            grid[-1] = end
        return grid

    def _stream_grid(
        self, bouts: np.ndarray, events: np.ndarray, duration_s: float
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Trapezoid grid of one stream, split at its bouts: times, weights, time
        since the last bout and since the last event (events are bouts; NaN before the
        first), and the interval between events it is in (0 before the first event).
        Bouts before 0 (before the window) only start the first segment's clock.
        """
        before, bouts = bouts[bouts < 0], bouts[bouts >= 0]
        bounds = np.concatenate([[0.0], bouts, [duration_s]])
        grids = [self._segment_grid(float(a), float(b)) for a, b in zip(bounds[:-1], bounds[1:])]
        if not any(len(g) for g in grids):
            empty = np.empty(0)
            return empty, empty, empty, empty, np.empty(0, dtype=int)
        last_event = np.searchsorted(events, bounds[:-1], side="right") - 1  # last event at or before each segment start
        event_refs = np.where(last_event >= 0, events[np.maximum(last_event, 0)] if len(events) else np.nan, np.nan)
        bout_refs = np.concatenate([[before[-1] if len(before) else np.nan], bouts])
        times = np.concatenate(grids)
        weights = np.concatenate([self._trapezoid_weights(g) for g in grids])
        bout_ages = np.concatenate([g - r for g, r in zip(grids, bout_refs)])
        event_ages = np.concatenate([g - r for g, r in zip(grids, event_refs)])
        return times, weights, bout_ages, event_ages, np.repeat(last_event + 1, [len(g) for g in grids])

    def _table_positions(self, values: np.ndarray, columns: int) -> Tuple[np.ndarray, np.ndarray]:
        """Table point at or before each value (on the _table_dt step) and the fraction past it."""
        position = values / self._table_dt
        start = np.minimum(np.floor(position), columns - 2)
        return start, (position - start).astype(np.float32)

    def _dataset_grid(self, dataset: PointProcessDataset) -> Dict[str, np.ndarray]:
        """
        All streams' grids and events in flat arrays (data only, so cached on the
        dataset), stored compactly stream by stream to keep the peak memory near the result's.
        Ages after a bout mostly sit on the k * integration_dt lattice (segment ends
        do not); the step past the lattice holds 1: no previous bout. The rate kernel
        (trial x time) and the excitation (time since the last event) are interpolated
        on the grid from tables _TABLE_STEPS times finer than it.
        """
        columns, parts, n_points, n_intervals = self._table_columns(dataset), defaultdict(list), 0, 0
        for f_idx, t_idx, t_ev in dataset.iter_streams():
            bouts = dataset.history_times(f_idx, t_idx)
            times, weights, ages, event_ages, interval = self._stream_grid(bouts, t_ev, dataset.duration_s)
            steps = np.rint(ages / self.integration_dt)
            on_lattice = np.abs(ages - steps * self.integration_dt) < 1e-9
            off = np.flatnonzero(~on_lattice & ~np.isnan(ages))
            start, fraction = self._table_positions(times, columns)
            previous = np.searchsorted(bouts, t_ev) - 1  # the bout before each event
            stream = {
                "weights": weights.astype(np.float32),
                "stream": np.full(len(times), f_idx * dataset.num_trials + t_idx, dtype=np.int32),
                "interval": (n_intervals + interval).astype(np.int32),
                "interval_stream": np.full(len(t_ev) + 1, f_idx * dataset.num_trials + t_idx),
                "lattice_step": np.where(on_lattice, steps, -1).astype(np.int32),
                "off_lattice": off + n_points,
                "off_ages": ages[off],
                "table_index": (t_idx * columns + start).astype(np.int32),
                "table_fraction": fraction,
                "event_times": t_ev,
                "event_lags": np.where(previous >= 0, t_ev - bouts[np.maximum(previous, 0)], np.nan),
                "event_event_lags": np.diff(t_ev, prepend=np.nan),
                "event_trials": np.full(len(t_ev), t_idx, dtype=float),
                "event_stream": np.full(len(t_ev), f_idx * dataset.num_trials + t_idx),
            }
            if self.excitation is not None:
                none = np.isnan(event_ages)  # before the first event: the table's last points hold 0
                start, fraction = self._table_positions(np.where(none, 0.0, event_ages), columns)
                stream["excitation_index"] = np.where(none, columns, start).astype(np.int32)
                stream["excitation_fraction"] = np.where(none, 0.0, fraction).astype(np.float32)
            for key, value in stream.items():
                parts[key].append(value)
            n_points, n_intervals = n_points + len(times), n_intervals + len(t_ev) + 1
        grid = {key: np.concatenate(values) for key, values in parts.items()}
        grid["n_lattice"] = int(grid["lattice_step"].max(initial=-1)) + 1
        grid["lattice_step"][grid["lattice_step"] < 0] = grid["n_lattice"]
        return grid

    @property
    def _table_dt(self) -> float:
        return self.integration_dt / self._TABLE_STEPS

    def _table_columns(self, dataset: PointProcessDataset) -> int:
        return int(np.ceil(dataset.duration_s / self._table_dt)) + 2

    def _rate_table(self, dataset: PointProcessDataset, params_base: List[float]) -> np.ndarray:
        """kernel(t, m) at every table time and trial, flattened row-major (trial x time)."""
        t = np.arange(self._table_columns(dataset)) * self._table_dt
        return self.kernel.evaluate(t[None, :], np.arange(dataset.num_trials)[:, None], params_base).ravel()

    def _modulation(self, ages: np.ndarray, params_renewal: List[float]) -> np.ndarray:
        """renewal_kernel(age), and 1 where there is no previous bout (age NaN)."""
        rho = np.ones(len(ages))
        prior = ~np.isnan(ages)
        rho[prior] = self.renewal_kernel.evaluate(ages[prior], params_renewal)
        return rho

    def _exposures(self, dataset: PointProcessDataset, grid: Dict[str, np.ndarray], params: List[float], groups: np.ndarray, n: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        Integrals of the driven and the burst intensity per group 0..n-1 of the grid's points (their stream, interval or
        cell). The grid is processed in chunks that stay in the CPU cache.
        """
        params_base, params_renewal, params_excitation = self._split(params)
        lattice = self.renewal_kernel.evaluate(np.arange(grid["n_lattice"]) * self.integration_dt, params_renewal)
        lattice = np.append(lattice, 1.0)
        off, off_rho = grid["off_lattice"], self.renewal_kernel.evaluate(grid["off_ages"], params_renewal)
        table = self._rate_table(dataset, params_base)
        if self.excitation is not None:
            lags = np.arange(self._table_columns(dataset)) * self._table_dt
            excitation = np.append(self.excitation.evaluate(lags, params_excitation), [0.0, 0.0])
        drive_exposure, burst_exposure = np.zeros(n), np.zeros(n)
        interpolate = lambda values, index, fraction: values[index] + fraction * (values[index + 1] - values[index])
        for a in range(0, len(grid["weights"]), self._CHUNK):
            b = a + self._CHUNK
            rho = lattice[grid["lattice_step"][a:b]]
            lo, hi = np.searchsorted(off, [a, b])
            rho[off[lo:hi] - a] = off_rho[lo:hi]
            weight, group = grid["weights"][a:b] * rho, groups[a:b]
            drive = weight * interpolate(table, grid["table_index"][a:b], grid["table_fraction"][a:b])
            drive_exposure += np.bincount(group, weights=drive, minlength=n)
            if self.excitation is not None:
                burst = (drive if self._relative else weight) * interpolate(excitation, grid["excitation_index"][a:b], grid["excitation_fraction"][a:b])
                burst_exposure += np.bincount(group, weights=burst, minlength=n)
        return drive_exposure, burst_exposure

    def _event_rates(self, grid: Dict[str, np.ndarray], params: List[float]) -> Tuple[np.ndarray, np.ndarray]:
        """The driven and the burst rate at every event (by stream, in order)."""
        params_base, params_renewal, params_excitation = self._split(params)
        rho_events = self._modulation(grid["event_lags"], params_renewal)
        drive_rates = rho_events * self.kernel.evaluate(grid["event_times"], grid["event_trials"], params_base)
        burst_rates = (drive_rates if self._relative else rho_events) * self._excitation(grid["event_event_lags"], params_excitation)
        return drive_rates, burst_rates

    def _drive_terms(
        self, dataset: PointProcessDataset, params: List[float]
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        At every event (by stream, in order) the driven and the burst rate, its
        stream (fish * num_trials + trial), and per stream (fish x trial) the integrals of both.
        """
        grid = self._grid(dataset)
        shape = (dataset.num_fish, dataset.num_trials)
        drive_exposure, burst_exposure = self._exposures(dataset, grid, params, grid["stream"], shape[0] * shape[1])
        return (*self._event_rates(grid, params), grid["event_stream"], drive_exposure.reshape(shape), burst_exposure.reshape(shape))

    def _grid(self, dataset: PointProcessDataset) -> Dict[str, np.ndarray]:
        return dataset.cached(("renewal_grid", self.integration_dt, self.excitation is not None), lambda: self._dataset_grid(dataset))

    def _cells(self, dataset: PointProcessDataset, times: np.ndarray, stream: np.ndarray) -> np.ndarray:
        """stream * active_cells + the cell of each time."""
        n_cells = active_cells(dataset.duration_s)
        return stream.astype(np.int64) * n_cells + np.clip((times / ACTIVE_CELL_S).astype(np.int64), 0, n_cells - 1)

    def _point_times(self, dataset: PointProcessDataset, grid: Dict[str, np.ndarray]) -> np.ndarray:
        """Time in trial of every grid point (from its place in the rate table)."""
        return (grid["table_index"] % self._table_columns(dataset) + grid["table_fraction"]) * self._table_dt

    def cell_drive_likelihood_terms(self, dataset: PointProcessDataset, params: List[float]) -> Tuple[float, np.ndarray, ...]:
        """
        drive_likelihood_terms with the driven exposure per stream and cell (streams x active_cells) and each event's
        cell (stream * active_cells + cell) in place of its stream.
        """
        grid = self._grid(dataset)
        n_streams, n_cells = dataset.num_fish * dataset.num_trials, active_cells(dataset.duration_s)
        drive, burst = self._exposures(dataset, grid, params, self._cells(dataset, self._point_times(dataset, grid), grid["stream"]), n_streams * n_cells)
        event_cell = self._cells(dataset, grid["event_times"], grid["event_stream"])
        return 0.0, *self._event_rates(grid, params), event_cell, drive.reshape(n_streams, n_cells), burst.reshape(n_streams, n_cells).sum(axis=1).reshape(dataset.num_fish, -1)

    def interval_cell_drive_terms(self, dataset: PointProcessDataset) -> Tuple[np.ndarray, ...]:
        """
        interval_drive_terms, then the pieces of every interval in each cell it crosses (intervals in order, each one's
        cells in order): their interval, their cell (in the trial) and their driven exposure.
        """
        grid = self._dataset_grid(dataset)
        n_cells = active_cells(dataset.duration_s)
        keys = grid["interval"].astype(np.int64) * n_cells + self._cells(dataset, self._point_times(dataset, grid), np.zeros(len(grid["interval"]), dtype=int))
        pieces, group = np.unique(keys, return_inverse=True)
        drive, _ = self._exposures(dataset, grid, self.params_, group, len(pieces))
        return (*self.interval_drive_terms(dataset, grid), pieces // n_cells, pieces % n_cells, drive)

    def interval_drive_terms(self, dataset: PointProcessDataset, grid: Optional[Dict[str, np.ndarray]] = None) -> Tuple[np.ndarray, ...]:
        """
        At the fitted parameters, every interval between a stream's events (streams in
        order, each one's last interval censored at the trial end): driven and burst
        exposure, stream, whether censored, and the driven and burst rate of the event ending it (0 if censored).
        """
        self._require_fitted()
        grid = self._dataset_grid(dataset) if grid is None else grid
        stream = grid["interval_stream"]
        drive, burst = self._exposures(dataset, grid, self.params_, grid["interval"], len(stream))
        censored = np.append(stream[1:] != stream[:-1], True)
        drive_rates, burst_rates = np.zeros(len(stream)), np.zeros(len(stream))
        drive_rates[~censored], burst_rates[~censored] = self._event_rates(grid, self.params_)
        return drive, burst, stream, censored, drive_rates, burst_rates

    def supports_jax(self) -> bool:
        return True

    def jax_arrays(self, dataset: PointProcessDataset) -> Arrays:
        """
        The grid, padded (padded): grid points of weight 0, and events of a phantom stream
        (num_fish * num_trials) that sums per stream drop. Off-lattice ages point at a padded grid
        point; the lattice covers every age a trial allows.
        """
        grid = self._dataset_grid(dataset)  # not cached: the JAX arrays are its only copy kept
        n_points, columns = len(grid["weights"]), self._table_columns(dataset)
        n_lattice = int(np.ceil(dataset.duration_s / self.integration_dt)) + 1  # every age a trial allows
        step = grid["lattice_step"]
        no_bout = step == grid["n_lattice"]
        beyond = np.flatnonzero((step >= n_lattice) & ~no_bout)  # clocks started before the window: off the lattice
        off_points = np.concatenate([grid["off_lattice"], beyond])
        order = np.argsort(off_points)
        grid["off_lattice"], grid["off_ages"] = off_points[order], np.concatenate([grid["off_ages"], step[beyond] * self.integration_dt])[order]
        points = -(-padded(n_points + 1) // self._JAX_CHUNK) * self._JAX_CHUNK  # whole chunks for jax_drive_terms' scan
        events, off = padded(len(grid["event_times"])), padded(len(grid["off_lattice"]))
        lattice_step = np.where(no_bout | (step >= n_lattice), n_lattice, step)  # no previous bout: the 1 past the lattice
        fills = {
            "weights": (points, 0.0), "stream": (points, 0), "lattice_step": (points, n_lattice), "table_index": (points, 0),
            "table_fraction": (points, 0.0), "excitation_index": (points, columns), "excitation_fraction": (points, 0.0),
            "off_lattice": (off, n_points), "off_ages": (off, 1.0), "event_times": (events, 0.0), "event_lags": (events, np.nan),
            "event_event_lags": (events, np.nan), "event_trials": (events, 0.0), "event_stream": (events, dataset.num_fish * dataset.num_trials),
        }
        n_cells, beyond_cells = active_cells(dataset.duration_s), dataset.num_fish * dataset.num_trials * active_cells(dataset.duration_s)
        grid["cell"] = self._cells(dataset, self._point_times(dataset, grid), grid["stream"]).astype(np.int32)
        grid["event_cell"] = self._cells(dataset, grid["event_times"], grid["event_stream"]).astype(np.int32)
        fills.update(cell=(points, beyond_cells), event_cell=(events, beyond_cells))  # padding: past the last cell, dropped
        arrays = {key: jnp.asarray(pad(lattice_step if key == "lattice_step" else grid[key], *fills[key])) for key in grid if key in fills}
        return Arrays(arrays, dict(n_lattice=n_lattice, columns=columns, num_fish=dataset.num_fish, num_trials=dataset.num_trials, n_cells=n_cells))

    def jax_drive_terms(self, params: jnp.ndarray, a: Arrays, cells: bool = False) -> Tuple[jnp.ndarray, ...]:
        """
        _drive_terms in JAX: driven and burst rate at every event, its stream, and their exposures per stream (fish x
        trial); with cells, cell_drive_likelihood_terms' (without its constant).
        """
        params_base, params_renewal, params_excitation = self._split(params)
        interpolate = lambda values, index, fraction: values[index] + fraction * (values[index + 1] - values[index])
        known = lambda lags: jnp.where(jnp.isnan(lags), 1.0, lags)  # a finite stand-in where there is no previous bout or event
        lattice = jnp.append(self.renewal_kernel.evaluate(jnp.arange(a["n_lattice"]) * self.integration_dt, params_renewal), 1.0)
        rho = lattice[a["lattice_step"]].at[a["off_lattice"]].set(self.renewal_kernel.evaluate(a["off_ages"], params_renewal))
        t = jnp.arange(a["columns"]) * self._table_dt
        table = self.kernel.evaluate(t[None, :], jnp.arange(a["num_trials"])[:, None], params_base).ravel()
        n_streams = a["num_fish"] * a["num_trials"]
        excitation = None if self.excitation is None else jnp.append(self.excitation.evaluate(t, params_excitation), jnp.zeros(2))

        n_drive, drive_key = (n_streams * a["n_cells"], "cell") if cells else (n_streams, "stream")

        def exposures(totals: Tuple[jnp.ndarray, jnp.ndarray], chunk: Dict[str, jnp.ndarray]) -> Tuple[Tuple[jnp.ndarray, jnp.ndarray], None]:
            drive = chunk["weight"] * interpolate(table, chunk["table_index"], chunk["table_fraction"])
            if excitation is None:
                return (totals[0] + segment_sum(drive, chunk[drive_key], n_drive), totals[1]), None
            burst = (drive if self._relative else chunk["weight"]) * interpolate(excitation, chunk["excitation_index"], chunk["excitation_fraction"])
            return (totals[0] + segment_sum(drive, chunk[drive_key], n_drive), totals[1] + segment_sum(burst, chunk["stream"], n_streams)), None

        keys = ["stream", "table_index", "table_fraction"] + ([] if excitation is None else ["excitation_index", "excitation_fraction"]) + (["cell"] if cells else [])
        chunks = {k: x.reshape(-1, self._JAX_CHUNK) for k, x in [("weight", a["weights"] * rho)] + [(k, a[k]) for k in keys]}
        # checkpointed: the gradient recomputes a chunk's intermediates instead of keeping those of the whole grid
        (drive_exposure, burst_exposure), _ = jax.lax.scan(jax.checkpoint(exposures), (jnp.zeros(n_drive), jnp.zeros(n_streams)), chunks)
        lags = a["event_lags"]
        rho_events = jnp.where(jnp.isnan(lags), 1.0, self.renewal_kernel.evaluate(known(lags), params_renewal))
        drive_rates = rho_events * self.kernel.evaluate(a["event_times"], a["event_trials"], params_base)
        if self.excitation is None:
            burst_rates = jnp.zeros_like(drive_rates)
        else:
            event_lags = a["event_event_lags"]
            at_events = jnp.where(jnp.isnan(event_lags), 0.0, self.excitation.evaluate(known(event_lags), params_excitation))
            burst_rates = (drive_rates if self._relative else rho_events) * at_events
        shape = (a["num_fish"], a["num_trials"])
        if cells:
            return drive_rates, burst_rates, a["event_cell"], drive_exposure.reshape(n_streams, -1), burst_exposure.reshape(shape)
        return drive_rates, burst_rates, a["event_stream"], drive_exposure.reshape(shape), burst_exposure.reshape(shape)

    def jax_drive_likelihood_terms(self, params: jnp.ndarray, a: Arrays, cells: bool = False) -> Tuple[jnp.ndarray, ...]:
        """drive_likelihood_terms in JAX (with cells, cell_drive_likelihood_terms)."""
        return (0.0, *self.jax_drive_terms(params, a, cells))

    def jax_stream_terms(self, params: jnp.ndarray, a: Arrays) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        """stream_likelihood_terms in JAX (no excitation: a gain on the whole intensity)."""
        drive_rates, _, stream, exposure, _ = self.jax_drive_terms(params, a)
        real = stream < exposure.size
        n = segment_sum(real.astype(exposure.dtype), stream, exposure.size).reshape(exposure.shape)
        return jnp.sum(jnp.where(real, jnp.log(jnp.maximum(drive_rates, 1e-300)), 0.0)), n, exposure

    def jax_nll(self, params: jnp.ndarray, a: Arrays) -> jnp.ndarray:
        drive_rates, burst_rates, stream, drive_exposure, burst_exposure = self.jax_drive_terms(params, a)
        log_rates = jnp.log(jnp.maximum(drive_rates + burst_rates, 1e-300))
        return drive_exposure.sum() + burst_exposure.sum() - jnp.sum(jnp.where(stream < drive_exposure.size, log_rates, 0.0))

    def _nll(self, params: List[float], dataset: PointProcessDataset) -> float:
        drive_rates, burst_rates, _, drive_exposure, burst_exposure = self._drive_terms(dataset, params)
        log_rates = np.log(np.maximum(drive_rates + burst_rates, 1e-300))
        return -(float(np.sum(log_rates)) - float(drive_exposure.sum() + burst_exposure.sum()))

    def drive_likelihood_terms(
        self, dataset: PointProcessDataset, params: List[float]
    ) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        For a gain on the driven rate only: a constant log-likelihood term, the
        driven and burst rates at every event and its stream (fish * num_trials
        + trial, non-decreasing), and the driven and burst exposure per stream (fish x trial).
        """
        return (0.0, *self._drive_terms(dataset, params))

    def stream_likelihood_terms(
        self, dataset: PointProcessDataset, params: List[float]
    ) -> Tuple[float, np.ndarray, np.ndarray]:
        """Sum of log intensities, and events and compensator per stream (fish x trial); a gain on the whole intensity."""
        if self.excitation is not None:
            raise ValueError(f"{self.name}: a gain scales its driven rate only (drive_likelihood_terms)")
        drive_rates, _, _, drive_exposure, _ = self._drive_terms(dataset, params)
        return float(np.sum(np.log(np.maximum(drive_rates, 1e-300)))), dataset.event_counts_per_stream(), drive_exposure

    def mixed_effects_likelihood_terms(
        self, dataset: PointProcessDataset, params: List[float]
    ) -> Tuple[float, np.ndarray, np.ndarray]:
        """Terms per fish of a gain on the whole intensity (no excitation)."""
        log_rates, n_events, exposure = self.stream_likelihood_terms(dataset, params)
        return log_rates, n_events.sum(axis=1), exposure.sum(axis=1)

    def _stream_integral_and_ll(
        self, t_events: np.ndarray, trial: float, duration_s: float, params_base: List[float], params_renewal: List[float]
    ) -> Tuple[float, float]:
        """Sum of log intensities at the events and compensator of one stream whose bouts are its events (no excitation)."""
        t_events = np.sort(np.asarray(t_events, dtype=float))
        event_rates = self.kernel.evaluate(t_events, np.full(len(t_events), trial, dtype=float), params_base)
        event_rates = event_rates * self._modulation(np.diff(t_events, prepend=np.nan), params_renewal)
        times, weights, ages, _, _ = self._stream_grid(t_events, t_events, duration_s)
        integrand = weights * self.kernel.evaluate(times, np.full(len(times), trial, dtype=float), params_base)
        return float(np.sum(np.log(np.maximum(event_rates, 1e-300)))), float(np.dot(integrand, self._modulation(ages, params_renewal)))

    def predict(
        self,
        t: np.ndarray,
        trial: Union[float, np.ndarray],
        history_events: Optional[np.ndarray] = None,
        selected_events: Optional[np.ndarray] = None,
        gain: float = 1.0,
    ) -> np.ndarray:
        """Intensity at t given the stream's bouts (history_events), its events (selected_events) and its gain on the drive."""
        self._require_fitted()
        params_base, params_renewal, params_excitation = self._split(self.params_)
        t = np.asarray(t, dtype=float)

        def since_last(points: Optional[np.ndarray]) -> np.ndarray:
            points = np.sort(np.asarray([] if points is None else points, dtype=float))
            k = np.searchsorted(points, t, side="right") - 1
            return np.where(k >= 0, t - points[np.maximum(k, 0)] if len(points) else np.nan, np.nan)

        rho = self._modulation(since_last(history_events).ravel(), params_renewal).reshape(t.shape)
        stim = self.kernel.evaluate(t, trial, params_base)
        rate = rho * (gain * stim + (stim if self._relative else 1.0) * self._excitation(since_last(selected_events), params_excitation))
        return np.maximum(rate, 1e-9)

    def compute_expected_rate(self, dataset: PointProcessDataset) -> np.ndarray:
        n_trials, n_bins = dataset.num_trials, len(dataset.t_centers)
        rate_sum = np.zeros((n_trials, n_bins), dtype=float)
        active_count = np.zeros(n_trials, dtype=int)
        for f_idx, t_idx, t_ev in dataset.iter_streams():
            rate_sum[t_idx, :] += self.predict(dataset.t_centers, t_idx, dataset.history_times(f_idx, t_idx), t_ev)
            active_count[t_idx] += 1
        return np.where(active_count[:, None] > 0, rate_sum / np.maximum(active_count, 1)[:, None], 0.0)

    def compensator_parts(
        self, t_events: np.ndarray, trial: float, history: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Driven and burst compensators at each of t_events: every point but the
        last is an event (a bout). history: the stream's bouts (default: those events).
        """
        self._require_fitted()
        t_events = np.sort(np.asarray(t_events, dtype=float))
        events = t_events[:-1]
        bouts = events if history is None else np.sort(np.asarray(history, dtype=float))
        first_bout = bouts[bouts < 0][-1] if np.any(bouts < 0) else None  # before the window: the first segment's clock
        edges = np.union1d(bouts[bouts >= 0], t_events)
        starts = np.concatenate([[0.0], edges[:-1]])
        last_event = np.searchsorted(events, starts, side="right") - 1
        segments = np.array([
            self._segment_integrals(a, b, trial, self.params_, a if i else first_bout, events[k] if k >= 0 else None)
            for i, (a, b, k) in enumerate(zip(starts, edges, last_event))
        ]).reshape(-1, 2)
        positions = np.searchsorted(edges, t_events)
        return np.cumsum(segments[:, 0])[positions], np.cumsum(segments[:, 1])[positions]

    def cumulative_integrated_intensity(
        self, t_events: np.ndarray, trial: float, history: Optional[np.ndarray] = None
    ) -> np.ndarray:
        return np.add(*self.compensator_parts(t_events, trial, history))

    def stream_compensator_profile(
        self, t_ev: np.ndarray, trial: float, duration_s: float, history: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, np.ndarray, bool, float]:
        probes = np.append(np.sort(np.asarray(t_ev, dtype=float)), float(duration_s))
        cumulative = self.cumulative_integrated_intensity(probes, trial, history=history)
        return probes, cumulative, True, float(cumulative[-1])

    @property
    def uses_history(self) -> bool:
        return True

    def simulate_stream(
        self, dataset: PointProcessDataset, t_idx: int, gain: Union[float, np.ndarray], rng: np.random.Generator,
        others: Optional[Union[np.ndarray, CompetingStream]] = None,
    ) -> np.ndarray:
        """
        Thinning of renewal * (gain * kernel + excitation), the last bout being the
        last simulated event or the last of `others` (the stream's observed bouts
        that are not events), whichever is later; the last event, the last simulated one.
        others a CompetingStream: the other bouts simulated with the events (competing.py).
        gain: one number, or one per cell of ACTIVE_CELL_S (a within-trial state's path).
        """
        gain_at = (lambda t: gain) if np.ndim(gain) == 0 else (lambda t: gain[np.clip((t / ACTIVE_CELL_S).astype(int), 0, len(gain) - 1)])
        competitor = others if isinstance(others, CompetingStream) else None
        kept = np.empty(0) if others is None or competitor is not None else np.sort(others)
        params_base, params_renewal, params_excitation = self._split(self.params_)
        lags = np.arange(0.0, dataset.duration_s + self.integration_dt, self.integration_dt)
        upper = (
            max(1.0, float(np.max(self.renewal_kernel.evaluate(lags, params_renewal))))
            * (np.max(gain) * self._intensity_upper_bound(dataset, t_idx)
               + float(np.max(self._excitation(lags, params_excitation)))
               * (self._intensity_upper_bound(dataset, t_idx) if self._relative else self._THINNING_SAFETY_MARGIN))
        )

        def intensity(t: np.ndarray, events: List[float]) -> np.ndarray:
            others = kept if competitor is None else np.asarray(competitor.times)
            k = np.searchsorted(others, t)
            last_other = np.where(k > 0, others[np.maximum(k - 1, 0)] if len(others) else -np.inf, -np.inf)
            last_bout = np.maximum(events[-1] if events else -np.inf, last_other)
            stim = self.kernel.evaluate(t, np.full(len(t), t_idx), params_base)
            rate = gain_at(t) * stim
            if events:
                rate = rate + (stim if self._relative else 1.0) * self._excitation(t - events[-1], params_excitation)
            prior = np.isfinite(last_bout)
            if prior.any():
                rate[prior] = rate[prior] * self.renewal_kernel.evaluate(t[prior] - last_bout[prior], params_renewal)
            return rate

        if competitor is not None:
            return thin_competing(intensity, upper, competitor, dataset.duration_s, rng)
        return thin(intensity, lambda t, events: upper, dataset.duration_s, rng)
