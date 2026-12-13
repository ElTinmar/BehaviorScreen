from dataclasses import dataclass, replace
from typing import Callable, Dict, List, Tuple, Optional, Union

import numpy as np

from scipy.integrate import trapezoid, cumulative_trapezoid

from .backend import Arrays, jnp, pad, padded, trapezoid_weights, xp
from .dataset import PointProcessDataset
from .point_process import PointProcess, thin
from .kernel_shapes import (
    exgaussian_shape,
    peak_normalized_pulse,
    sigmoid_bounded,
    logit_bounded,
)


@dataclass(frozen=True)
class RateKernel:
    name: str
    func: Callable[[np.ndarray, np.ndarray, List[float]], np.ndarray]
    param_names: List[str]
    initial_guesses: List[float]
    bounds: List[Tuple[Optional[float], Optional[float]]]
    latex_formula: str = ""
    integral_func: Optional[
        Callable[[float, float, np.ndarray, List[float]], np.ndarray]
    ] = None
    constants: Tuple[float, ...] = ()  # what func depends on besides its arguments and the name does not tell

    def evaluate(
        self, t: np.ndarray, trial: np.ndarray, params: List[float]
    ) -> np.ndarray:
        return xp.broadcast_to(self.func(t, trial, params), np.broadcast_shapes(np.shape(t), np.shape(trial)))

    def integrate(
        self,
        duration_s: float,
        trial: np.ndarray,
        params: List[float],
        integration_dt: float = 0.02,
    ) -> np.ndarray:

        if self.integral_func is not None:
            return self.integral_func(0, duration_s, trial, params)

        t_grid = np.arange(0, duration_s, integration_dt)
        t_grid = np.append(t_grid, duration_s)
        t_2d = t_grid[None, :]  # Shape: (1, N_time)
        trials_2d = np.atleast_1d(trial)[:, None]  # Shape: (N_trials, 1)

        rate_surface = self.evaluate(t_2d, trials_2d, params)
        integrals = trapezoid(rate_surface, x=t_grid, axis=1)

        # Preserve scalar input shape if a scalar trial was passed
        return integrals if np.iterable(trial) else integrals[0]

    def cumulative_integrate(
        self,
        t_events: np.ndarray,
        trial: Union[float, int],
        params: List[float],
        integration_dt: float = 0.02,
    ) -> np.ndarray:
        """
        Integral of the rate from 0 to each t in t_events: trapezoid on an
        integration_dt grid, with the last partial interval ending exactly
        at t (same value as integrate(t, trial, ...)).
        """
        t_events = np.asarray(t_events, dtype=float)
        if len(t_events) == 0:
            return np.array([], dtype=float)

        if self.integral_func is not None:
            return self.integral_func(0, t_events, trial, params)

        t_max = np.max(t_events)
        if t_max <= 0:
            return np.zeros_like(t_events, dtype=float)

        t_grid = np.append(np.arange(0, t_max, integration_dt), t_max)
        rate = self.evaluate(t_grid, np.full_like(t_grid, trial), params)
        cumulative = cumulative_trapezoid(rate, t_grid, initial=0.0)
        k = np.clip(np.searchsorted(t_grid, t_events, side="right") - 1, 0, len(t_grid) - 1)
        rate_at_t = self.evaluate(t_events, np.full_like(t_events, trial), params)
        return cumulative[k] + (t_events - t_grid[k]) * (rate[k] + rate_at_t) / 2

class PreyCapture:
    """
    lambda(t, m) = [A e^(-t/tau) e^(alpha_peak m) + B e^(alpha_baseline m)] (1 + depth(m) wave(t))
    wave(t)  = (sin(w t + phi1) + sin(2 w t + phi2)) / 2,  w = 2 pi stim_freq
    depth(m) = RIPPLE_UPPER / (1 + e^-(z0_ripple + alpha_ripple m))

    A: onset-burst height (Hz) at trial 0; tau: its decay (s); B: tonic rate
    (Hz) at trial 0; z0_ripple: ripple depth on the logit scale (depth at
    trial 0 = sigmoid_bounded(z0_ripple, RIPPLE_UPPER)); phi1, phi2: phases
    (unbounded, so only meaningful modulo 2 pi).
    The alphas modulate peak and baseline log-linearly and the ripple depth
    on the logit scale, per trial; variants differ in which alphas are free
    and which are shared.
    """

    _PARAM_NAMES: List[str] = ["A", "tau", "B", "z0_ripple", "phi1", "phi2"]
    _RIPPLE_UPPER: float = 0.95
    _GUESSES: List[float] = [0.56, 1.15, 0.40, float(logit_bounded(0.1, _RIPPLE_UPPER)), 0.0, 0.0]
    _BOUNDS: List[Tuple[Optional[float], Optional[float]]] = [
        (0.01, 10.0),
        (0.1, 5.0),
        (0.01, 5.0),
        (-15.0, 15.0),
        (None, None),  # phases are circular: a wall at +-pi traps fits whose phase is near it
        (None, None),
    ]
    _ALPHA_BOUNDS: Tuple[float, float] = (-2.0, 2.0)
    _ALPHA_RIPPLE_BOUNDS: Tuple[float, float] = (-0.5, 0.5)
    _ALPHA_GUESS: float = -0.05
    # variant: {modulated term: parameter}
    _VARIANTS: Dict[str, Dict[str, str]] = {
        "TimeOnly": {},
        "Peak": {"peak": "alpha_peak"},
        "Baseline": {"baseline": "alpha_baseline"},
        "Peak_Baseline": {"peak": "alpha_peak", "baseline": "alpha_baseline"},
        "Peak_Baseline_Ripple": {"peak": "alpha_peak", "baseline": "alpha_baseline", "ripple": "alpha_ripple"},
        "Peak_Baseline_Shared": {"peak": "alpha_shared", "baseline": "alpha_shared"},
        "Peak_Baseline_Shared_Ripple": {"peak": "alpha_shared", "baseline": "alpha_shared", "ripple": "alpha_ripple"},
        "Peak_Baseline_Ripple_Shared": {"peak": "alpha_shared", "baseline": "alpha_shared", "ripple": "alpha_shared"},
        "Baseline_Ripple": {"baseline": "alpha_baseline", "ripple": "alpha_ripple"},
    }
    _WITHOUT_TRANSIENT = {"Baseline_Ripple"}

    @classmethod
    def _rate(
        cls,
        t: np.ndarray,
        trial: np.ndarray,
        stim_freq: float,
        A: float,
        tau: float,
        B: float,
        z0_ripple: float,
        phi1: float,
        phi2: float,
        alpha_peak: float = 0.0,
        alpha_baseline: float = 0.0,
        alpha_ripple: float = 0.0,
    ) -> np.ndarray:
        phase = 2.0 * xp.pi * stim_freq * t
        transient = A * xp.exp(-t / tau) * xp.exp(alpha_peak * trial)
        baseline = B * xp.exp(alpha_baseline * trial)
        wave = 0.5 * (xp.sin(phase + phi1) + xp.sin(2.0 * phase + phi2))
        depth = sigmoid_bounded(z0_ripple + alpha_ripple * trial, cls._RIPPLE_UPPER)
        return (transient + baseline) * (1.0 + depth * wave)

    @classmethod
    def variant(cls, variant: str, stim_freq: float) -> RateKernel:
        modulated = cls._VARIANTS[variant]
        alphas = list(dict.fromkeys(modulated.values()))
        transient = variant not in cls._WITHOUT_TRANSIENT
        kept = [i for i, n in enumerate(cls._PARAM_NAMES) if transient or n not in ("A", "tau")]
        names = [cls._PARAM_NAMES[i] for i in kept] + alphas

        def _func(t: np.ndarray, trial: np.ndarray, params: List[float]) -> np.ndarray:
            values = {"A": 0.0, "tau": 1.0, **dict(zip(names, params))}
            return cls._rate(
                t,
                trial,
                stim_freq,
                *(values[p] for p in cls._PARAM_NAMES),
                **{f"alpha_{term}": values[p] for term, p in modulated.items()},
            )

        def factor(term: str) -> str:
            p = modulated.get(term)
            return rf" e^{{\alpha_{{\text{{{p[6:]}}}}} m}}" if p else ""

        ripple = modulated.get("ripple")
        z = rf"z_{{0,\text{{ripple}}}}" + (rf"+\alpha_{{\text{{{ripple[6:]}}}}} m" if ripple else "")
        depth = rf"\frac{{{cls._RIPPLE_UPPER}}}{{1+e^{{-({z})}}}}"
        peak = rf"A e^{{-t/\tau}}{factor('peak')} + " if transient else ""
        wave = r"\frac{1}{2}\left[\sin(\omega t + \phi_1) + \sin(2\omega t + \phi_2)\right]"
        return RateKernel(
            name=f"PreyCapture({variant})",
            func=_func,
            constants=(stim_freq,),
            param_names=names,
            initial_guesses=[cls._GUESSES[i] for i in kept] + [0.0 if p == "alpha_ripple" else cls._ALPHA_GUESS for p in alphas],
            bounds=[cls._BOUNDS[i] for i in kept] + [cls._ALPHA_RIPPLE_BOUNDS if p == "alpha_ripple" else cls._ALPHA_BOUNDS for p in alphas],
            latex_formula=(
                rf"$\lambda(t,m) = \left({peak}B{factor('baseline')}\right)"
                rf"\left(1 + {depth} {wave}\right),\ \omega = 2\pi \times {stim_freq:.3g}\,\mathrm{{Hz}}$"
            ),
        )

    time_only = classmethod(lambda cls, stim_freq: cls.variant("TimeOnly", stim_freq))
    peak = classmethod(lambda cls, stim_freq: cls.variant("Peak", stim_freq))
    baseline = classmethod(lambda cls, stim_freq: cls.variant("Baseline", stim_freq))
    peak_baseline = classmethod(lambda cls, stim_freq: cls.variant("Peak_Baseline", stim_freq))
    peak_baseline_ripple = classmethod(lambda cls, stim_freq: cls.variant("Peak_Baseline_Ripple", stim_freq))
    peak_baseline_shared = classmethod(lambda cls, stim_freq: cls.variant("Peak_Baseline_Shared", stim_freq))
    peak_baseline_shared_ripple = classmethod(
        lambda cls, stim_freq: cls.variant("Peak_Baseline_Shared_Ripple", stim_freq)
    )
    baseline_ripple = classmethod(lambda cls, stim_freq: cls.variant("Baseline_Ripple", stim_freq))
    peak_baseline_ripple_shared = classmethod(
        lambda cls, stim_freq: cls.variant("Peak_Baseline_Ripple_Shared", stim_freq)
    )


def saturating_trials(kernel: RateKernel) -> RateKernel:
    """
    The kernel with its trial index m replaced by tau_m*(1 - exp(-m/tau_m)): every trend across trials (e^(alpha m))
    levels off after about tau_m trials; tau_m -> inf gives the kernel back.
    """

    def levelled(trial: np.ndarray, tau_m: float) -> np.ndarray:
        return tau_m * (1.0 - xp.exp(-trial / tau_m))

    def _func(t: np.ndarray, trial: np.ndarray, params: List[float]) -> np.ndarray:
        return kernel.func(t, levelled(trial, params[-1]), params[:-1])

    return replace(
        kernel,
        name=f"Saturating {kernel.name}",
        func=_func,
        param_names=[*kernel.param_names, "tau_m"],
        initial_guesses=[*kernel.initial_guesses, 10.0],
        bounds=[*kernel.bounds, (1.0, 1000.0)],
        latex_formula=f"${kernel.latex_formula.strip('$')},\\ m \\to \\tau_m(1 - e^{{-m/\\tau_m}})$",
        integral_func=None if kernel.integral_func is None else (
            lambda a, b, trial, params: kernel.integral_func(a, b, levelled(trial, params[-1]), params[:-1])),
    )


class RateKernelFactory:

    @staticmethod
    def homogeneous_poisson() -> RateKernel:
        def _func(t: np.ndarray, trial: np.ndarray, params: List[float]) -> np.ndarray:
            B = params[0]
            return B * xp.ones_like(t + 0.0 * trial)

        return RateKernel(
            name="Homogeneous λ",
            func=_func,
            param_names=["B"],
            initial_guesses=[0.5],
            bounds=[(0.001, 20.0)],
            latex_formula=r"$\lambda = B$",
        )

    @staticmethod
    def piecewise_constant(edges: Tuple[float, ...]) -> RateKernel:
        """lambda(t) = B_k in time bin k (edges: their starts, then the end of the last, open beyond it), the same in every trial."""
        bins = {"edges": [float(e) for e in edges]}  # a dict: the kernel demo reads it

        def _func(t: np.ndarray, trial: np.ndarray, params: List[float]) -> np.ndarray:
            e = bins["edges"]
            return sum(params[k] * ((t >= e[k]) & ((t < e[k + 1]) | (k == len(e) - 2))) for k in range(len(e) - 1)) + 0.0 * trial

        return RateKernel(
            name=f"Piecewise λ ({len(edges) - 1} bins)",
            func=_func,
            param_names=[f"B_{k}" for k in range(len(edges) - 1)],
            initial_guesses=[0.5] * (len(edges) - 1),
            bounds=[(0.001, 20.0)] * (len(edges) - 1),
            latex_formula=r"$\lambda(t) = B_k,\ t \in [t_k, t_{k+1}),\ t_k = " + ", ".join(f"{e:.3g}" for e in edges) + r"\,\mathrm{s}$",
            constants=tuple(edges),
        )

    @staticmethod
    def exponential_decay() -> RateKernel:
        """lambda(t) = A e^(-t/tau) + B: an onset transient over a tonic rate, the same in every trial."""

        def _func(t: np.ndarray, trial: np.ndarray, params: List[float]) -> np.ndarray:
            A, tau, B = params
            return A * xp.exp(-t / tau) + B + 0.0 * trial

        return RateKernel(
            name="Exponential decay λ(t)",
            func=_func,
            param_names=["A", "tau", "B"],
            initial_guesses=[0.56, 1.15, 0.40],
            bounds=[(0.01, 10.0), (0.1, 5.0), (0.01, 5.0)],
            latex_formula=r"$\lambda(t) = A e^{-t/\tau} + B$",
        )

    @staticmethod
    def phototaxis_ipsi() -> RateKernel:
        """
        λ(t, m) = B·e^(α_B m)·(1 − f_dip·e^(−t/τ)) + A_peak·e^(α_peak m)·e·(t/τ)·e^(−t/τ)

        Parameters
        ----------
        B : Hz. Tonic/asymptotic rate at trial m=0. Comparable in Hz across
            kernels.
        f_dip : dimensionless fraction, in [0, 0.99). Depth of onset
            suppression AS A FRACTION OF B, at trial m=0. Structurally
            guarantees rate(t=0, m=0) = B*(1-f_dip) > 0 for ANY B > 0 -- no
            runtime clamping needed, unlike an independently-fit Hz depth.
            The depth in Hz (comparable with other kernels' amplitudes) is
            f_dip * B.
        tau : seconds. Shared time constant for dip recovery AND peak-bump
            dynamics -- not comparable across kernels.
        A_peak : Hz. Literal peak height of the delayed excitatory bump above
            the dip-recovery curve, at t=tau, trial m=0 (peak-normalized).
        alpha_B : 1/trial (log-scale). Trial-modulation of B (dip term scales
            proportionally, since it's a fixed fraction of B).
        alpha_peak : 1/trial (log-scale). Trial-modulation of A_peak.
        """

        def _func(t: np.ndarray, trial: np.ndarray, params: List[float]) -> np.ndarray:
            B, f_dip, tau, A_peak, alpha_B, alpha_peak = params

            mod_B = B * xp.exp(alpha_B * trial)
            mod_peak = A_peak * xp.exp(alpha_peak * trial)

            dip_component = mod_B * (1.0 - f_dip * xp.exp(-t / tau))
            peak_component = mod_peak * xp.e * (t / tau) * xp.exp(-t / tau)

            return dip_component + peak_component

        return RateKernel(
            name="Phototaxis Minimal Dip+Peak λ(t, m)",
            func=_func,
            param_names=["B", "f_dip", "tau", "A_peak", "alpha_B", "alpha_peak"],
            initial_guesses=[0.4, 0.5, 0.2, 0.55, 0.0, 0.0],
            bounds=[
                (0.01, 5.0),  # B (Hz)
                (0.0, 0.99),  # f_dip -- guarantees positivity for ANY B
                (0.01, 2.0),  # tau (s)
                (0.0, 27.0),  # A_peak (Hz)
                (-0.2, 0.2),  # alpha_B
                (-0.2, 0.2),  # alpha_peak
            ],
            latex_formula=(
                r"$\lambda(t, m) = B e^{\alpha_B m} \left(1 - f_{\text{dip}} e^{-t/\tau}\right)"
                r" + A_{\text{peak}} e^{\alpha_{\text{peak}} m}\, e\,(t/\tau) e^{-t/\tau}$"
            ),
        )

    @staticmethod
    def _recovering_dip(
        name: str,
        f_dip_upper: float,
        z0_dip_bounds: Tuple[float, float],
        tau_dip_bounds: Tuple[float, float],
        alpha_dip_bounds: Tuple[float, float],
    ) -> RateKernel:
        """
        lambda(t, m) = B e^(alpha_B m) (1 - depth(m) e^(-t/tau_dip)),
        depth(m) = f_dip_upper / (1 + e^-(z0_dip + alpha_dip m)) in (0, f_dip_upper)
        for any parameters and trial, so the rate stays positive without
        box-bounding the depth itself.
        """

        def _func(t: np.ndarray, trial: np.ndarray, params: List[float]) -> np.ndarray:
            B, z0_dip, tau_dip, alpha_B, alpha_dip = params
            depth = sigmoid_bounded(z0_dip + alpha_dip * trial, f_dip_upper)
            return B * xp.exp(alpha_B * trial) * (1.0 - depth * xp.exp(-t / tau_dip))

        return RateKernel(
            name=name,
            func=_func,
            constants=(f_dip_upper,),
            param_names=["B", "z0_dip", "tau_dip", "alpha_B", "alpha_dip"],
            initial_guesses=[0.4, float(logit_bounded(0.5, f_dip_upper)), 0.5, 0.0, 0.0],
            bounds=[(0.01, 10.0), z0_dip_bounds, tau_dip_bounds, (-2.0, 2.0), alpha_dip_bounds],
            latex_formula=(
                r"$\lambda(t, m) = B e^{\alpha_B m}\left(1 - \frac{" + f"{f_dip_upper}"
                r"}{1+e^{-(z_{0,\text{dip}}+\alpha_{\text{dip}} m)}}\, e^{-t/\tau_{\text{dip}}}\right)$"
            ),
        )

    @staticmethod
    def omr_lateral(f_dip_upper: float = 0.95) -> RateKernel:
        return RateKernelFactory._recovering_dip(
            "OMR lateral λ(t, m)", f_dip_upper, (-15.0, 15.0), (0.01, 5.0), (-2.0, 2.0)
        )

    @staticmethod
    def phototaxis_contra(f_dip_upper: float = 0.95) -> RateKernel:
        return RateKernelFactory._recovering_dip(
            "Phototaxis Contra λ(t, m)", f_dip_upper, (-15.0, 15.0), (0.01, 5.0), (-2.0, 2.0)
        )


    @staticmethod
    def spont() -> RateKernel:
        """
        h(t,m) = B*exp(alpha_B*m)
        """

        def _func(t: np.ndarray, trial: np.ndarray, params: List[float]) -> np.ndarray:
            B, alpha_B = params
            return B * xp.exp(alpha_B * trial)

        return RateKernel(
            name="Spontaneous λ(t, m)",
            func=_func,
            param_names=[
                "B",
                "alpha_B",
            ],
            initial_guesses=[0.4, 0.0],
            bounds=[
                (0.01, 100.0),
                (-0.5, 0.5),
            ],
            latex_formula=(r"$\lambda(t, m) = B e^{\alpha_B m}$"),
        )

    @staticmethod
    def omr_lateral_ipsi() -> RateKernel:
        """omr_lateral without its onset dip, B e^(alpha_B m): with bout history (renewal) the dip is not needed."""
        return replace(RateKernelFactory.spont(), name="OMR lateral ipsi λ(m)", latex_formula=r"$\lambda(m) = B e^{\alpha_B m}$")

    @staticmethod
    def after_looming(f_dip_upper: float = 0.95) -> RateKernel:
        return RateKernelFactory._recovering_dip(
            "Looming recovery λ(t, m)", f_dip_upper, (-10, 10), (0.05, 60.0), (-2.0, 2.0)
        )


    @staticmethod
    def omr_forward(f_dip_upper: float = 0.995) -> RateKernel:
        """
        h(t) = B*(1 - f_dip*exp(-t/tau_dip)), f_dip = sigmoid_bounded(z_dip, f_dip_upper).

        Reparametrized from a directly box-bounded f_dip in [0, 0.99): bootstrap
        fits were landing at/near that box bound (~upper CI == 0.99), right-
        censoring the reported uncertainty. z_dip has no such ceiling -- an f_dip
        that "wants" near-total suppression shows up as a large z_dip with wide
        bootstrap spread on the z-scale, not a clipped point mass at 0.99.
        """

        def _func(t: np.ndarray, trial: np.ndarray, params: List[float]) -> np.ndarray:
            B, z_dip, tau_dip = params
            f_dip = sigmoid_bounded(z_dip, f_dip_upper)
            return B * (1.0 - f_dip * xp.exp(-t / tau_dip))

        z_dip_init = float(logit_bounded(0.5, f_dip_upper))

        return RateKernel(
            name="OMR forward λ(t)",
            func=_func,
            constants=(f_dip_upper,),
            param_names=["B", "z_dip", "tau_dip"],
            initial_guesses=[0.4, z_dip_init, 0.5],
            bounds=[(0.01, 5.0), (-15.0, 15.0), (0.01, 5.0)],
            latex_formula=(
                r"$\lambda(t) = B\left(1 - \frac{" + f"{f_dip_upper}"
                r"}{1+e^{-z_{\text{dip}}}}\, e^{-t/\tau_{\text{dip}}}\right)$"
            ),
        )

    @staticmethod
    def omr_lateral_contra() -> RateKernel:
        """h(t) = B*(1 - f_dip*exp(-t/tau_dip)), f_dip box-bounded in [0, 0.99]."""

        def _func(t: np.ndarray, trial: np.ndarray, params: List[float]) -> np.ndarray:
            B, f_dip, tau_dip = params
            return B * (1.0 - f_dip * xp.exp(-t / tau_dip))

        return RateKernel(
            name="OMR lateral contra λ(t)",
            func=_func,
            param_names=["B", "f_dip", "tau_dip"],
            initial_guesses=[0.4, 0.5, 0.5],
            bounds=[(0.01, 5.0), (0.0, 0.99), (0.01, 5.0)],
            latex_formula=r"$\lambda(t) = B \left(1 - f_{\text{dip}} e^{-t/\tau_{\text{dip}}}\right)$",
        )

    @staticmethod
    def phototaxis_dip() -> RateKernel:
        """
        lambda(t,m) = B*exp(alpha_B*m)*(1 - f_dip*exp(-t/tau_dip)): phototaxis_dip_exgaussian_peak without its peak, for
        a renewal process whose onset transient comes from the fish's bouts falling into step with the light.
        """

        def _func(t: np.ndarray, trial: np.ndarray, params: List[float]) -> np.ndarray:
            B, f_dip, tau_dip, alpha_B = params
            return B * xp.exp(alpha_B * trial) * (1.0 - f_dip * xp.exp(-t / tau_dip))

        return RateKernel(
            name="PhototaxisDip",
            func=_func,
            param_names=["B", "f_dip", "tau_dip", "alpha_B"],
            initial_guesses=[0.3, 0.5, 1.0, 0.0],
            bounds=[(1e-4, 20.0), (0.0, 1.0), (0.05, 20.0), (-2.0, 2.0)],
            latex_formula=r"$\lambda(t, m) = B e^{\alpha_B m}\left(1 - f_{\text{dip}} e^{-t/\tau_{\text{dip}}}\right)$",
        )

    @staticmethod
    def onset_dip() -> RateKernel:
        """
        lambda(t,m) = B*exp(alpha_B*m)*(1 - f_dip*pulse(t; t_dip, k_dip)): a brief, delayed drop of the rate after onset
        (pulse: peak_normalized_pulse, 0 at onset, 1 at t_dip), e.g. every bout stalling a moment when the light changes.
        """

        def _func(t: np.ndarray, trial: np.ndarray, params: List[float]) -> np.ndarray:
            B, f_dip, t_dip, k_dip, alpha_B = params
            return B * xp.exp(alpha_B * trial) * (1.0 - f_dip * peak_normalized_pulse(t, t_dip, k_dip))

        return RateKernel(
            name="OnsetDip",
            func=_func,
            param_names=["B", "f_dip", "t_dip", "k_dip", "alpha_B"],
            initial_guesses=[3.0, 0.6, 0.13, 2.0, 0.0],
            bounds=[(1e-4, 50.0), (0.0, 0.99), (0.02, 3.0), (0.3, 20.0), (-2.0, 2.0)],
            latex_formula=r"$\lambda(t, m) = B e^{\alpha_B m}\left(1 - f_{\text{dip}}\,p(t; t_{\text{dip}}, k_{\text{dip}})\right),\ "
                          r"p(t; t_p, k) = (t/t_p)^k e^{k(1 - t/t_p)}$",
        )

    @staticmethod
    def phototaxis_dip_exgaussian_peak(
        tau_dip_init: float = 1.0,
        tau_dip_bounds: Tuple[float, float] = (0.05, 20.0),
        mu_init: float = 0.4,
        mu_bounds: Tuple[float, float] = (0.001, 3.0),
        sigma_init: float = 0.15,
        sigma_bounds: Tuple[float, float] = (0.01, 2.0),
        tau_decay_init: float = 0.3,
        tau_decay_bounds: Tuple[float, float] = (0.01, 5.0),
    ) -> RateKernel:
        """
        lambda(t,m) = B*exp(alpha_B*m)*(1 - f_dip*exp(-t/tau_dip))
                    + A_peak*exp(alpha_peak*m) * exGaussian(t; mu, sigma, tau_decay)

        mu/sigma control the onset location/sharpness of the peak
        (analogous to a Gaussian rise), tau_decay is an independent
        exponential-tail rate -- as tau_decay -> 0 this collapses toward a
        symmetric Gaussian peak; as sigma -> 0 it collapses toward a plain
        exponential decay from t=mu. tau_dip is independent of tau_decay.
        """

        def _func(t: np.ndarray, trial: np.ndarray, params: List[float]) -> np.ndarray:
            B, f_dip, tau_dip, A_peak, alpha_B, alpha_peak, mu, sigma, tau_decay = (
                params
            )

            baseline = (
                B * xp.exp(alpha_B * trial) * (1.0 - f_dip * xp.exp(-t / tau_dip))
            )
            height = A_peak * xp.exp(alpha_peak * trial)
            peak_shape = exgaussian_shape(t, mu, sigma, tau_decay)

            return baseline + height * peak_shape

        return RateKernel(
            name="PhototaxisDipExGaussianPeak",
            func=_func,
            param_names=[
                "B",
                "f_dip",
                "tau_dip",
                "A_peak",
                "alpha_B",
                "alpha_peak",
                "mu",
                "sigma",
                "tau_decay",
            ],
            initial_guesses=[
                0.3,
                0.5,
                tau_dip_init,
                0.3,
                0.0,
                0.0,
                mu_init,
                sigma_init,
                tau_decay_init,
            ],
            bounds=[
                (1e-4, 20.0),  # B
                (0.0, 1.0),  # f_dip
                tau_dip_bounds,  # tau_dip
                (0.001, 30.0),  # A_peak
                (-2.0, 2.0),  # alpha_B
                (-2.0, 2.0),  # alpha_peak
                mu_bounds,  # mu
                sigma_bounds,  # sigma
                tau_decay_bounds,  # tau_decay
            ],
            latex_formula=(
                r"$\lambda(t,m) = B e^{\alpha_B m}(1 - f_{\mathrm{dip}} e^{-t/\tau_{\mathrm{dip}}}) "
                r"+ A_{\mathrm{peak}} e^{\alpha_{\mathrm{peak}} m}\cdot"
                r"\mathrm{exGauss}(t;\mu,\sigma,\tau_{\mathrm{decay}})$"
            ),
        )

def event_arrays(dataset: PointProcessDataset) -> Dict[str, jnp.ndarray]:
    """Every event's time, trial, fish and whether it is real, padded (padded) with events of a phantom fish (num_fish)."""
    n = padded(len(dataset.event_times))
    fish = pad(dataset.event_fish_idx.astype(int), n, dataset.num_fish)
    return {"t": jnp.asarray(pad(dataset.event_times.astype(float), n, 0.0)), "trial": jnp.asarray(pad(dataset.event_trials_idx.astype(float), n, 0.0)),
            "fish": jnp.asarray(fish), "valid": jnp.asarray(fish < dataset.num_fish)}


def integral_arrays(dataset: PointProcessDataset, integration_dt: float) -> Dict[str, jnp.ndarray]:
    """RateKernel.integrate's trapezoid grid over a trial, the events and recorded streams (fish x trial)."""
    grid = np.append(np.arange(0, dataset.duration_s, integration_dt), dataset.duration_s)
    return {"grid": jnp.asarray(grid), "grid_weights": jnp.asarray(trapezoid_weights(grid)),
            "n": jnp.asarray(dataset.event_counts_per_stream()), "mask": jnp.asarray(dataset.fish_trial_mask, dtype=float)}


def trial_integrals(kernel: RateKernel, params: jnp.ndarray, a: Arrays) -> jnp.ndarray:
    """Integral of the kernel over each trial (RateKernel.integrate in JAX)."""
    return kernel.evaluate(a["grid"][None, :], jnp.arange(a["num_trials"])[:, None], params) @ a["grid_weights"]


class PoissonProcess(PointProcess):

    def __init__(self, kernel: RateKernel, integration_dt: float = 0.02) -> None:

        super().__init__(integration_dt)

        self.name = f"Poisson {kernel.name}"
        self.latex_formula = kernel.latex_formula
        self.kernel = kernel
        self.initial_guesses = kernel.initial_guesses
        self.bounds = kernel.bounds
        self.param_names = kernel.param_names

    def _nll(self, params: List[float], dataset: PointProcessDataset) -> float:

        # Term 1: Sum of Log Intensity at Observed Events
        event_rates = self.kernel.evaluate(
            dataset.event_times, dataset.event_trials_idx, params
        )
        sum_log_rates = np.sum(np.log(event_rates))

        # Term 2: Expected Total Events (Surface Integration over Time)
        trial_integrals = self.kernel.integrate(
            duration_s=dataset.duration_s,
            trial=np.arange(dataset.num_trials),
            params=params,
            integration_dt=self.integration_dt,
        )

        # Scale expected events by trial-specific observing fish count
        total_expected_events = np.sum(trial_integrals * dataset.n_fish_per_trial)
        return -(sum_log_rates - total_expected_events)

    def supports_jax(self) -> bool:
        return True

    def jax_arrays(self, dataset: PointProcessDataset) -> Arrays:
        return Arrays({**event_arrays(dataset), **integral_arrays(dataset, self.integration_dt)}, {"num_trials": dataset.num_trials})

    def jax_stream_terms(self, params: jnp.ndarray, a: Arrays) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        """Sum of log rates at the events, and events and expected events per stream (fish x trial)."""
        log_rates = jnp.sum(jnp.where(a["valid"], jnp.log(self.kernel.evaluate(a["t"], a["trial"], params)), 0.0))
        return log_rates, a["n"], a["mask"] * trial_integrals(self.kernel, params, a)[None, :]

    def jax_nll(self, params: jnp.ndarray, a: Arrays) -> jnp.ndarray:
        log_rates, _, expected = self.jax_stream_terms(params, a)
        return expected.sum() - log_rates

    def predict(self, t: np.ndarray, trial: Union[float, np.ndarray]) -> np.ndarray:
        self._require_fitted()

        expected_rate = self.kernel.evaluate(t, trial, self.params_)
        return expected_rate

    def compute_expected_rate(self, dataset: PointProcessDataset) -> np.ndarray:
        self._require_fitted()

        t_2d = dataset.t_centers[None, :]
        trials_2d = np.arange(dataset.num_trials)[:, None]
        expected_rate = self.predict(t_2d, trials_2d)

        return expected_rate

    def cumulative_integrated_intensity(
        self,
        t_events: np.ndarray,
        trial: float,
    ) -> np.ndarray:

        return self.kernel.cumulative_integrate(
            t_events=t_events,
            trial=trial,
            params=self.params_,
            integration_dt=self.integration_dt,
        )

    def stream_likelihood_terms(
        self, dataset: PointProcessDataset, params: List[float]
    ) -> Tuple[float, np.ndarray, np.ndarray]:
        """Sum of log rates at the events, and events and expected events per stream (fish x trial)."""
        log_rates = float(np.sum(np.log(self.kernel.evaluate(dataset.event_times, dataset.event_trials_idx, params))))
        per_trial = self.kernel.integrate(dataset.duration_s, np.arange(dataset.num_trials), params, self.integration_dt)
        return log_rates, dataset.event_counts_per_stream(), dataset.fish_trial_mask * per_trial[None, :]

    def mixed_effects_likelihood_terms(
        self, dataset: PointProcessDataset, params: List[float]
    ) -> Tuple[float, np.ndarray, np.ndarray]:

        event_rates = self.kernel.evaluate(
            dataset.event_times, dataset.event_trials_idx, params
        )
        base_ll = float(np.sum(np.log(event_rates)))

        # N_f: observed event count per fish
        N_f = np.zeros(dataset.num_fish, dtype=float)
        np.add.at(N_f, dataset.event_fish_idx, 1.0)

        # S_f: per-fish expected count under the baseline kernel
        trial_integrals = self.kernel.integrate(
            duration_s=dataset.duration_s,
            trial=np.arange(dataset.num_trials),
            params=params,
            integration_dt=self.integration_dt,
        )  # shape (num_trials,)

        S_f = (
            dataset.fish_trial_mask.astype(float) @ trial_integrals
        )  # shape (num_fish,)

        return base_ll, N_f, S_f

    def simulate_stream(
        self, dataset: PointProcessDataset, t_idx: int, gain: float, rng: np.random.Generator
    ) -> np.ndarray:
        """One stream of a fish with frailty gain `gain`, by thinning."""
        upper = gain * self._intensity_upper_bound(dataset, t_idx)
        return thin(
            lambda t, events: gain * self.kernel.evaluate(t, np.full(len(t), t_idx), self.params_),
            lambda t, events: upper,
            dataset.duration_s,
            rng,
            memoryless=True,
        )
