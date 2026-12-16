"""Experiments: the dataset each one is built from and the candidate models, in a fixed order."""

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

from megabouts.utils import bouts_category_name_short
from BehaviorScreen.core import SACCADE_CATEGORY_NAMES, Laterality, Stim
from BehaviorScreen.filters import FILTERS
from BehaviorScreen.point_process.frailty import (
    GammaMixedEffectsProcess,
    SideFrailty,
    LognormalFamily,
    DiscreteFamily,
    ZeroInflatedFamily,
    ZeroInflatedGammaMixedEffectsProcess,
)
from BehaviorScreen.screen.loader import BehavioralDataLoader
from BehaviorScreen.point_process.typed_sides import TypedSidesFrailty, SidedType, TypedSidesProcess
from BehaviorScreen.point_process.marked_process import (
    LogOdds, MarkedPoissonProcess, MarkedRenewalProcess, SubtypeFrailty, TurnSideFrailty, TypedPoissonProcess, TypedRenewalProcess, TypeFrailty,
)
from BehaviorScreen.point_process.point_process import PointProcess
from BehaviorScreen.point_process.poisson_process import (
    PoissonProcess,
    PreyCapture,
    RateKernel,
    RateKernelFactory,
    saturating_trials,
)
from BehaviorScreen.point_process.sided_process import SidedPoissonProcess, SidedRenewalProcess, SidedSurvivalProcess, sided_base
from BehaviorScreen.point_process.renewal_process import (
    RenewalKernel,
    RenewalKernelFactory,
    RenewalProcess,
)
from BehaviorScreen.point_process.survival_process import (
    SurvivalKernelFactory,
    SurvivalProcess,
)

IPSI, CONTRA, NONDIRECTIONAL = (
    Laterality.IPSILATERAL,
    Laterality.CONTRALATERAL,
    Laterality.NONDIRECTIONAL,
)
PHOTOTAXIS_FILTER = {"foreground_color": "[0.1, 0.1, 0.0, 1.0]"}
PREY_STIM_FREQ = 90 / (2 * 70)  # stimulus speed (deg/s) / sweep range (deg)



# Straight mutants and other strains, each compared with its wild-type background (line: reference arm).
# wik and AB measure how far background (and recording day) alone moves each behavior from WT (TL).
WT = ("WT", "danieau")
MUTANT_REFERENCES = {
    "wik": WT,
    "AB": WT,
    "lak": WT,              # atoh7 th241, TL (Tuebingen)
    "gr": WT,               # nr3c1 s357, TL (Muto et al. 2005)
    "blu": WT,              # vglut2a tc257z, TL/Tuebingen (Smear et al. 2007)
    "mecp2": ("AB", "danieau"),  # outcrossed to AB (Pietri et al. 2013)
}
CONTROL_CONDITIONS = ("vehicle", "danieau")


def control_loader(loader: BehavioralDataLoader) -> BehavioralDataLoader:
    """The fish of the control fits: the untreated arms (vehicle, danieau) of WT and of the NTR lines."""
    return loader.subset(conditions=CONTROL_CONDITIONS, exclude_lines=tuple(MUTANT_REFERENCES))


# BehavioralDataLoader arguments of each event table; an experiment names its table.
EVENT_TABLES = {
    "bouts": dict(
        category_column="category",
        category_names=bouts_category_name_short,
        tracking_column="tracking_ok",
        event_filters=FILTERS["bout"],
    ),
    "saccades": dict(
        category_column="saccade_category",
        category_names=SACCADE_CATEGORY_NAMES,
        tracking_column="tracking_ok",  # body tracking: switch to an eye-tracking flag once qc writes one
        event_filters=FILTERS["saccade"],
    ),
}

# Bout categories pooled into one response per stimulus.
FLASH_ESCAPE = ["O", "SAT"]  # flash-evoked SATs match O-bends in angle, speed and latency
LOOMING_ESCAPE = ["SLC", "LLC"]
FORWARD_SWIMS = ["S1", "S2", "BS"]
LATERAL_TURNS = ["RT", "HAT"]
OKR_SWIMS = ["S1", "S2", "RT", "HAT"]

flat = RateKernelFactory.homogeneous_poisson
decay = RateKernelFactory.exponential_decay  # prey capture's simplest stimulus kernel, for teaching
gamma = GammaMixedEffectsProcess
zero_inflated = ZeroInflatedGammaMixedEffectsProcess
side_gamma = SideFrailty  # sided processes: fish gain and fish side preference


def two_class(process: PointProcess) -> PointProcess:
    """
    A fish gain on the driven rate that is either low (c < 0.3, with probability pi) or
    Gamma around the rest: more low-activity fish and fewer extremes than one Gamma.
    """
    if sided_base(process) is not None:
        return side_gamma(process, gains=ZeroInflatedFamily(fit_c=True, c_init=0.1))
    return zero_inflated(process, fit_c=True, c_init=0.1)


def poisson(kernel: RateKernel) -> PoissonProcess:
    return PoissonProcess(kernel)


def renewal(kernel: RateKernel) -> RenewalProcess:
    return RenewalProcess(kernel, RenewalKernelFactory.delayed_excitation())


def refractory_renewal(kernel: RateKernel) -> RenewalProcess:
    """
    A recovery from the last bout of any kind (refractoriness, sharp enough for the
    near-rhythmic intervals between bouts) times the stimulus-driven rate and a burst
    after the last selected bout, a multiple of it.
    """
    return RenewalProcess(kernel, RenewalKernelFactory.weibull_recovery(), stimulus_burst())


def stimulus_burst(shape_k: float = 1.0) -> RenewalKernel:
    """
    Bursts as a multiple of the stimulus-driven rate: they follow the stimulus but not the fish and
    trial gains. k = 1 (an alpha function) from the profile of k on prey_capture controls.
    """
    return RenewalKernelFactory.burst_excitation(shape_k, rate_init=2.0, relative=True)


def prey(variant: str) -> RateKernel:
    return PreyCapture.variant(variant, PREY_STIM_FREQ)


def sided(ipsi: RateKernel, contra: RateKernel) -> SidedPoissonProcess:
    return SidedPoissonProcess(ipsi, contra)


def sided_renewal(ipsi: RateKernel, contra: RateKernel, shape_k: float = 1.0) -> SidedRenewalProcess:
    return SidedRenewalProcess(ipsi, contra, RenewalKernelFactory.weibull_recovery(), stimulus_burst(shape_k))


def marked_renewal(kernel: RateKernel, turn: RateKernel, side: RateKernel, gain_on_drive: bool = False, type_name: str = "turn") -> MarkedRenewalProcess:
    """Every bout (kernel, recovery from the last bout), a turn (type_name) with log odds turn, ipsi among turns with log odds side."""
    return MarkedRenewalProcess(kernel, turn, side, RenewalKernelFactory.weibull_recovery(), gain_on_drive=gain_on_drive, type_name=type_name)


def marked_models() -> List[PointProcess]:
    """
    Every bout as one renewal process with a brief dip after onset, the stimulus in which bouts are turns
    and to which side (a transient of the side log odds); without a fish effect, with a fish gain and side
    preference, with a trial gain as well, and with trends across trials that level off and the time of day.
    Then rungs 1 and 3 without the recovery (bouts independent of each other): what refractoriness adds.
    Then rung 4 with fish that differ in how often they turn; with that, trials in which a fish engages
    or not, in runs (engagement).
    """
    bouts = lambda kernel=RateKernelFactory.onset_dip, **kw: marked_renewal(kernel(), LogOdds.trend(), LogOdds.onset_pulse(), **kw)
    levelled = lambda: saturating_trials(RateKernelFactory.onset_dip())
    independent = lambda: MarkedPoissonProcess(RateKernelFactory.onset_dip(), LogOdds.trend(), LogOdds.onset_pulse())
    return [
        marked_renewal(flat(), LogOdds.constant(), LogOdds.constant()),
        bouts(),
        side_gamma(bouts()),
        side_gamma(bouts(), trial_gain=True),
        side_gamma(bouts(levelled), trial_gain=True, time_of_day=True),
        independent(),
        side_gamma(independent(), trial_gain=True),
        TurnSideFrailty(bouts(levelled), trial_gain=True, time_of_day=True),
        TurnSideFrailty(bouts(levelled, gain_on_drive=True), trial_gain=True, time_of_day=True, engagement=True),
    ]


def lateral_motion_models(type_name: str, kind: Callable[[], RateKernel], side: Callable[[], RateKernel]) -> List[PointProcess]:
    """
    Every bout during lateral motion (gratings: OMR, pinwheel: OKR) as one renewal process with a brief dip at
    onset, whose bouts are of the sided type (type_name: turns, RT and HAT, for OMR; swims for OKR) with log odds
    kind and, if of it, ipsi with log odds side; without a fish effect, with a fish gain and side preference, a
    trial gain as well, and fish that differ in how often their bouts are of the type. Last, rungs 1 and 3
    without the recovery (bouts independent of each other).
    """
    marks = lambda: (kind(), side())
    bouts = lambda: marked_renewal(RateKernelFactory.onset_dip(), *marks(), type_name=type_name)
    independent = lambda: MarkedPoissonProcess(RateKernelFactory.onset_dip(), *marks(), type_name=type_name)
    return [
        marked_renewal(flat(), LogOdds.constant(), LogOdds.constant(), type_name=type_name),
        bouts(),
        side_gamma(bouts()),
        side_gamma(bouts(), trial_gain=True),
        TurnSideFrailty(bouts(), trial_gain=True),
        independent(),
        side_gamma(independent(), trial_gain=True),
    ]


def omr_forward_models() -> List[PointProcess]:
    """
    Every bout during forward gratings as one renewal process with a brief dip at onset (onset_dip: the bouts
    stall ~0.1 s, then catch up) whose bouts are forward swims with lasting log odds z_inf, reached quickly from
    those of the bouts started before the grating (settling_step);
    without a fish effect, with a fish gain, a trial gain as well, and fish that differ in how often they swim
    forward. Then rungs 1 and 3 without the recovery (bouts independent of each other).
    """
    bouts = lambda kernel=RateKernelFactory.onset_dip, kind=LogOdds.settling_step: TypedRenewalProcess(kernel(), kind(), RenewalKernelFactory.weibull_recovery(), "forward")
    independent = lambda: TypedPoissonProcess(RateKernelFactory.onset_dip(), LogOdds.settling_step(), "forward")
    return [
        bouts(flat, LogOdds.constant),
        bouts(),
        gamma(bouts()),
        gamma(bouts(), trial_gain=True),
        TypeFrailty(bouts(), trial_gain=True),
        independent(),
        gamma(independent(), trial_gain=True),
    ]


def omr_forward_burst_models() -> List[PointProcess]:
    """
    The best model of omr_forward_models (rung 4) with the burst swims (BS) among the forward swims as a subtype:
    a constant share of them, then one absent at onset that builds up over seconds (settling_step), then fish that
    differ in how often their forward swims are bursts.
    """
    bouts = lambda bursts: TypedRenewalProcess(RateKernelFactory.onset_dip(), LogOdds.settling_step(), RenewalKernelFactory.weibull_recovery(), "forward",
                                               subtype=("BS", bursts))
    return [
        TypeFrailty(bouts(LogOdds.constant()), trial_gain=True),
        TypeFrailty(bouts(LogOdds.settling_step(tau_init=2.0)), trial_gain=True),
        SubtypeFrailty(bouts(LogOdds.settling_step(tau_init=2.0)), trial_gain=True),
    ]


# A sided type of typed_sides_models: its name, its categories, and its kernels: the log odds of being of it and of ipsi.
TypeSpec = Tuple[str, Sequence[str], Callable[[], RateKernel], Callable[[], RateKernel]]


def typed_sides_models(spec: Sequence[TypeSpec]) -> List[PointProcess]:
    """
    Every bout as one renewal process, each of the sided types of spec asked in order (TypedSidesProcess: the first
    type's log odds are its share of all bouts), and each one ipsi or contra. First constants, then a brief dip of
    the rate at onset and the types' kernels, then bouts of the first type that make the next ones of it (memory),
    then a fish gain and fish side preference of the first type, a trial gain as well, fish that differ in how often
    their bouts are of the first type, and fish that differ in every share and side. Then the kernels' rung without
    recovery after each bout (a Poisson process): what the recovery is worth. Last, on the rung of every fish effect,
    bouts of the first type that pull the next ones of it to their side (side memory), and with it each type's share
    following the time since the bout before (interval).
    """
    def bouts(kernels: bool = True, memory: bool = False, renewal: bool = True, side_memory: bool = False, interval: bool = False) -> TypedSidesProcess:
        types = [SidedType(name, tuple(bouts_category_name_short.index(c) for c in categories), kind() if kernels else LogOdds.constant(),
                           side() if kernels else LogOdds.constant()) for name, categories, kind, side in spec]
        history = RenewalKernelFactory.weibull_recovery() if renewal else RenewalKernelFactory.no_recovery()
        return TypedSidesProcess(RateKernelFactory.onset_dip() if kernels else flat(), types, history, memory=memory, side_memory=side_memory, interval=interval)
    first = spec[0][0]
    side, every = {f"{first}_side": [f"{first}_side"]}, {key: [key] for name, *_ in spec for key in (f"{name}_side", name)}
    return [
        bouts(kernels=False),
        bouts(),
        bouts(memory=True),
        TypedSidesFrailty(bouts(memory=True), side),
        TypedSidesFrailty(bouts(memory=True), side, trial_gain=True),
        TypedSidesFrailty(bouts(memory=True), {**side, first: [first]}, trial_gain=True),
        TypedSidesFrailty(bouts(memory=True), every, trial_gain=True),
        bouts(renewal=False),
        TypedSidesFrailty(bouts(memory=True, side_memory=True), every, trial_gain=True),
        TypedSidesFrailty(bouts(memory=True, side_memory=True, interval=True), every, trial_gain=True),
    ]


def sided_survival(kernel: RateKernel) -> SidedSurvivalProcess:
    """Escapes to either side as competing risks; D: odds of escaping away (contra)."""
    return SidedSurvivalProcess(kernel)


def sided_models(
    ipsi: Callable[[], RateKernel], contra: Callable[[], RateKernel], renewal: bool = False,
    burst_shapes: Sequence[float] = (), renewal_ipsi: Optional[Callable[[], RateKernel]] = None,
) -> List[PointProcess]:
    """
    Both sides of a stimulus in one model: without a fish effect, with a fish gain, with a gain and a
    side preference, and with a trial gain as well; for bouts (renewal), the last two also as renewal
    processes with bursts that follow the stimulus, the gains scaling the stimulus-driven rate only,
    and last the renewal one with a two-class fish gain (two_class). burst_shapes: the renewal one
    with a trial gain again with other burst shapes k (a profile of k, warm-started from k = 1).
    renewal_ipsi: the ipsi kernel of the renewal models, if not ipsi.
    """
    models = [sided(ipsi(), contra()), gamma(sided(ipsi(), contra())), side_gamma(sided(ipsi(), contra()))]
    models.append(side_gamma(sided(ipsi(), contra()), trial_gain=True))
    if renewal:
        ipsi = renewal_ipsi or ipsi
        models += [side_gamma(sided_renewal(ipsi(), contra())), side_gamma(sided_renewal(ipsi(), contra()), trial_gain=True)]
        models += [side_gamma(sided_renewal(ipsi(), contra(), k), trial_gain=True) for k in burst_shapes]
        models.append(two_class(sided_renewal(ipsi(), contra())))
    return models


def renewal_hour_rungs(kernel: Callable[[], RateKernel]) -> List[PointProcess]:
    """
    The time-of-day factor (time_of_day) on a renewal ladder's winner (fish and trial gains) and on its
    first fish-gain rung without history: the effect beyond bout history, and all of it.
    """
    return [gamma(refractory_renewal(kernel()), trial_gain=True, time_of_day=True), gamma(poisson(kernel()), time_of_day=True)]


def sided_hour_rungs(
    ipsi: Callable[[], RateKernel], contra: Callable[[], RateKernel], renewal_ipsi: Optional[Callable[[], RateKernel]] = None,
) -> List[PointProcess]:
    """renewal_hour_rungs for sided_models: the renewal rung with a trial gain and the one with a side preference, without history."""
    return [side_gamma(sided_renewal((renewal_ipsi or ipsi)(), contra()), trial_gain=True, time_of_day=True),
            side_gamma(sided(ipsi(), contra()), time_of_day=True)]


def dataset(
    category: Optional[Union[str, Sequence[str]]], laterality: Optional[Union[Laterality, Sequence[Laterality]]], t_end: float,
    binning_dt: float = 0.05, **selection: Any,
) -> dict:
    """prepare_dataset arguments; category and laterality may be lists (pooled) or None (all)."""
    return dict(
        selection,
        category=category,
        laterality=laterality,
        binning_dt=binning_dt,
        t_start=0.0,
        t_end=t_end,
    )


def flat_models() -> List[PointProcess]:
    return [
        poisson(flat()),
        gamma(poisson(flat())),
        zero_inflated(poisson(flat())),
        gamma(poisson(flat()), trial_gain=True),
        gamma(refractory_renewal(flat())),
        gamma(refractory_renewal(flat()), trial_gain=True),
        two_class(refractory_renewal(flat())),
    ]


def rate_models(kernel: Callable[[], RateKernel]) -> List[PointProcess]:
    return [
        poisson(flat()),
        poisson(kernel()),
        gamma(poisson(flat())),
        gamma(poisson(kernel())),
        zero_inflated(poisson(kernel())),
        gamma(poisson(kernel()), trial_gain=True),
        gamma(refractory_renewal(kernel())),
        gamma(refractory_renewal(kernel()), trial_gain=True),
        two_class(refractory_renewal(kernel())),
    ]


def survival_models(*kernels: Callable[[], object], sided: bool = False) -> List[PointProcess]:
    """Sided ladders also predict each escape's side, ending with the fish side preference."""
    survival = lambda kernel: sided_survival(kernel()) if sided else SurvivalProcess(kernel())
    models = (
        [survival(SurvivalKernelFactory.constant_hazard)]
        + [survival(k) for k in kernels]
        + [gamma(survival(k)) for k in kernels]
    )
    return models + [side_gamma(survival(kernels[-1]))] if sided else models


Restriction = Dict[str, Union[float, Callable[[Dict[str, float]], float]]]


def experiment(
    dataset_args: dict, models: List[PointProcess], events: str = "bouts", null: Optional[PointProcess] = None,
    prune: Optional[Dict[str, Restriction]] = None,
) -> dict:
    """
    The null model describes the same data as the candidates: sided models also
    predict each event's side, so their null is the sided constant-rate model.
    It is the first rung of the ladder (models), unless a candidate already is it.
    null: another one, e.g. a candidate (a model of every bout and its type).
    prune: restrictions of the best model the prune mode tries besides its trends across trials, by label:
    parameters fixed at a value, or at a function of the fitted parameters.
    """
    if null is None:
        is_sided = sided_base(models[0]) is not None
        if models[0].is_survival:
            hazard = SurvivalKernelFactory.constant_hazard()
            null = sided_survival(hazard) if is_sided else SurvivalProcess(hazard)
        else:
            null = sided(flat(), flat()) if is_sided else poisson(flat())
    null = next((m for m in models if m.name == null.name), null)
    models = models if any(m is null for m in models) else [null] + models
    return {
        "events": events,
        "dataset": dataset_args,
        "null_model": null,
        "models": models,
        "prune": prune or {},
    }


def get_model_config() -> Dict[str, dict]:
    """
    Fresh (unfitted) models every call. The order of a ladder matters: a rung starts
    from the values fitted before it, the first one is the 'base' variant of the line
    tests, and a rung's folder carries its number (new models go at the end of a list).
    """
    looming_bump = lambda: SurvivalKernelFactory.gaussian_bump_baseline(
        t_init=5, t_bounds=(4, 6)
    )
    looming_habituating = (
        lambda: SurvivalKernelFactory.gaussian_bump_baseline_habituating(
            t_init=5, t_bounds=(4, 6)
        )
    )
    flash_bump = lambda: SurvivalKernelFactory.gaussian_bump_baseline(
        t_init=0.2, t_bounds=(0.01, 1)
    )
    flash_habituating = (
        lambda: SurvivalKernelFactory.gaussian_bump_baseline_habituating(
            t_init=0.2, t_bounds=(0.01, 1)
        )
    )
    gratings = ["grating right", "grating left"]
    marked = marked_models()
    forward, bursts = omr_forward_models(), omr_forward_burst_models()
    # prey: J-turns, a share that peaks after onset, J-turns and their side locked to the prey's back and forth
    # (fundamental and 2nd harmonic, started from prey_capture_ipsi's phases); routine turns, a flat share and a
    # contra bias that settles after onset, both with the oscillation as well; memory: hunting sequences
    osc = lambda base, init=(0.0, 0.0, 0.0, 0.0): lambda: LogOdds.oscillating(base(), PREY_STIM_FREQ, init)
    hunting = typed_sides_models([
        ("JT", ["JT"], osc(lambda: LogOdds.onset_pulse(A_init=1.0), (0.12, 0.22, -0.11, -0.17)), osc(LogOdds.onset_pulse)),
        ("RT", ["RT"], osc(LogOdds.trend), osc(lambda: LogOdds.settling_step(tau_init=0.2, A_init=-0.5))),
    ])
    # OMR: the turns' share starts low and settles; the bias toward the motion switches on from none at onset, peaks
    # ~0.5 s after onset, settles, and grows over trials until it levels off
    omr_kernels = (lambda: LogOdds.settling_step(tau_init=1.0), lambda: saturating_trials(LogOdds.gated_pulse(A_init=0.4)))
    lateral = lateral_motion_models("turn", *omr_kernels)
    # OKR: a brief rise of the swims' share after onset; a bias toward the rotation without time course within the trial
    okr_kernels = (lambda: LogOdds.onset_pulse(A_init=0.3, k=1.0), LogOdds.trend)
    rotation = lateral_motion_models("swim", *okr_kernels)
    # the same bouts by type, each with the kernels of the pooled type: OMR, high-angle then routine turns; OKR,
    # S2 then S1 swims, then turns (RT and HAT)
    lateral_types = typed_sides_models([("HAT", ["HAT"], *omr_kernels), ("RT", ["RT"], *omr_kernels)])
    rotation_types = typed_sides_models([("S2", ["S2"], *okr_kernels), ("S1", ["S1"], *okr_kernels), ("turn", ["RT", "HAT"], *okr_kernels)])

    return {
        "prey_capture_ipsi": experiment(
            dataset("JT", IPSI, 24.0, stim=Stim.PREY_CAPTURE),
            [poisson(flat())]
            + [
                poisson(prey(v))
                for v in [
                    "TimeOnly",
                    "Peak",
                    "Baseline",
                    "Peak_Baseline",
                    "Peak_Baseline_Ripple",
                    "Peak_Baseline_Shared",
                    "Peak_Baseline_Shared_Ripple",
                    "Peak_Baseline_Ripple_Shared",
                ]
            ]
            + [
                gamma(poisson(flat())),
                gamma(poisson(prey("Peak_Baseline_Ripple"))),
                zero_inflated(poisson(prey("Peak_Baseline_Ripple"))),
                zero_inflated(poisson(prey("Peak_Baseline_Ripple")), fit_c=True),
                gamma(poisson(prey("Peak_Baseline_Ripple")), trial_gain=True),
                gamma(refractory_renewal(prey("Peak_Baseline_Ripple"))),
                gamma(refractory_renewal(prey("Peak_Baseline_Ripple")), trial_gain=True),
                two_class(refractory_renewal(prey("Peak_Baseline_Ripple"))),
                poisson(decay()),
                gamma(poisson(decay())),
            ] + renewal_hour_rungs(lambda: prey("Peak_Baseline_Ripple"))
            # the time course in bins of 1, 1, 2, 4 and 8 sweeps, the same in every repetition: what the heatmaps show
            + [poisson(RateKernelFactory.piecewise_constant(tuple(k / PREY_STIM_FREQ for k in (0, 1, 2, 4, 8, 16))))],
        ),
        "prey_capture_contra": experiment(
            dataset("JT", CONTRA, 24.0, stim=Stim.PREY_CAPTURE),
            [
                poisson(flat()),
                gamma(poisson(flat())),
                zero_inflated(poisson(flat())),
                gamma(poisson(flat()), trial_gain=True),
                gamma(refractory_renewal(flat())),
                gamma(refractory_renewal(flat()), trial_gain=True),
                two_class(refractory_renewal(flat())),
            ],
        ),
        "prey_capture_convergent_saccade": experiment(
            dataset("Convergent", NONDIRECTIONAL, 24.0, stim=Stim.PREY_CAPTURE),
            [poisson(flat())]
            + [
                poisson(prey(v))
                for v in [
                    "TimeOnly",
                    "Peak",
                    "Baseline",
                    "Peak_Baseline",
                    "Peak_Baseline_Ripple",
                    "Peak_Baseline_Shared",
                    "Peak_Baseline_Shared_Ripple",
                    "Peak_Baseline_Ripple_Shared",
                ]
            ]
            + [
                gamma(poisson(flat())),
                gamma(poisson(prey("Peak_Baseline_Ripple"))),
                zero_inflated(poisson(prey("Peak_Baseline_Ripple"))),
                zero_inflated(poisson(prey("Peak_Baseline_Ripple")), fit_c=True),
                poisson(decay()),
                gamma(poisson(decay())),
                gamma(poisson(prey("Peak_Baseline_Ripple")), time_of_day=True),
            ],
            events="saccades",
        ),
        "prey_capture_divergent_saccade": experiment(
            dataset("Divergent", NONDIRECTIONAL, 24.0, stim=Stim.PREY_CAPTURE),
            [poisson(flat())]
            + [
                poisson(prey(v))
                for v in [
                    "TimeOnly",
                    "Peak",
                    "Baseline",
                    "Peak_Baseline",
                    "Peak_Baseline_Ripple",
                    "Peak_Baseline_Shared",
                    "Peak_Baseline_Shared_Ripple",
                    "Peak_Baseline_Ripple_Shared",
                ]
            ]
            + [
                gamma(poisson(flat())),
                gamma(poisson(prey("Baseline_Ripple"))),
                gamma(poisson(prey("Peak_Baseline_Ripple"))),
                zero_inflated(poisson(prey("Peak_Baseline_Ripple"))),
                zero_inflated(poisson(prey("Peak_Baseline_Ripple")), fit_c=True),
                poisson(decay()),
                gamma(poisson(decay())),
                gamma(poisson(prey("Baseline_Ripple")), time_of_day=True),
            ],
            events="saccades",
        ),
        "phototaxis_ipsi": experiment(
            dataset(
                "RT", IPSI, 24.0, stim=Stim.PHOTOTAXIS, trial_filters=PHOTOTAXIS_FILTER
            ),
            [
                poisson(flat()),
                poisson(RateKernelFactory.phototaxis_ipsi()),
                poisson(RateKernelFactory.phototaxis_dip_exgaussian_peak()),
                gamma(poisson(flat())),
                gamma(poisson(RateKernelFactory.phototaxis_ipsi())),
                gamma(poisson(RateKernelFactory.phototaxis_dip_exgaussian_peak())),
                gamma(poisson(RateKernelFactory.phototaxis_dip_exgaussian_peak()), trial_gain=True),
                gamma(refractory_renewal(RateKernelFactory.phototaxis_dip_exgaussian_peak())),
                gamma(refractory_renewal(RateKernelFactory.phototaxis_dip_exgaussian_peak()), trial_gain=True),
                two_class(refractory_renewal(RateKernelFactory.phototaxis_dip_exgaussian_peak())),
            ],
        ),
        "phototaxis_contra": experiment(
            dataset(
                "RT",
                CONTRA,
                24.0,
                stim=Stim.PHOTOTAXIS,
                trial_filters=PHOTOTAXIS_FILTER,
            ),
            rate_models(RateKernelFactory.phototaxis_contra),
        ),
        "omr_lateral_ipsi": experiment(
            dataset(LATERAL_TURNS, IPSI, 9.0, epoch_name=gratings), flat_models(),
        ),
        "omr_lateral_contra": experiment(
            dataset(LATERAL_TURNS, CONTRA, 9.0, epoch_name=gratings),
            rate_models(RateKernelFactory.omr_lateral_contra),
        ),
        "omr_forward": experiment(
            dataset(FORWARD_SWIMS, NONDIRECTIONAL, 9.0, epoch_name="grating forward"),
            rate_models(RateKernelFactory.omr_forward) + renewal_hour_rungs(RateKernelFactory.omr_forward),
        ),
        "okr_ipsi": experiment(
            dataset(OKR_SWIMS, IPSI, 9.0, stim=Stim.OKR), flat_models(),
        ),
        "okr_contra": experiment(
            dataset(OKR_SWIMS, CONTRA, 9.0, stim=Stim.OKR), flat_models(),
        ),
        # Both sides of a directional stimulus: strength (ipsi amplitudes) and directionality D
        # every bout during prey, whether it is a J-turn or a routine turn and to which side
        "prey_capture_bouts": experiment(
            dataset(["JT", "RT"], [IPSI, CONTRA], 24.0, stim=Stim.PREY_CAPTURE, all_bouts=True), hunting, null=hunting[0],
        ),
        "prey_capture": experiment(
            dataset("JT", [IPSI, CONTRA], 24.0, stim=Stim.PREY_CAPTURE),
            sided_models(lambda: prey("Peak_Baseline_Ripple"), flat, renewal=True) + [sided(decay(), flat()), side_gamma(sided(decay(), flat()))],
        ),
        "phototaxis": experiment(
            dataset("RT", [IPSI, CONTRA], 24.0, stim=Stim.PHOTOTAXIS, trial_filters=PHOTOTAXIS_FILTER),
            sided_models(RateKernelFactory.phototaxis_dip_exgaussian_peak, RateKernelFactory.phototaxis_contra, renewal=True)
            + sided_hour_rungs(RateKernelFactory.phototaxis_dip_exgaussian_peak, RateKernelFactory.phototaxis_contra)
            # the onset transient as bouts falling into step with the light (refractoriness), without a peak in the drive
            + [side_gamma(sided_renewal(RateKernelFactory.phototaxis_dip(), RateKernelFactory.phototaxis_contra()), trial_gain=True, time_of_day=True)]
            # trends across trials that level off, as the trial marginal does after about 10 trials
            + [side_gamma(sided_renewal(saturating_trials(RateKernelFactory.phototaxis_dip_exgaussian_peak()),
                                        saturating_trials(RateKernelFactory.phototaxis_contra())), trial_gain=True, time_of_day=True)]
            # a lighter-tailed fish gain than the Gamma, whose simulated fish are too active and too spread
            + [side_gamma(sided_renewal(saturating_trials(RateKernelFactory.phototaxis_dip_exgaussian_peak()),
                                        saturating_trials(RateKernelFactory.phototaxis_contra())),
                          gains=LognormalFamily(), trial_gain=True, time_of_day=True)]
            # a share of fish at a low gain c, a Gamma around the rest: more quiet fish and fewer extremes than one Gamma
            + [side_gamma(sided_renewal(saturating_trials(RateKernelFactory.phototaxis_dip_exgaussian_peak()),
                                        saturating_trials(RateKernelFactory.phototaxis_contra())),
                          gains=ZeroInflatedFamily(fit_c=True, c_init=0.1), trial_gain=True, time_of_day=True)]
            # rung 04 with a ceiling on the gains: very active fish and trials gain less than in proportion
            + [side_gamma(sided(RateKernelFactory.phototaxis_dip_exgaussian_peak(), RateKernelFactory.phototaxis_contra()), trial_gain=True, ceiling=True)]
            # rung 11 with the ceiling
            + [side_gamma(sided_renewal(saturating_trials(RateKernelFactory.phototaxis_dip_exgaussian_peak()),
                                        saturating_trials(RateKernelFactory.phototaxis_contra())), trial_gain=True, time_of_day=True, ceiling=True)]
            # rung 11 with engagement: trial gains that come in runs (a Markov chain across each fish's trials)
            + [side_gamma(sided_renewal(saturating_trials(RateKernelFactory.phototaxis_dip_exgaussian_peak()),
                                        saturating_trials(RateKernelFactory.phototaxis_contra())), trial_gain=True, time_of_day=True, engagement=True)]
            # rung 11 with an active state within trials in place of the trial gain: bouts in episodes
            + [side_gamma(sided_renewal(saturating_trials(RateKernelFactory.phototaxis_dip_exgaussian_peak()),
                                        saturating_trials(RateKernelFactory.phototaxis_contra())), time_of_day=True, active_state=True)]
            # rung 11 with a fish gain of any shape (a few atoms): the Gamma has the quiet fish's lower tail but too heavy an upper one
            + [side_gamma(sided_renewal(saturating_trials(RateKernelFactory.phototaxis_dip_exgaussian_peak()),
                                        saturating_trials(RateKernelFactory.phototaxis_contra())),
                          gains=DiscreteFamily(), trial_gain=True, time_of_day=True)],
        ),
        # every bout and its type: the onset changes how often fish swim and which bouts they do separately
        "phototaxis_bouts": experiment(
            dataset("RT", [IPSI, CONTRA], 24.0, stim=Stim.PHOTOTAXIS, trial_filters=PHOTOTAXIS_FILTER, all_bouts=True),
            marked, null=marked[0], prune={
                "side pulse k = 1": {"side_k": 1.0}, "dip k = 1": {"k_dip": 1.0}, "no time of day": {"beta_hour": 0.0},
                "linear rate trend": {"tau_m": 1000.0},
                "engaged at start as in steady state": {"p_engaged_start": lambda f: f["p_engage"] / (f["p_engage"] + f["p_disengage"])},
            },
        ),
        "omr_lateral": experiment(
            dataset(LATERAL_TURNS, [IPSI, CONTRA], 9.0, epoch_name=gratings),
            sided_models(RateKernelFactory.omr_lateral, RateKernelFactory.omr_lateral, renewal=True, renewal_ipsi=RateKernelFactory.omr_lateral_ipsi)
            + sided_hour_rungs(RateKernelFactory.omr_lateral, RateKernelFactory.omr_lateral, renewal_ipsi=RateKernelFactory.omr_lateral_ipsi),
        ),
        # every bout during lateral gratings, whether it is a turn and to which side
        "omr_lateral_bouts": experiment(
            dataset(LATERAL_TURNS, [IPSI, CONTRA], 9.0, epoch_name=gratings, all_bouts=True), lateral, null=lateral[0],
            prune={"side pulse k = 1": {"side_k": 1.0}, "dip k = 1": {"k_dip": 1.0}},
        ),
        # the same bouts as omr_lateral_bouts, each a high-angle turn, a routine turn or neither: one more mark, so a ladder of its own
        "omr_lateral_types": experiment(
            dataset(LATERAL_TURNS, [IPSI, CONTRA], 9.0, epoch_name=gratings, all_bouts=True), lateral_types, null=lateral_types[0],
        ),
        # every bout during forward gratings, and whether it is a forward swim
        "omr_forward_bouts": experiment(
            dataset(FORWARD_SWIMS, NONDIRECTIONAL, 9.0, epoch_name="grating forward", all_bouts=True), forward, null=forward[0],
            prune={"dip k = 1": {"k_dip": 1.0}},
        ),
        # the same with the burst swims among the forward swims: a model of one more mark, so a ladder of its own
        "omr_forward_bursts": experiment(
            dataset(FORWARD_SWIMS, NONDIRECTIONAL, 9.0, epoch_name="grating forward", all_bouts=True, subtype="BS"), bursts, null=bursts[0],
        ),
        "okr": experiment(
            dataset(OKR_SWIMS, [IPSI, CONTRA], 9.0, stim=Stim.OKR), sided_models(flat, flat, renewal=True) + sided_hour_rungs(flat, flat),
        ),
        # every bout during the pinwheel, whether it is a swim of OKR_SWIMS and to which side
        "okr_bouts": experiment(
            dataset(OKR_SWIMS, [IPSI, CONTRA], 9.0, stim=Stim.OKR, all_bouts=True), rotation, null=rotation[0], prune={"dip k = 1": {"k_dip": 1.0}},
        ),
        # the same bouts as okr_bouts, each an S2 or S1 swim, a turn or none of them
        "okr_types": experiment(
            dataset(OKR_SWIMS, [IPSI, CONTRA], 9.0, stim=Stim.OKR, all_bouts=True), rotation_types, null=rotation_types[0],
        ),
        "okr_conjugate_saccades": experiment(
            dataset("Conjugate", [IPSI, CONTRA], 9.0, stim=Stim.OKR), sided_models(flat, flat) + [side_gamma(sided(flat(), flat()), time_of_day=True)],
            events="saccades",
        ),
        "looming": experiment(
            dataset(LOOMING_ESCAPE, [IPSI, CONTRA], 9.0, stim=Stim.LOOMING),
            survival_models(looming_bump, looming_habituating, sided=True)
            + [side_gamma(sided_survival(looming_habituating()), time_of_day=True)],
        ),
        "looming_divergent_saccade": experiment(
            dataset("Divergent", NONDIRECTIONAL, 9.0, stim=Stim.LOOMING),
            survival_models(looming_bump, looming_habituating) + [gamma(SurvivalProcess(looming_habituating()), time_of_day=True)],
            events="saccades",
        ),
        "dark_flash": experiment(
            dataset(
                FLASH_ESCAPE, NONDIRECTIONAL, 5.0, binning_dt=0.025, epoch_name="flash dark"
            ),
            survival_models(
                flash_bump,
                flash_habituating,
                SurvivalKernelFactory.exgaussian_bump_baseline_habituating,
            ) + [gamma(SurvivalProcess(SurvivalKernelFactory.exgaussian_bump_baseline_habituating()), time_of_day=True)],
        ),
        "spont_dark": experiment(
            dataset(None, None, 24.0, epoch_name="spontaneous dark"),
            rate_models(RateKernelFactory.spont) + renewal_hour_rungs(RateKernelFactory.spont),
        ),
        "spont_bright": experiment(
            dataset(None, None, 24.0, epoch_name="spontaneous bright"),
            rate_models(RateKernelFactory.spont) + renewal_hour_rungs(RateKernelFactory.spont),
        ),
        "after_looming": experiment(
            dataset(
                None,
                None,
                49.0,
                epoch_name=["looming break after left", "looming break after right"],
            ),
            [
                gamma(poisson(RateKernelFactory.after_looming())),
                zero_inflated(poisson(RateKernelFactory.after_looming())),
                gamma(poisson(RateKernelFactory.after_looming()), trial_gain=True),
                gamma(refractory_renewal(RateKernelFactory.after_looming())),
                gamma(refractory_renewal(RateKernelFactory.after_looming()), trial_gain=True),
                two_class(refractory_renewal(RateKernelFactory.after_looming())),
            ] + renewal_hour_rungs(RateKernelFactory.after_looming),
        ),
        "okr_conjugate_contra_saccades": experiment(
            dataset("Conjugate", CONTRA, 9.0, stim=Stim.OKR),
            [
                poisson(flat()),
                gamma(poisson(flat())),
                zero_inflated(poisson(flat())),
            ],
            events="saccades",
        ),
        "okr_conjugate_ipsi_saccades": experiment(
            dataset("Conjugate", IPSI, 9.0, stim=Stim.OKR),
            [
                poisson(flat()),
                gamma(poisson(flat())),
                zero_inflated(poisson(flat())),
            ],
            events="saccades",
        ),
    }
