"""Every bout and its type (marked_process.py): a fit recovers the rate's dip and the turns' side transient; without recovery it fits worse."""
import numpy as np
import pytest

from BehaviorScreen.point_process.dataset import PointProcessDataset
from BehaviorScreen.point_process.frailty import SideFrailty
from BehaviorScreen.point_process.marked_process import NONDIRECTIONAL, LogOdds, MarkedPoissonProcess, MarkedRenewalProcess, TurnSideFrailty, TypedPoissonProcess, TypedRenewalProcess, TypeFrailty
from BehaviorScreen.point_process.poisson_process import RateKernelFactory
from BehaviorScreen.point_process.renewal_process import RenewalKernelFactory
from BehaviorScreen.point_process.sided_process import CONTRA, IPSI

TRUE = {"B": 3.0, "f_dip": 0.7, "t_dip": 0.15, "k_dip": 2.0, "alpha_B": 0.01, "turn_z0": -0.7, "turn_alpha": 0.02,
        "side_z0": -0.15, "side_alpha": 0.0, "side_A": 1.5, "side_alpha_A": 0.0, "side_t_peak": 0.2, "side_k": 1.5,
        "tau_refractory": 0.45, "k_refractory": 4.0}


def model(gain_on_drive: bool = False) -> MarkedRenewalProcess:
    return MarkedRenewalProcess(RateKernelFactory.onset_dip(), LogOdds.trend(), LogOdds.onset_pulse(), RenewalKernelFactory.weibull_recovery(), gain_on_drive=gain_on_drive)


def design(rng: np.random.Generator, n_fish: int, n_trials: int = 10) -> PointProcessDataset:
    """Streams of 24 s without events, each with the fish's last bout 0.5 to 3 s before the window, as the loader gives."""
    fish, trial = np.meshgrid(np.arange(n_fish), np.arange(n_trials), indexing="ij")
    common = dict(fish_trial_mask=np.ones((n_fish, n_trials), bool), fish_ids=np.arange(n_fish), duration_s=24.0)
    before = PointProcessDataset(event_times=-rng.uniform(0.5, 3.0, fish.size), event_trials_idx=trial.ravel(), event_fish_idx=fish.ravel(), **common)
    none = np.zeros(0, int)
    return PointProcessDataset(event_times=np.zeros(0), event_trials_idx=none, event_fish_idx=none, marks={"laterality": none, "selected": none.astype(bool)}, history=before, **common)


def simulated(rng: np.random.Generator, n_fish: int = 40) -> tuple:
    """Bouts of the true model on design's streams."""
    truth = model()
    truth.set_params(np.array([TRUE[n] for n in truth.param_names]))
    return truth, truth.simulate_dataset(design(rng, n_fish), rng)


def test_the_marks_split_every_bout_into_turns_by_side_and_others() -> None:
    truth, dataset = simulated(np.random.default_rng(0), n_fish=10)
    sides = dataset.marks["laterality"]
    assert np.mean(sides != NONDIRECTIONAL) == pytest.approx(1 / (1 + np.exp(0.7 - 0.02 * 4.5)), abs=0.03)
    fish, log_odds, is_ipsi = truth.side_terms(dataset, truth.params_)
    assert len(fish) == np.sum(sides != NONDIRECTIONAL) and np.array_equal(is_ipsi, sides[sides != NONDIRECTIONAL] == IPSI)
    assert len(dataset.history.event_times) == len(dataset.event_times) + dataset.fish_trial_mask.sum()  # and the bouts before the window
    assert truth.nll(truth.params_, dataset) == pytest.approx(truth._nll(list(truth.params_), dataset), rel=1e-6)  # JAX = NumPy


def test_a_fit_recovers_the_dip_and_the_side_transient() -> None:
    _, dataset = simulated(np.random.default_rng(1))
    fitted = model()
    fitted.fit(dataset)
    got = dict(zip(fitted.param_names, fitted.params_))
    for name, tolerance in {"B": 0.15, "f_dip": 0.15, "t_dip": 0.03, "turn_z0": 0.1, "side_A": 0.4, "side_t_peak": 0.06, "tau_refractory": 0.05}.items():
        assert got[name] == pytest.approx(TRUE[name], abs=tolerance), name


def test_side_frailty_fits_on_the_turns() -> None:
    truth, dataset = simulated(np.random.default_rng(2), n_fish=20)
    wrapped = SideFrailty(model(), trial_gain=True)
    start = np.array(wrapped.initial_guesses)
    assert wrapped.supports_jax() and wrapped.nll(start, dataset) == pytest.approx(wrapped._nll(list(start), dataset), rel=1e-9)  # gains on all bouts: in JAX
    wrapped.fit(dataset)
    assert np.isfinite(wrapped.fit_result.fun)
    rate = wrapped.compute_expected_rate(dataset, side=IPSI)
    assert rate.shape == (dataset.num_trials, len(dataset.t_centers)) and np.all(rate >= 0)


def test_bouts_with_recovery_fit_better_than_independent_ones() -> None:
    truth, dataset = simulated(np.random.default_rng(4), n_fish=20)
    independent = MarkedPoissonProcess(RateKernelFactory.onset_dip(), LogOdds.trend(), LogOdds.onset_pulse())
    start = np.array([TRUE[n] for n in independent.param_names])
    assert independent.nll(start, dataset) == pytest.approx(independent._nll(list(start), dataset), rel=1e-9)  # JAX = NumPy
    independent.fit(dataset)
    assert independent.fit_result.fun > truth.nll(truth.params_, dataset) + 100
    wrapped = SideFrailty(MarkedPoissonProcess(RateKernelFactory.onset_dip(), LogOdds.trend(), LogOdds.onset_pulse()), trial_gain=True)
    wrapped.fit(dataset)
    turns = dataset.select(laterality=IPSI).time_trial_histogram_hz.sum()
    assert wrapped.compute_expected_rate(dataset, side=IPSI).sum() == pytest.approx(turns, rel=0.1)  # the turns' share of all bouts


def test_fish_turn_propensity_is_recovered() -> None:
    rng = np.random.default_rng(5)
    truth = TurnSideFrailty(model())
    truth.set_params(np.array([TRUE.get(n, {"r_dispersion": 4.0, "s_side": 0.3, "s_turn": 0.6}.get(n)) for n in truth.param_names]))
    dataset = truth.simulate_dataset(design(rng, 40), rng)
    fitted = TurnSideFrailty(model())
    start = np.array(fitted.initial_guesses)
    assert fitted.nll(start, dataset) == pytest.approx(fitted._nll(list(start), dataset), rel=1e-9)  # JAX = NumPy
    fitted.fit(dataset)
    assert dict(zip(fitted.param_names, fitted.params_))["s_turn"] == pytest.approx(0.6, abs=0.15)
    assert fitted.fit_result.fun < SideFrailty(model()).nll(np.array([*fitted.params_[:-1]]), dataset) - 10  # beats the same fit without it


@pytest.mark.parametrize("options", [dict(trial_gain=True), dict(trial_gain=True, engagement=True), dict(active_state=True)])
def test_a_gain_on_the_whole_rate_as_the_drive_is_the_same_model(options: dict) -> None:
    """The gain paths that need a driven rate (engagement, an active state) take every bout's rate as driven: in JAX, as in NumPy."""
    _, dataset = simulated(np.random.default_rng(6), n_fish=10)
    wrapped = TurnSideFrailty(model(gain_on_drive=True), **options)
    start = np.array(wrapped.initial_guesses)
    assert wrapped.supports_jax() and wrapped.nll(start, dataset) == pytest.approx(wrapped._nll(list(start), dataset), rel=1e-9)
    if not (options.get("engagement") or options.get("active_state")):
        assert wrapped.nll(start, dataset) == pytest.approx(TurnSideFrailty(model(), **options).nll(start, dataset), rel=1e-9)


FORWARD = {"B": 3.0, "f_dip": 0.5, "t_dip": 0.2, "k_dip": 1.0, "alpha_B": 0.0, "forward_z_inf": 0.7, "forward_alpha": 0.0, "forward_A": 1.2,
           "forward_alpha_A": 0.0, "forward_tau": 1.5, "tau_refractory": 0.45, "k_refractory": 4.0, "r_dispersion": 4.0, "s_forward": 0.5}


def forward(**kw: object) -> TypedRenewalProcess:
    return TypedRenewalProcess(RateKernelFactory.onset_dip(), LogOdds.settling_step(), RenewalKernelFactory.weibull_recovery(), "forward", **kw)


def test_a_type_without_sides_is_recovered_with_its_fish_effect() -> None:
    rng = np.random.default_rng(7)
    truth = TypeFrailty(forward())
    truth.set_params(np.array([FORWARD[n] for n in truth.param_names]))
    dataset = truth.simulate_dataset(design(rng, 40), rng)
    assert set(np.unique(dataset.marks["laterality"])) == {NONDIRECTIONAL} and 0.3 < dataset.marks["selected"].mean() < 0.7
    fitted = TypeFrailty(forward())
    start = np.array(fitted.initial_guesses)
    assert fitted.supports_jax() and fitted.nll(start, dataset) == pytest.approx(fitted._nll(list(start), dataset), rel=1e-9)
    fitted.fit(dataset)
    got = dict(zip(fitted.param_names, fitted.params_))
    for name, tolerance in {"forward_z_inf": 0.25, "forward_A": 0.3, "forward_tau": 0.6, "s_forward": 0.15, "tau_refractory": 0.05}.items():
        assert got[name] == pytest.approx(FORWARD[name], abs=tolerance), name


def test_typed_gains_on_the_drive_are_the_same_model() -> None:
    _, dataset = simulated(np.random.default_rng(8), n_fish=10)  # its turns as the type
    for options in (dict(trial_gain=True), dict(trial_gain=True, engagement=True), dict(active_state=True)):
        wrapped = TypeFrailty(forward(gain_on_drive=True), **options)
        start = np.array(wrapped.initial_guesses)
        assert wrapped.nll(start, dataset) == pytest.approx(wrapped._nll(list(start), dataset), rel=1e-9), options


def test_typed_bouts_with_recovery_fit_better_than_independent_ones() -> None:
    rng = np.random.default_rng(9)
    truth = forward()
    truth.set_params(np.array([FORWARD[n] for n in truth.param_names]))
    dataset = truth.simulate_dataset(design(rng, 20), rng)
    independent = TypedPoissonProcess(RateKernelFactory.onset_dip(), LogOdds.settling_step(), "forward")
    start = np.array([FORWARD[n] for n in independent.param_names])
    assert independent.nll(start, dataset) == pytest.approx(independent._nll(list(start), dataset), rel=1e-9)  # JAX = NumPy
    independent.fit(dataset)
    assert independent.fit_result.fun > truth.nll(truth.params_, dataset) + 100
    from BehaviorScreen.point_process.frailty import Frailty, GammaFamily
    wrapped = Frailty(TypedPoissonProcess(RateKernelFactory.onset_dip(), LogOdds.settling_step(), "forward"), GammaFamily(5.0), trial_gain=True)
    wrapped.fit(dataset)
    forward_bouts = dataset.select(selected=1).time_trial_histogram_hz.sum()
    assert wrapped.compute_expected_rate(dataset, side=1, mark="selected").sum() == pytest.approx(forward_bouts, rel=0.1)


def test_the_rates_predicted_from_each_fish_s_bouts_split_into_its_bout_types() -> None:
    """conditional_rate (a gain on the drive) of each side's turns and of the other bouts: the shares of all bouts, not of the turns."""
    _, dataset = simulated(np.random.default_rng(3), n_fish=20)
    wrapped = TurnSideFrailty(model(gain_on_drive=True), trial_gain=True)
    wrapped.fit(dataset)
    for side in (IPSI, CONTRA, NONDIRECTIONAL):
        observed = dataset.select(laterality=side).time_trial_histogram_hz.sum()
        assert wrapped.conditional_rate(dataset, side=side).sum() == pytest.approx(observed, rel=0.05), side
    turns_only = SideFrailty(model(gain_on_drive=True), trial_gain=True)
    turns_only.set_params(wrapped.params_[:-1])
    assert np.all(wrapped.side_share_cv2(dataset, IPSI) > turns_only.side_share_cv2(dataset, IPSI))  # the turn propensity's spread too


BURSTS = {**FORWARD, "BS_z_inf": -1.2, "BS_alpha": 0.0, "BS_A": 2.0, "BS_alpha_A": 0.0, "BS_tau": 2.0}


def test_a_subtype_of_the_type_builds_up_as_it_does() -> None:
    """The burst swims among the forward swims: absent at onset, building up over seconds."""
    rng = np.random.default_rng(10)
    truth = TypeFrailty(forward(subtype=("BS", LogOdds.settling_step(tau_init=2.0))))
    truth.set_params(np.array([BURSTS[n] for n in truth.param_names]))
    dataset = truth.simulate_dataset(design(rng, 40), rng)
    assert not np.any(dataset.marks["subtype"] & ~dataset.marks["selected"])
    fitted = TypeFrailty(forward(subtype=("BS", LogOdds.settling_step(tau_init=2.0))))
    start = np.array(fitted.initial_guesses)
    assert fitted.nll(start, dataset) == pytest.approx(fitted._nll(list(start), dataset), rel=1e-9)  # JAX = NumPy
    fitted.fit(dataset)
    got = dict(zip(fitted.param_names, fitted.params_))
    for name, tolerance in {"forward_z_inf": 0.25, "s_forward": 0.15, "BS_z_inf": 0.25, "BS_A": 0.6, "BS_tau": 0.8}.items():
        assert got[name] == pytest.approx(BURSTS[name], abs=tolerance), name
    bursts = dataset.select(subtype=1).time_trial_histogram_hz.sum()
    assert fitted.compute_expected_rate(dataset, side=1, mark="subtype").sum() == pytest.approx(bursts, rel=0.1)


def test_per_fish_fractions_are_summarized_only_for_the_marks_a_dataset_has() -> None:
    from BehaviorScreen.point_process.gof import fish_fraction_summary
    truth, dataset = simulated(np.random.default_rng(4), 30)
    summary = fish_fraction_summary(dataset)
    assert all(np.isfinite(v) for v in summary.values())
    assert 0 < summary["fish_type_q10"] < 1 and 0 < summary["fish_ipsi_sd"] < 0.5
    turns_only = dataset.select(laterality=[IPSI, CONTRA])
    assert np.isnan(fish_fraction_summary(turns_only)["fish_type_sd"]) and np.isfinite(fish_fraction_summary(turns_only)["fish_ipsi_sd"])


def test_fish_that_differ_in_how_often_their_forward_swims_are_bursts_are_recovered() -> None:
    """SubtypeFrailty: a fish effect on the subtype's log odds, recovered with the rest; its draws in the simulation."""
    from BehaviorScreen.point_process.marked_process import SubtypeFrailty
    rng = np.random.default_rng(11)
    truth = SubtypeFrailty(forward(subtype=("BS", LogOdds.settling_step(tau_init=2.0))))
    values = {**BURSTS, "s_BS": 1.2}
    truth.set_params(np.array([values[n] for n in truth.param_names]))
    dataset = truth.simulate_dataset(design(rng, 60), rng)
    bursts = np.bincount(dataset.event_fish_idx[dataset.marks["subtype"]], minlength=dataset.num_fish)
    forward_swims = np.bincount(dataset.event_fish_idx[dataset.marks["selected"]], minlength=dataset.num_fish)
    assert np.std(bursts / np.maximum(forward_swims, 1)) > 0.08  # the fish differ well beyond counting noise
    fitted = SubtypeFrailty(forward(subtype=("BS", LogOdds.settling_step(tau_init=2.0))))
    start = np.array(fitted.initial_guesses)
    assert fitted.nll(start, dataset) == pytest.approx(fitted._nll(list(start), dataset), rel=1e-9)  # JAX = NumPy
    fitted.fit(dataset)
    got = dict(zip(fitted.param_names, fitted.params_))
    for name, tolerance in {"s_BS": 0.3, "BS_z_inf": 0.35, "s_forward": 0.15, "forward_z_inf": 0.25}.items():
        assert got[name] == pytest.approx(values[name], abs=tolerance), name
