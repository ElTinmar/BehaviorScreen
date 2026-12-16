"""Every bout and sided types asked in order (typed_sides.py): each type is asked of the bouts of no earlier one, the likelihood is the same in JAX, and a fit recovers the oscillation and the memory."""
import numpy as np
import pytest

from BehaviorScreen.point_process.typed_sides import NO_CATEGORY, TypedSidesFrailty, SidedType, TypedSidesProcess
from BehaviorScreen.point_process.marked_process import LogOdds
from BehaviorScreen.point_process.poisson_process import RateKernelFactory
from BehaviorScreen.point_process.renewal_process import RenewalKernelFactory
from BehaviorScreen.point_process.sided_process import CONTRA, IPSI
from BehaviorScreen.point_process.tests.test_marked import design

JT, RT, FREQUENCY = 6, 8, 0.64  # megabouts codes
TRUE = {"B": 3.0, "f_dip": 0.5, "t_dip": 0.1, "k_dip": 1.0, "alpha_B": 0.0,
        "JT_z0": -1.6, "JT_alpha": 0.0, "JT_A": 1.0, "JT_alpha_A": 0.0, "JT_t_peak": 0.15,
        "JT_osc_a1": 0.15, "JT_osc_b1": 0.3, "JT_osc_a2": -0.15, "JT_osc_b2": -0.2, "JT_osc_alpha": 0.0,
        "JT_side_z0": 1.0, "JT_side_alpha": 0.0, "RT_z0": -1.0, "RT_alpha": 0.0, "RT_side_z0": -0.3, "RT_side_alpha": 0.0,
        "JT_memory_A": 1.5, "JT_memory_t_peak": 0.25, "tau_refractory": 0.4, "k_refractory": 3.0, "s_JT": 0.6, "r_dispersion": 8.0,
        "JT_side_memory_A": 1.2, "JT_side_memory_t_peak": 0.3, "JT_interval": -0.5, "RT_interval": 0.6}


def typed_sides(memory: bool = True, side_memory: bool = False, interval: bool = False) -> TypedSidesProcess:
    hunting = SidedType("JT", (JT,), LogOdds.oscillating(LogOdds.onset_pulse(A_init=1.0, k=1.0), FREQUENCY), LogOdds.trend())
    routine = SidedType("RT", (RT,), LogOdds.trend(), LogOdds.trend())
    return TypedSidesProcess(RateKernelFactory.onset_dip(), [hunting, routine], RenewalKernelFactory.weibull_recovery(), memory=memory,
                             side_memory=side_memory, interval=interval)


def simulated(model, n_fish: int, seed: int):
    rng = np.random.default_rng(seed)
    model.set_params(np.array([TRUE[n] for n in model.param_names]))
    return model.simulate_dataset(design(rng, n_fish), rng)


def test_each_type_is_asked_each_type_of_the_bouts_of_no_earlier_one() -> None:
    model = typed_sides()
    dataset = simulated(model, 20, 0)
    category, side = dataset.marks["category"], dataset.marks["laterality"]
    assert set(np.unique(category)) <= {JT, RT, NO_CATEGORY}
    assert np.all(np.isin(side[category != NO_CATEGORY], [IPSI, CONTRA]))
    terms = model.mark_terms(dataset, model.params_)
    assert len(terms["JT"][0]) == len(category)  # every bout is asked whether it is a J-turn
    assert len(terms["RT"][0]) == np.sum(category != JT)  # the others whether it is a routine turn
    assert len(terms["RT_side"][0]) == np.sum(category == RT)
    assert model.nll(model.params_, dataset) == pytest.approx(model._nll(list(model.params_), dataset), rel=1e-9)  # JAX = NumPy
    plain = typed_sides(memory=False)
    start = np.array(plain.initial_guesses)
    assert plain.nll(start, dataset) == pytest.approx(plain._nll(list(start), dataset), rel=1e-9)


def test_the_memory_makes_j_turns_follow_j_turns() -> None:
    """After a J-turn, the next bout is a J-turn more often than after another bout."""
    dataset = simulated(typed_sides(), 40, 1)
    stream = dataset.event_fish_idx * dataset.num_trials + dataset.event_trials_idx
    order = np.lexsort((dataset.event_times, stream))
    is_jt, same = dataset.marks["category"][order] == JT, stream[order][1:] == stream[order][:-1]
    after_jt, after_other = is_jt[1:][same & is_jt[:-1]], is_jt[1:][same & ~is_jt[:-1]]
    assert after_jt.mean() > after_other.mean() + 0.1


def test_a_fit_recovers_the_oscillation_the_memory_and_the_fish_effect() -> None:
    truth = TypedSidesFrailty(typed_sides(), {"JT": ["JT"]})
    dataset = simulated(truth, 60, 2)
    fitted = TypedSidesFrailty(typed_sides(), {"JT": ["JT"]})
    start = np.array(fitted.initial_guesses)
    assert fitted.nll(start, dataset) == pytest.approx(fitted._nll(list(start), dataset), rel=1e-9)  # JAX = NumPy
    fitted.fit(dataset)
    got = dict(zip(fitted.param_names, fitted.params_))
    tolerances = {"JT_osc_b1": 0.1, "JT_osc_a2": 0.1, "JT_memory_A": 0.4, "JT_memory_t_peak": 0.08, "RT_side_z0": 0.1, "s_JT": 0.2, "JT_side_z0": 0.15}
    for name, tolerance in tolerances.items():
        assert got[name] == pytest.approx(TRUE[name], abs=tolerance), name


def test_a_fit_recovers_the_side_memory_and_the_types_following_the_gap_before() -> None:
    """J-turns pull the next ones to their side, J-turns come after short gaps and routine turns after long ones."""
    model = typed_sides(side_memory=True, interval=True)
    dataset = simulated(model, 60, 3)
    stream = dataset.event_fish_idx * dataset.num_trials + dataset.event_trials_idx
    order = np.lexsort((dataset.event_times, stream))
    jt = order[dataset.marks["category"][order] == JT]
    same_stream, close = stream[jt][1:] == stream[jt][:-1], np.diff(dataset.event_times[jt]) < 0.5
    side = dataset.marks["laterality"][jt]
    assert np.mean((side[1:] == side[:-1])[same_stream & close]) > np.mean((side[1:] == side[:-1])[same_stream & ~close]) + 0.05
    start = np.array(model.initial_guesses)
    assert model.nll(start, dataset) == pytest.approx(model._nll(list(start), dataset), rel=1e-9)  # JAX = NumPy
    model.fit(dataset)
    got = dict(zip(model.param_names, model.params_))
    for name, tolerance in {"JT_side_memory_A": 0.35, "JT_side_memory_t_peak": 0.12, "JT_interval": 0.12, "RT_interval": 0.12, "JT_memory_A": 0.4}.items():
        assert got[name] == pytest.approx(TRUE[name], abs=tolerance), name
