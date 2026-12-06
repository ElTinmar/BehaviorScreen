"""The active state within trials (active_state.ActiveState): its marginal against h = 1 and path enumeration, its time rescaling and simulation."""
import itertools

import numpy as np
import pytest
from scipy.special import logsumexp

from BehaviorScreen.point_process.active_state import ActiveState, emissions, log_active_marginal, posterior_active_gains, sequential_active_taus
from BehaviorScreen.point_process.frailty import GammaGain, GammaMixedEffectsProcess, gamma_gain_evidence_by_fish, sequential_drive_taus
from BehaviorScreen.point_process.poisson_process import RateKernelFactory
from BehaviorScreen.point_process.renewal_process import RenewalKernelFactory, RenewalProcess

from .conftest import make_scaffold_dataset
from .test_layer3_simulation_compensator_consistency import _assert_residuals_exp1_calibrated

NODES, WEIGHTS = np.polynomial.hermite_e.hermegauss(15)
LOG_WEIGHTS = np.log(WEIGHTS / WEIGHTS.sum())
R = 1.5


def cells(seed: int, n_fish: int, n_trials: int, n_cells: int) -> tuple:
    """Events (driven and burst rates, cell) and driven exposure per stream and cell of a few fish."""
    rng = np.random.default_rng(seed)
    D = rng.uniform(0.2, 1.5, (n_fish * n_trials, n_cells))
    n = rng.poisson(D * rng.gamma(2, 0.5, (n_fish * n_trials, 1)) * 2).ravel()
    event_cell = np.repeat(np.arange(D.size), n)
    return rng.uniform(0.2, 2, len(event_cell)), rng.uniform(0, 1, len(event_cell)), event_cell, D


def test_an_active_state_like_the_quiet_one_is_the_fish_gain_alone() -> None:
    d, b, event_cell, D = cells(1, 5, 3, 6)
    fish = event_cell // (6 * 3)
    expected, _ = gamma_gain_evidence_by_fish(d, b, fish, D.sum(axis=1).reshape(5, 3).sum(axis=1), R, R)
    state = ActiveState(1.0, 0.3, 0.6)
    assert log_active_marginal(d, b, event_cell, D, 3, R, R, state, NODES, LOG_WEIGHTS) == pytest.approx(expected, abs=1e-5)
    _, fish_gains = gamma_gain_evidence_by_fish(d, b, fish, D.sum(axis=1).reshape(5, 3).sum(axis=1), R, R)
    gains = posterior_active_gains(d, b, event_cell, D, 3, R, R, state, NODES, LOG_WEIGHTS)
    assert gains == pytest.approx(np.repeat(fish_gains, 3)[:, None] * np.ones(6), abs=1e-4)


def test_the_marginal_sums_every_path_of_states() -> None:
    d, b, event_cell, D = cells(2, 2, 2, 4)
    state = ActiveState(4.0, 0.8, 1.5)
    mine = log_active_marginal(d, b, event_cell, D, 2, R, R, state, NODES, LOG_WEIGHTS)
    v = np.linspace(-8, 4, 3001)
    log_e = emissions(d, b, event_cell, D, np.tile(v, (2, 1)), 2, state.log_levels)  # streams x cells x grid x state
    log_t = np.log(state.transition)
    for f in range(2):
        streams = []
        for s in (2 * f, 2 * f + 1):
            paths = [state.log_initial[path[0]] + sum(log_t[i, j] for i, j in zip(path, path[1:])) + sum(log_e[s, c, :, path[c]] for c in range(4))
                     for path in itertools.product([0, 1], repeat=4)]
            streams.append(logsumexp(np.array(paths), axis=0))
        log_prior = GammaGain(R, R).log_prior(v)
        assert mine[f] == pytest.approx(logsumexp(log_prior + np.log(v[1] - v[0]) + sum(streams)), abs=1e-4)


def test_paths_settle_to_the_stationary_share_and_switch_at_the_rates() -> None:
    state, rng = ActiveState(5.0, 0.2, 0.6), np.random.default_rng(3)
    active = np.array([state.draw_path(rng, 400) for _ in range(300)]) > 1
    assert active.mean() == pytest.approx(state.active, abs=0.02)
    episodes = np.diff(active.astype(int), axis=1) == -1  # active to quiet
    assert episodes.sum() / active[:, :-1].sum() == pytest.approx(state.transition[1, 0], rel=0.1)


def test_an_active_state_like_the_quiet_one_rescales_time_as_the_fish_gain_alone() -> None:
    rng = np.random.default_rng(6)
    piece_interval, piece_cell, fish, censored = [], [], [], []
    for f in range(4):
        for m in range(3):
            cell, k = 0, rng.poisson(6)
            for i in range(k + 1):
                interval = len(fish)
                end = min(cell + rng.integers(0, 3), 7) if i < k else 7
                piece_interval += [interval] * (end - cell + 1)
                piece_cell += list(range(cell, end + 1))
                fish.append(f)
                censored.append(i == k)
                cell = end
    piece_interval, piece_cell, fish, censored = map(np.array, (piece_interval, piece_cell, fish, censored))
    piece_drive = rng.uniform(0, 0.4, len(piece_interval))
    burst, d, b = rng.uniform(0, 0.3, len(fish)), rng.uniform(0.2, 2, len(fish)), rng.uniform(0, 1, len(fish))
    gain = GammaGain(R, R)
    expected = sequential_drive_taus(gain, fish, np.bincount(piece_interval, weights=piece_drive), burst, d, b, censored)
    stream = np.cumsum(np.concatenate([[0], censored[:-1]]))  # every fish has 3 trials in order
    taus = sequential_active_taus(gain.log_nodes, ActiveState(1.0, 0.3, 0.6), stream, 3, censored, d, b, burst, piece_interval, piece_cell, piece_drive)
    assert taus == pytest.approx(expected, abs=1e-6)


def model() -> GammaMixedEffectsProcess:
    base = RenewalProcess(RateKernelFactory.homogeneous_poisson(), RenewalKernelFactory.weibull_recovery(), RenewalKernelFactory.burst_excitation(1.0, rate_init=0.3))
    return GammaMixedEffectsProcess(base, r_init=2.0, active_state=True)


def test_the_likelihood_and_its_jax_version_agree(rng_factory) -> None:
    import jax.numpy as jnp
    m = model()
    params = np.array(m.initial_guesses, dtype=float)
    m.set_params(params)
    dataset = m.simulate_dataset(make_scaffold_dataset(num_fish=12, num_trials=4, duration_s=6.0), rng_factory(3))
    assert float(m.jax_nll(jnp.asarray(params), m.jax_arrays(dataset))) == pytest.approx(m._nll(list(params), dataset), rel=1e-7)


def test_active_episodes_keep_the_residuals_calibrated(rng_factory) -> None:
    m = model()
    params = np.array(m.initial_guesses, dtype=float)
    params[[m.param_names.index(name) for name in ("h_active", "k_on", "k_off")]] = [6.0, 0.3, 0.8]
    m.set_params(params)
    dataset = m.simulate_dataset(make_scaffold_dataset(num_fish=120, num_trials=6, duration_s=8.0), rng_factory(11))
    _assert_residuals_exp1_calibrated(m, dataset)
