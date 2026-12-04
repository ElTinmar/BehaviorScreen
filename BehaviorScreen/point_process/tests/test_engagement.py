"""Engagement across trials (frailty.Engagement): its marginal against path enumeration and c = 1, its time rescaling and simulation."""
import itertools

import numpy as np
import pytest
from scipy.special import gammaln, logsumexp

from BehaviorScreen.point_process.frailty import (
    Engagement, GammaGain, GammaMixedEffectsProcess, _drive_log_z, log_nested_drive_marginal, log_nested_engaged_marginal, poisson_binomial,
    posterior_engaged_stream_gains, posterior_stream_gains, sequential_trial_drive_taus,
)
from BehaviorScreen.point_process.poisson_process import RateKernelFactory
from BehaviorScreen.point_process.renewal_process import RenewalKernelFactory, RenewalProcess

from .conftest import make_scaffold_dataset
from .test_ceiling import driven_trials, intervals
from .test_layer3_simulation_compensator_consistency import _assert_residuals_exp1_calibrated

NODES, WEIGHTS = np.polynomial.hermite_e.hermegauss(15)
LOG_WEIGHTS = np.log(WEIGHTS / WEIGHTS.sum())
FINE, FINE_WEIGHTS = np.polynomial.hermite_e.hermegauss(40)
GAIN, A = GammaGain(1.5, 1.5), 2.2


def test_always_engaged_is_the_trial_gain_alone() -> None:
    d, b, stream, S, mask, *_ = driven_trials(3, 6, 4)
    fine = (FINE, np.log(FINE_WEIGHTS / FINE_WEIGHTS.sum()))
    expected, _ = log_nested_drive_marginal(d, b, stream, S, mask, GAIN, A, *fine, np.zeros(6))
    engaged, _ = log_nested_engaged_marginal(d, b, stream, S, mask, GAIN, A, Engagement(1.0, 0.3, 0.4, 0.6), NODES, LOG_WEIGHTS, np.zeros(6))
    assert engaged == pytest.approx(expected, abs=1e-3)
    gains = posterior_engaged_stream_gains(d, b, stream, S, mask, GAIN, A, Engagement(1.0, 0.3, 0.4, 0.6), NODES, LOG_WEIGHTS, np.zeros(6))
    assert gains == pytest.approx(posterior_stream_gains(d, b, stream, S, mask, GAIN, A, *fine, np.zeros(6)), abs=1e-3)


def test_the_marginal_sums_every_path_of_states() -> None:
    d, b, stream, S, mask, *_ = driven_trials(3, 3, 4)
    chain = Engagement(0.2, 0.3, 0.4, 0.25)  # started away from the stationary share (4 / 7)
    mine, _ = log_nested_engaged_marginal(d, b, stream, S, mask, GAIN, A, chain, NODES, LOG_WEIGHTS, np.zeros(3))
    pmf = poisson_binomial(d / (d + b), stream, S.size)
    with np.errstate(divide="ignore"):
        log_coef = np.log(pmf) + gammaln(A + np.arange(pmf.shape[1])) - gammaln(A)
    log_total = np.bincount(stream, weights=np.log(d + b), minlength=S.size)
    v = np.linspace(-8, 4, 3001)
    for f in range(3):
        rows = f * 4 + np.arange(4)
        z = [_drive_log_z(log_coef[rows], log_total[rows], S[f], A, np.tile(v + level, (4, 1)))[0] for level in chain.log_levels]
        paths = [chain.log_initial[path[0]] + sum(np.log(chain.transition[i, j]) for i, j in zip(path, path[1:]))
                 + sum(z[path[m]][m] * mask[f, m] for m in range(4)) for path in itertools.product([0, 1], repeat=4)]
        expected = logsumexp(GAIN.log_prior(v) + np.log(v[1] - v[0]) + logsumexp(np.array(paths), axis=0))
        assert mine[f] == pytest.approx(expected, abs=1e-4)


def test_always_engaged_time_rescaling_is_the_trial_gain_alone() -> None:
    rng = np.random.default_rng(6)
    stream, exposure, censored = intervals(7, 6, 3)
    burst, d, b = rng.uniform(0, 0.3, len(stream)), rng.uniform(0.2, 2, len(stream)), rng.uniform(0, 1, len(stream))
    expected = sequential_trial_drive_taus(GAIN, 2.5, stream, 3, exposure, burst, d, b, censored)
    taus = sequential_trial_drive_taus(GAIN, 2.5, stream, 3, exposure, burst, d, b, censored, engagement=Engagement(1.0, 0.3, 0.4, 0.6))
    assert taus == pytest.approx(expected, abs=1e-6)


def test_paths_start_where_asked_and_settle_to_the_stationary_share() -> None:
    chain, rng = Engagement(0.2, 0.1, 0.3, 0.0), np.random.default_rng(3)
    engaged = np.array([chain.draw_path(rng, 40) for _ in range(4000)]) > 1  # an engaged s is 1 / E > 1
    assert not engaged[:, 0].any()
    assert engaged[:, -10:].mean() == pytest.approx(chain.engaged, abs=0.02)


def lag1(dataset) -> float:
    """Correlation of consecutive trials' counts over their fish's mean (pooled)."""
    counts = dataset.event_counts_per_stream().astype(float)
    residual = counts / counts.mean(axis=1, keepdims=True).clip(1e-9) - 1
    return np.corrcoef(residual[:, :-1].ravel(), residual[:, 1:].ravel())[0, 1]


def test_engaged_runs_keep_the_residuals_calibrated(rng_factory) -> None:
    base = RenewalProcess(RateKernelFactory.homogeneous_poisson(), RenewalKernelFactory.weibull_recovery(),
                          RenewalKernelFactory.burst_excitation(1.0, rate_init=1.0, relative=True))
    model = GammaMixedEffectsProcess(base, r_init=1.5, trial_gain=True, engagement=True)
    params = np.array(model.initial_guesses, dtype=float)
    chain = [model.param_names.index(name) for name in ("c_disengaged", "p_disengage", "p_engage", "p_engaged_start")]
    scaffold, rng = make_scaffold_dataset(num_fish=150, num_trials=10, duration_s=8.0), rng_factory(10)
    params[chain] = [1.0, 0.1, 0.1, 0.5]
    model.set_params(params)
    flat = lag1(model.simulate_dataset(scaffold, rng))
    params[chain] = [0.1, 0.1, 0.1, 0.5]
    model.set_params(params)
    dataset = model.simulate_dataset(scaffold, rng)
    assert lag1(dataset) > flat + 0.15  # runs of quiet trials
    _assert_residuals_exp1_calibrated(model, dataset)
