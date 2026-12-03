"""The ceiling on the gains (ceiling.py): its quadratures against brute force and kappa = 0, its time rescaling and simulation."""
import numpy as np
import pytest
from scipy.special import logsumexp
from scipy.stats import gamma as gamma_distribution

from BehaviorScreen.point_process import ceiling
from BehaviorScreen.point_process.frailty import (
    GammaGain, GammaMixedEffectsProcess, LognormalGain, _log_gain_mode, log_nested_gamma_marginal, sequential_trial_drive_taus,
)
from BehaviorScreen.point_process.poisson_process import PoissonProcess, RateKernelFactory

from .conftest import make_scaffold_dataset, simulate_dataset_from_model
from .test_layer3_simulation_compensator_consistency import _assert_residuals_exp1_calibrated

NODES, WEIGHTS = np.polynomial.hermite_e.hermegauss(15)
LOG_WEIGHTS = np.log(WEIGHTS / WEIGHTS.sum())


def counts(seed: int, n_fish: int, n_trials: int) -> tuple:
    rng = np.random.default_rng(seed)
    S = rng.uniform(0.5, 12, (n_fish, n_trials))
    mask = np.ones((n_fish, n_trials), bool)
    mask[0, -1] = False
    return rng.poisson(S * rng.gamma(2, 0.5, (n_fish, 1))).astype(float), S, mask


def marginal(n: np.ndarray, S: np.ndarray, mask: np.ndarray, gain, a: float, kappa: float) -> np.ndarray:
    mode, sd = _log_gain_mode(n, S, mask, gain, a, np.zeros(len(n)))
    return ceiling.log_nested_ceiling_marginal(n, S, mask, gain, a, kappa, NODES, LOG_WEIGHTS, mode, sd)[0]


def test_without_a_ceiling_the_marginal_is_the_closed_form() -> None:
    n, S, mask = counts(0, 6, 4)
    gain = GammaGain(1.5, 1.5)
    expected, _ = log_nested_gamma_marginal(n, S, mask, gain, 2.5, NODES, LOG_WEIGHTS, np.zeros(6))
    assert marginal(n, S, mask, gain, 2.5, 1e-10) == pytest.approx(expected, abs=1e-3)


@pytest.mark.parametrize("gain", [GammaGain(1.5, 1.5), LognormalGain(0.7)], ids=["gamma", "lognormal"])
def test_the_marginal_matches_a_brute_force_integral(gain) -> None:
    n, S, mask = counts(1, 3, 3)
    a, kappa = 2.5, 0.8
    v, h = np.linspace(-9, 4, 2601), np.linspace(1e-4, 8, 4001)
    log_h = gamma_distribution.logpdf(h, a, scale=1 / a) + np.log(h[1] - h[0])
    G = ceiling.ceiling(np.exp(v)[:, None] * h[None, :], kappa)
    for f in range(3):
        trials = sum(logsumexp(log_h + n[f, m] * np.log(G) - S[f, m] * G, axis=1) for m in np.flatnonzero(mask[f]))
        expected = logsumexp(gain.log_prior(v) + np.log(v[1] - v[0]) + trials)
        assert marginal(n, S, mask, gain, a, kappa)[f] == pytest.approx(expected, abs=1e-4)


def intervals(seed: int, n_fish: int, n_trials: int) -> tuple:
    rng = np.random.default_rng(seed)
    stream, exposure, censored = [], [], []
    for f in range(n_fish):
        g = rng.gamma(1.5, 1 / 1.5)
        for m in range(n_trials):
            k = rng.poisson(8 * g * rng.gamma(2.5, 1 / 2.5))
            stream += [f * n_trials + m] * (k + 1)
            exposure += list(rng.exponential(1.0, k + 1))
            censored += [False] * k + [True]
    return np.array(stream), np.array(exposure), np.array(censored)


def test_without_a_ceiling_time_rescaling_is_the_closed_form() -> None:
    stream, exposure, censored = intervals(2, 8, 4)
    gain, zero, one = GammaGain(1.5, 1.5), np.zeros(len(stream)), np.ones(len(stream))
    expected = sequential_trial_drive_taus(gain, 2.5, stream, 4, exposure, zero, one, zero, censored)
    taus, _ = ceiling.ceiling_trial_taus(gain, 2.5, 1e-10, stream, 4, 8, exposure, censored)
    assert np.exp(-taus) == pytest.approx(np.exp(-expected), abs=1e-4)


def test_a_ceiling_bounds_the_simulated_gains_and_keeps_the_residuals_calibrated(rng_factory) -> None:
    model = GammaMixedEffectsProcess(PoissonProcess(RateKernelFactory.homogeneous_poisson()), r_init=1.5, trial_gain=True, ceiling=True)
    model.set_params(np.array([2.0, 1.5, 2.5, 0.8]))
    rng = rng_factory(7)
    assert max(model._stream_gain(g, rng) for g in rng.gamma(1.5, 1 / 1.5, 2000)) < 1.8 / 0.8
    scaffold = make_scaffold_dataset(num_fish=120, num_trials=6, duration_s=8.0)
    dataset = simulate_dataset_from_model(model, scaffold, rng, fish_gains=model._draw_fish_gains(120, 1, rng)[:, 0])
    _assert_residuals_exp1_calibrated(model, dataset)
    moments = model._ceiling_moments()
    assert dataset.stream_event_counts.mean() == pytest.approx(2.0 * 8.0 * moments["mean"], rel=0.1)


def test_a_fit_recovers_the_ceiling_and_the_dashboard_shows_it(rng_factory) -> None:
    import matplotlib
    matplotlib.use("Agg")
    truth = GammaMixedEffectsProcess(PoissonProcess(RateKernelFactory.homogeneous_poisson()), r_init=1.5, trial_gain=True, ceiling=True)
    truth.set_params(np.array([2.0, 1.5, 2.5, 0.8]))
    rng = rng_factory(8)
    scaffold = make_scaffold_dataset(num_fish=300, num_trials=10, duration_s=8.0)
    dataset = simulate_dataset_from_model(truth, scaffold, rng, fish_gains=truth._draw_fish_gains(300, 1, rng)[:, 0])
    model = GammaMixedEffectsProcess(PoissonProcess(RateKernelFactory.homogeneous_poisson()), r_init=1.5, trial_gain=True, ceiling=True)
    model.fit(dataset)
    assert model.param_dict_["kappa"] == pytest.approx(0.8, rel=0.5)
    fig, _ = model.diagnose(dataset, gof_n_boot=3, gof_n_jobs=1)
    assert any("ceiling" in ax.get_title(loc="left") for ax in fig.axes)


def driven_trials(seed: int, n_fish: int, n_trials: int) -> tuple:
    from BehaviorScreen.point_process.frailty import _drive_ceiling_terms
    rng = np.random.default_rng(seed)
    S = rng.uniform(2, 10, (n_fish, n_trials))
    n = rng.poisson(S * rng.gamma(2, 0.5, (n_fish, 1))).ravel()
    stream = np.repeat(np.arange(S.size), n)
    d, b = rng.uniform(0.2, 2, len(stream)), rng.uniform(0, 1, len(stream))
    mask = np.ones(S.shape, bool)
    mask[0, -1] = False
    return d, b, stream, S, mask, *_drive_ceiling_terms(d, b, stream, S.size)


def drive_marginal(d, b, stream, S, mask, log_P, log_total, gain, a: float, kappa: float, log_mu: np.ndarray) -> np.ndarray:
    from BehaviorScreen.point_process.frailty import _drive_gain_mode
    mu = np.exp(log_mu)
    mode, sd = _drive_gain_mode(d * mu[stream // S.shape[1]], b, stream, S * mu[:, None], mask, gain, a, np.zeros(len(S)))
    return ceiling.log_nested_drive_ceiling(log_P, log_total, S, mask, gain, a, kappa, NODES, LOG_WEIGHTS, mode - log_mu, sd, log_mu)[0]


def test_without_a_ceiling_the_driven_marginal_is_the_closed_form() -> None:
    from BehaviorScreen.point_process.frailty import log_nested_drive_marginal
    d, b, stream, S, mask, log_P, log_total = driven_trials(3, 6, 4)
    gain, mu = GammaGain(1.5, 1.5), np.random.default_rng(4).uniform(0.5, 2, 6)
    nodes, weights = np.polynomial.hermite_e.hermegauss(40)  # the closed form's own rule, centred without recentring: finer
    expected, _ = log_nested_drive_marginal(d * mu[stream // 4], b, stream, S * mu[:, None], mask, gain, 2.2, nodes, np.log(weights / weights.sum()), np.zeros(6))
    assert drive_marginal(d, b, stream, S, mask, log_P, log_total, gain, 2.2, 1e-10, np.log(mu)) == pytest.approx(expected, abs=1e-3)


def test_the_driven_marginal_matches_a_brute_force_integral() -> None:
    d, b, stream, S, mask, log_P, log_total = driven_trials(5, 3, 3)
    gain, a, kappa, log_mu = GammaGain(1.5, 1.5), 2.2, 0.8, np.log([0.7, 1.0, 1.4])
    v, h = np.linspace(-9, 4, 521), np.linspace(1e-5, 10, 2001)
    log_h = gamma_distribution.logpdf(h, a, scale=1 / a) + np.log(h[1] - h[0])
    k = np.arange(log_P.shape[1])
    mine = drive_marginal(d, b, stream, S, mask, log_P, log_total, gain, a, kappa, log_mu)
    for f in range(3):
        log_G = np.log(ceiling.ceiling(np.exp(v + log_mu[f])[:, None] * h[None, :], kappa))
        trials = sum(log_total[s] + logsumexp(log_h + np.stack([logsumexp(log_P[s] + k * row[:, None], axis=1) for row in log_G]) - S.ravel()[s] * np.exp(log_G), axis=1)
                     for s in f * 3 + np.flatnonzero(mask[f]))
        assert mine[f] == pytest.approx(logsumexp(gain.log_prior(v) + np.log(v[1] - v[0]) + trials), abs=1e-3)


def test_without_a_ceiling_driven_time_rescaling_is_the_closed_form() -> None:
    rng = np.random.default_rng(6)
    stream, exposure, censored = intervals(7, 6, 3)
    burst, d, b = rng.uniform(0, 0.3, len(stream)), rng.uniform(0.2, 2, len(stream)), rng.uniform(0, 1, len(stream))
    gain, mu = GammaGain(1.5, 1.5), rng.uniform(0.5, 2, 6)
    fish = stream // 3
    expected = sequential_trial_drive_taus(gain, 2.5, stream, 3, exposure * mu[fish], burst, d * mu[fish], b, censored)
    taus = sequential_trial_drive_taus(gain, 2.5, stream, 3, exposure, burst, d, b, censored, kappa=1e-10, mu=mu)
    assert np.exp(-taus) == pytest.approx(np.exp(-expected), abs=1e-3)


def test_a_ceiling_on_the_driven_rate_keeps_the_residuals_calibrated(rng_factory) -> None:
    from BehaviorScreen.point_process.renewal_process import RenewalKernelFactory, RenewalProcess
    base = RenewalProcess(RateKernelFactory.homogeneous_poisson(), RenewalKernelFactory.weibull_recovery(),
                          RenewalKernelFactory.burst_excitation(1.0, rate_init=1.0, relative=True))
    model = GammaMixedEffectsProcess(base, r_init=1.5, trial_gain=True, ceiling=True)
    model.set_params(np.array(model.initial_guesses, dtype=float))
    rng = rng_factory(9)
    scaffold = make_scaffold_dataset(num_fish=100, num_trials=5, duration_s=8.0)
    dataset = simulate_dataset_from_model(model, scaffold, rng, fish_gains=model._draw_fish_gains(100, 1, rng)[:, 0])
    _assert_residuals_exp1_calibrated(model, dataset)
