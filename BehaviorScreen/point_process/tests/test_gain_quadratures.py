"""The fish gains' quadratures (lognormal, zero-inflated with a trial gain) and sums (discrete) against brute-force integrals."""
import numpy as np
import pytest
from scipy.special import logsumexp
from scipy.stats import gamma as gamma_distribution

from BehaviorScreen.point_process import gains_jax
from BehaviorScreen.point_process.backend import jnp
from BehaviorScreen.point_process.frailty import (
    DiscreteFamily, DiscreteGain, GammaGain, LognormalGain, ZeroInflatedGain, log_nested_drive_marginal,
)

GAIN = LognormalGain(0.7)
DISCRETE = DiscreteFamily(3)([np.log(0.2), 0.0, np.log(1.8), -0.5, 0.3])
V = np.linspace(-8, 6, 20001)  # log g
LOG_PRIOR_DV = GAIN.log_prior(V) + np.log(V[1] - V[0])


def events(seed: int, n_streams: int) -> tuple:
    rng = np.random.default_rng(seed)
    counts = rng.integers(0, 6, n_streams)
    stream = np.repeat(np.arange(n_streams), counts)
    return rng.uniform(0.2, 2.0, len(stream)), rng.uniform(0.0, 0.5, len(stream)), stream


def test_the_evidence_per_fish_matches_a_brute_force_integral() -> None:
    d, b, fish = events(0, 3)
    S = np.array([2.0, 4.0, 1.0])
    log_z, mean = GAIN.evidence_by_fish(d, b, fish, S, n_nodes=30)
    g = np.exp(V)
    for f in range(3):
        log_like = np.log(g[:, None] * d[fish == f] + b[fish == f]).sum(axis=1) - g * S[f]
        assert log_z[f] == pytest.approx(logsumexp(LOG_PRIOR_DV + log_like), abs=1e-6)
        assert mean[f] == pytest.approx(np.exp(logsumexp(LOG_PRIOR_DV + log_like + V) - logsumexp(LOG_PRIOR_DV + log_like)), rel=1e-6)


@pytest.mark.parametrize("gain", [GAIN, ZeroInflatedGain(0.3, 0.1, GammaGain(1.5, 1.5 * 0.7 / 0.97)), DISCRETE],
                         ids=["lognormal", "zero-inflated", "discrete"])
def test_the_nested_trial_marginal_matches_a_brute_force_integral(gain) -> None:
    n_trials, a = 3, 4.0
    d, b, stream = events(1, 2 * n_trials)
    S, mask = np.array([[1.0, 2.0, 0.5], [3.0, 1.0, 2.0]]), np.array([[True, True, True], [True, False, True]])
    nodes, weights = np.polynomial.hermite_e.hermegauss(60)  # a fish with a few events under a Gamma(1.5): 15 nodes are off by 1e-4
    log_z, _ = log_nested_drive_marginal(d, b, stream, S, mask, gain, a, nodes, np.log(weights / weights.sum()), np.zeros(2))
    v, h = np.linspace(-14, 4, 3601), np.linspace(1e-4, 6, 1201)
    log_h = gamma_distribution.logpdf(h, a, scale=1 / a) + np.log(h[1] - h[0])

    def log_trials(g: np.ndarray, f: int) -> np.ndarray:
        total = np.zeros(len(g))
        for m in np.flatnonzero(mask[f]):
            s = f * n_trials + m
            gh = g[:, None] * h[None, :]
            total += logsumexp(log_h + np.log(gh[..., None] * d[stream == s] + b[stream == s]).sum(axis=2) - gh * S[f, m], axis=1)
        return total

    responder = gain.responder if isinstance(gain, ZeroInflatedGain) else gain
    for f in range(2):
        if isinstance(gain, DiscreteGain):
            assert log_z[f] == pytest.approx(logsumexp(gain.log_weights + log_trials(gain.gains, f)), abs=1e-5)
            continue
        expected = logsumexp(responder.log_prior(v) + np.log(v[1] - v[0]) + log_trials(np.exp(v), f))
        if isinstance(gain, ZeroInflatedGain):
            expected = np.logaddexp(np.log(1 - gain.pi) + expected, np.log(gain.pi) + log_trials(np.array([gain.c]), f)[0])
        assert log_z[f] == pytest.approx(expected, abs=1e-5)


def test_draws_and_time_rescaling_nodes_carry_the_prior() -> None:
    assert GAIN.draw(np.random.default_rng(0), (200_000, 1)).mean() == pytest.approx(1.0, abs=0.01)
    g, log_w = GAIN.log_nodes(n_events=40.0, exposure=30.0)
    assert np.exp(logsumexp(log_w)) == pytest.approx(1.0, abs=1e-6)
    assert GAIN.dispersion == pytest.approx(1 / np.expm1(0.49))


def test_a_discrete_gain_has_mean_1_and_its_sums_match_numpy_and_jax() -> None:
    w = np.exp(DISCRETE.log_weights)
    assert w.sum() == pytest.approx(1.0) and w @ DISCRETE.gains == pytest.approx(1.0)
    d, b, fish = events(2, 3)
    S, N = np.array([2.0, 4.0, 1.0]), np.bincount(fish, minlength=3).astype(float)
    log_z, mean = DISCRETE.evidence_by_fish(d, b, fish, S, n_nodes=30)
    for f in range(3):
        terms = DISCRETE.log_weights + np.log(np.outer(DISCRETE.gains, d[fish == f]) + b[fish == f]).sum(axis=1) - DISCRETE.gains * S[f]
        assert log_z[f] == pytest.approx(logsumexp(terms)) and mean[f] == pytest.approx(np.exp(logsumexp(terms + np.log(DISCRETE.gains)) - logsumexp(terms)))
    atoms = tuple(jnp.asarray(x) for x in (np.log(DISCRETE.gains), DISCRETE.log_weights))
    jax_z = gains_jax.discrete_gain_evidence_by_fish(*(jnp.asarray(x) for x in (d, b, fish, S)), *atoms)
    assert np.asarray(jax_z) == pytest.approx(log_z)
    assert np.asarray(gains_jax.log_discrete_marginal(jnp.asarray(N), jnp.asarray(S), *atoms)) == pytest.approx(DISCRETE.log_marginal(N, S))
    tail = np.array([np.log(0.2), 0.0, np.log(1.8), -0.5, 0.3])
    log_g, log_w = gains_jax.discrete_atoms(jnp.asarray(tail), 3)
    assert np.exp(np.asarray(log_g)) == pytest.approx(DISCRETE.gains) and np.asarray(log_w) == pytest.approx(DISCRETE.log_weights)
    assert DISCRETE.draw(np.random.default_rng(0), (200_000, 1)).mean() == pytest.approx(1.0, abs=0.01)
