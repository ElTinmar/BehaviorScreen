"""
JAX versions of the gain integrals in frailty.py (same quadratures, so the same values).
Where a rule is centred adaptively (on a posterior mode, by an effective event count),
its placement is not differentiated: the integral does not depend on it.
"""
from typing import NamedTuple, Optional, Tuple

import jax
import jax.scipy.stats
from jax.scipy.special import gammaln

from . import ceiling
from .backend import jnp, segment_sum


def gauss_laguerre(n: int, alpha: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """frailty.gauss_laguerre: nodes and log-weights, one row per alpha, for the weight x^alpha e^-x."""
    k = jnp.arange(n)
    jacobi = jax.vmap(lambda d, o: jnp.diag(d) + jnp.diag(o, 1) + jnp.diag(o, -1))(
        2 * k + alpha[:, None] + 1, jnp.sqrt(k[1:] * (k[1:] + alpha[:, None]))
    )
    nodes, vectors = jnp.linalg.eigh(jacobi)
    return nodes, 2 * jnp.log(jnp.abs(vectors[:, 0, :])) + gammaln(alpha + 1)[:, None]


def _log_gain_posterior_mode(
    base_rates: jnp.ndarray, history_rates: jnp.ndarray, fish: jnp.ndarray, exposure: jnp.ndarray, shape: jnp.ndarray, rate: jnp.ndarray,
    tol: float = 1e-10,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """frailty._log_gain_posterior_mode."""
    n_fish, total_rate = exposure.shape[0], exposure + rate
    per_fish = lambda w: segment_sum(w, fish, n_fish)

    def share(v: jnp.ndarray) -> jnp.ndarray:
        driven = jnp.exp(v)[fish] * base_rates
        return jnp.where(driven + history_rates > 0, driven / jnp.where(driven + history_rates > 0, driven + history_rates, 1.0), 1.0)

    def newton(state: Tuple) -> Tuple:
        v, _, i = state
        q = share(v)
        hess = jnp.minimum(per_fish(q * (1 - q)) - total_rate * jnp.exp(v), -shape)
        step = jnp.clip((shape + per_fish(q) - total_rate * jnp.exp(v)) / hess, -1.0, 1.0)
        return v - step, jnp.max(jnp.abs(step), initial=0.0), i + 1

    v0 = jnp.log((shape + per_fish(jnp.ones_like(base_rates))) / total_rate)
    v, _, _ = jax.lax.while_loop(lambda st: (st[1] >= tol) & (st[2] < 100), newton, (v0, jnp.inf, 0))
    return v, shape + per_fish(share(v) ** 2)


def gamma_gain_evidence_by_fish(
    base_rates: jnp.ndarray, history_rates: jnp.ndarray, fish: jnp.ndarray, exposure: jnp.ndarray,
    shape: jnp.ndarray, rate: jnp.ndarray, n_nodes: int = 30,
) -> jnp.ndarray:
    """frailty.gamma_gain_evidence_by_fish: log Z per fish."""
    n_fish, total_rate = exposure.shape[0], exposure + rate
    mode, a = (jax.lax.stop_gradient(y) for y in _log_gain_posterior_mode(*(jax.lax.stop_gradient(y) for y in (base_rates, history_rates)), fish,
                                                                           *(jax.lax.stop_gradient(y) for y in (exposure, shape, rate))))
    beta = a * jnp.exp(-mode)
    x, log_w = gauss_laguerre(n_nodes, a - 1)
    g = x / beta[:, None]
    logs = jnp.log(jnp.maximum(g[fish] * base_rates[:, None] + history_rates[:, None], 1e-300))
    log_terms = log_w + x + (1 - a)[:, None] * jnp.log(x) + (shape - 1) * jnp.log(g) - total_rate[:, None] * g + segment_sum(logs, fish, n_fish)
    peak = jax.lax.stop_gradient(log_terms.max(axis=1, keepdims=True))
    return shape * jnp.log(rate) - gammaln(shape) - jnp.log(beta) + peak[:, 0] + jnp.log(jnp.exp(log_terms - peak).sum(axis=1))


def zero_inflated_gain_evidence_by_fish(
    base_rates: jnp.ndarray, history_rates: jnp.ndarray, fish: jnp.ndarray, exposure: jnp.ndarray,
    pi: jnp.ndarray, c: jnp.ndarray, shape: jnp.ndarray, rate: jnp.ndarray, n_nodes: int = 30,
) -> jnp.ndarray:
    """ZeroInflatedGain.evidence_by_fish: log Z per fish, gain c with probability pi, else Gamma(shape, rate)."""
    nonresponder = -c * exposure + segment_sum(jnp.log(jnp.maximum(c * base_rates + history_rates, 1e-300)), fish, exposure.shape[0])
    responder = gamma_gain_evidence_by_fish(base_rates, history_rates, fish, exposure, shape, rate, n_nodes)
    return jnp.logaddexp(jnp.log(jnp.maximum(pi, 1e-300)) + nonresponder, jnp.log(jnp.maximum(1.0 - pi, 1e-300)) + responder)


def log_sigmoid(x: jnp.ndarray) -> jnp.ndarray:
    return -jnp.log1p(jnp.exp(-jnp.abs(x))) - jnp.maximum(-x, 0)


def side_mixture(
    fish: jnp.ndarray, log_odds: jnp.ndarray, preferred: jnp.ndarray, s: jnp.ndarray, n_fish: int,
    nodes: jnp.ndarray, log_weights: jnp.ndarray, tol: float = 1e-10,
) -> jnp.ndarray:
    """
    Per fish, log of the integral over u ~ N(0, s^2) of prod over its events of
    sigmoid(sign (log odds + u)) / the same at u = 0 (frailty.log_normal_mixture
    of SideFrailty): Gauss-Hermite centred on the posterior mode (Newton, steps
    capped at 1) and scaled to its curvature.
    """
    sign = jnp.where(preferred, 1.0, -1.0)
    log_f = lambda u, lo: segment_sum(log_sigmoid(sign[:, None] * (lo[:, None] + u[fish])), fish, n_fish)

    def derivatives(u: jnp.ndarray, lo: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
        other = jax.nn.sigmoid(-sign * (lo + u[fish]))
        return segment_sum(sign * other, fish, n_fish), -segment_sum(other * (1 - other), fish, n_fish)

    lo, s0 = jax.lax.stop_gradient(log_odds), jax.lax.stop_gradient(s)

    def newton(state: Tuple) -> Tuple:
        mode, _, _, i = state
        grad, hess = derivatives(mode, lo)
        step = jnp.clip((grad - mode / s0**2) / (hess - 1 / s0**2), -1.0, 1.0)
        return mode - step, jnp.max(jnp.abs(step), initial=0.0), hess, i + 1

    start = (jnp.zeros(n_fish), jnp.inf, jnp.zeros(n_fish), 0)
    mode, _, hess, _ = jax.lax.while_loop(lambda st: (st[1] >= tol) & (st[3] < 100), newton, start)
    sd = 1 / jnp.sqrt(1 / s0**2 - hess)
    u = mode[:, None] + sd[:, None] * nodes
    log_mixture = log_f(u, log_odds) - log_f(jnp.zeros((n_fish, 1)), log_odds)
    return jax.scipy.special.logsumexp(log_weights + log_mixture - u**2 / (2 * s**2) + nodes**2 / 2, axis=1) + jnp.log(sd / s)


POISSON_BINOMIAL_BLOCK = 8


def poisson_binomial(p: jnp.ndarray, stream: jnp.ndarray, position: jnp.ndarray, n_streams: int, max_events: int) -> jnp.ndarray:
    """
    frailty.poisson_binomial: per stream, the distribution of the number of successes; position: each
    event's index in its stream; max_events: a multiple of POISSON_BINOMIAL_BLOCK. Checkpointed by
    blocks of events: the gradient keeps one distribution per block and per event of one block, not per event.
    """
    q = jnp.zeros((n_streams, max_events)).at[stream, position].set(p)

    def add_event(pmf: jnp.ndarray, q_j: jnp.ndarray) -> Tuple[jnp.ndarray, None]:
        q_j = q_j[:, None]
        return jnp.concatenate([pmf[:, :1] * (1 - q_j), pmf[:, 1:] * (1 - q_j) + pmf[:, :-1] * q_j], axis=1), None

    add_block = lambda pmf, q_block: (jax.lax.scan(add_event, pmf, q_block)[0], None)
    pmf0 = jnp.zeros((n_streams, max_events + 1)).at[:, 0].set(1.0)
    return jax.lax.scan(jax.checkpoint(add_block), pmf0, q.T.reshape(-1, POISSON_BINOMIAL_BLOCK, n_streams))[0]


def discrete_atoms(tail: jnp.ndarray, n_atoms: int) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """frailty.DiscreteFamily: the atoms' log gains, rescaled to E[g] = 1, and their log weights (the first atom's logit 0)."""
    z = jnp.concatenate([jnp.zeros(1), tail[n_atoms:]])
    log_w = z - jax.scipy.special.logsumexp(z)
    return tail[:n_atoms] - jax.scipy.special.logsumexp(log_w + tail[:n_atoms]), log_w


def log_discrete_marginal(N: jnp.ndarray, S: jnp.ndarray, log_g: jnp.ndarray, log_w: jnp.ndarray) -> jnp.ndarray:
    """DiscreteGain.log_marginal."""
    return jax.scipy.special.logsumexp(log_w + N[:, None] * log_g - S[:, None] * jnp.exp(log_g), axis=1)


def discrete_gain_evidence_by_fish(
    base_rates: jnp.ndarray, history_rates: jnp.ndarray, fish: jnp.ndarray, exposure: jnp.ndarray, log_g: jnp.ndarray, log_w: jnp.ndarray,
) -> jnp.ndarray:
    """DiscreteGain.evidence_by_fish: log Z per fish."""
    logs = jnp.log(jnp.maximum(base_rates[:, None] * jnp.exp(log_g) + history_rates[:, None], 1e-300))
    return jax.scipy.special.logsumexp(log_w - exposure[:, None] * jnp.exp(log_g) + segment_sum(logs, fish, exposure.shape[0]), axis=1)


class GainPrior(NamedTuple):
    """
    The fish gain's prior in v = log g: 'gamma' (g ~ Gamma(theta, rate)) or 'lognormal' (v ~ N(-theta^2/2, theta^2));
    point = (pi, c): that prior for a share 1 - pi of the fish only, the others at g = c (a zero-inflated gain).
    'discrete': atoms at log gains theta with log weights rate, the integrals sums over them.
    """

    kind: str
    theta: jnp.ndarray
    rate: Optional[jnp.ndarray] = None
    point: Optional[Tuple[jnp.ndarray, jnp.ndarray]] = None

    def log_density(self, v: jnp.ndarray) -> jnp.ndarray:
        if self.kind == "lognormal":
            return jax.scipy.stats.norm.logpdf(v, -self.theta**2 / 2, self.theta)
        return self.theta * jnp.log(self.rate) - gammaln(self.theta) + self.theta * v - self.rate * jnp.exp(v)

    def slopes(self, v: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
        if self.kind == "lognormal":
            return -(v + self.theta**2 / 2) / self.theta**2, jnp.full_like(v, -1 / self.theta**2)
        e = self.rate * jnp.exp(v)
        return self.theta - e, -e

    def frozen(self) -> "GainPrior":
        return GainPrior(self.kind, *jax.lax.stop_gradient((self.theta, self.rate)))


def _log_gain_mode(n: jnp.ndarray, S: jnp.ndarray, mask: jnp.ndarray, prior: GainPrior, a: jnp.ndarray, mode: jnp.ndarray,
                   tol: float = 1e-10) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """frailty._log_gain_mode: mode and curvature scale per fish of the nested integrand in v = log g (Newton)."""
    w, N = (n + a) * mask, (n * mask).sum(axis=1)

    def newton(state: Tuple) -> Tuple:
        mode, _, _, i = state
        e = jnp.exp(mode)
        share = S * e[:, None] / (a + S * e[:, None])
        slope, curvature = prior.slopes(mode)
        hess = curvature - (w * share * (1 - share)).sum(axis=1)
        step = jnp.clip((slope + N - (w * share).sum(axis=1)) / hess, -1.0, 1.0)
        return mode - step, jnp.max(jnp.abs(step), initial=0.0), hess, i + 1

    mode, _, hess, _ = jax.lax.while_loop(lambda st: (st[1] >= tol) & (st[3] < 100), newton, (mode, jnp.inf, -jnp.ones_like(mode), 0))
    return mode, 1 / jnp.sqrt(-hess)


def _drive_mode(drive_rates: jnp.ndarray, burst_rates: jnp.ndarray, stream: jnp.ndarray, S: jnp.ndarray, mask: jnp.ndarray, prior: GainPrior,
                a: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """frailty._drive_gain_mode from g = 1 (not differentiated)."""
    d0, b0, S0, a0 = (jax.lax.stop_gradient(x) for x in (drive_rates, burst_rates, S, a))
    n_fish, n_trials = S.shape

    def fixed_point(state: Tuple) -> Tuple:
        mode, _, _, i = state
        g_events = jnp.exp(mode)[stream // n_trials] * d0
        share = segment_sum(g_events / jnp.maximum(g_events + b0, 1e-300), stream, S.size).reshape(S.shape)
        new_mode, sd = _log_gain_mode(share, S0, mask, prior.frozen(), a0, mode)
        return new_mode, jnp.max(jnp.abs(new_mode - mode), initial=0.0), sd, i + 1

    start = (jnp.zeros(n_fish), jnp.inf, jnp.ones(n_fish), 0)
    mode, _, sd, _ = jax.lax.while_loop(lambda st: (st[1] >= 1e-10) & (st[3] < 100), fixed_point, start)
    return mode, sd


def log_nested_drive_marginal(
    drive_rates: jnp.ndarray, burst_rates: jnp.ndarray, stream: jnp.ndarray, position: jnp.ndarray, max_events: int,
    S: jnp.ndarray, mask: jnp.ndarray, prior: GainPrior, a: jnp.ndarray, nodes: jnp.ndarray, log_weights: jnp.ndarray,
) -> jnp.ndarray:
    """frailty.log_nested_drive_marginal (Horner replaced by the same sum in log space): log of the nested integral per fish."""
    n_fish, n_trials = S.shape
    total = jnp.maximum(drive_rates + burst_rates, 1e-300)
    pmf = poisson_binomial(drive_rates / total, stream, position, S.size, max_events)
    k = jnp.arange(max_events + 1)
    log_coef = jnp.where(pmf > 0, jnp.log(jnp.where(pmf > 0, pmf, 1.0)), -jnp.inf) + gammaln(a + k) - gammaln(a)
    if prior.kind == "discrete":
        v, log_measure = (jnp.broadcast_to(x, (n_fish, x.shape[0])) for x in (prior.theta, prior.rate))
    else:
        mode, sd = _drive_mode(drive_rates, burst_rates, stream, S, mask, prior, a)
        v = mode[:, None] + sd[:, None] * nodes
        log_measure = log_weights + nodes**2 / 2 + jnp.log(sd)[:, None] + 0.5 * jnp.log(2 * jnp.pi) + prior.log_density(v)
    if prior.point is not None:
        pi, c = prior.point
        v = jnp.hstack([v, jnp.full((n_fish, 1), jnp.log(jnp.maximum(c, 1e-300)))])
        log_measure = jnp.hstack([jnp.log(jnp.maximum(1 - pi, 1e-300)) + log_measure, jnp.full((n_fish, 1), jnp.log(jnp.maximum(pi, 1e-300)))])
    v_streams = jnp.repeat(v, n_trials, axis=0)
    log_c = jnp.log(a + jnp.exp(v_streams) * S.ravel()[:, None])
    log_x = v_streams - log_c
    log_poly = jax.scipy.special.logsumexp(log_coef[:, None, :] + k * log_x[:, :, None], axis=2)
    log_z = (a * jnp.log(a) + segment_sum(jnp.log(total), stream, S.size))[:, None] - a * log_c + log_poly
    return jax.scipy.special.logsumexp(log_measure + (mask.ravel()[:, None] * log_z).reshape(n_fish, n_trials, -1).sum(axis=1), axis=1)


def log_gamma_marginal(N: jnp.ndarray, S: jnp.ndarray, shape: jnp.ndarray, rate: jnp.ndarray) -> jnp.ndarray:
    """GammaGain.log_marginal: log of the integral of p(g) g^N exp(-g S) dg."""
    return shape * jnp.log(rate) - gammaln(shape) + gammaln(N + shape) - (N + shape) * jnp.log(S + rate)


def log_zero_inflated_marginal(N: jnp.ndarray, S: jnp.ndarray, pi: jnp.ndarray, c: jnp.ndarray, no_rate: bool,
                               shape: jnp.ndarray, rate: jnp.ndarray) -> jnp.ndarray:
    """ZeroInflatedGain.log_marginal; no_rate: non-responders have c = 0 (no events at all)."""
    nonresponder = jnp.where(N == 0, 0.0, -jnp.inf) if no_rate else N * jnp.log(c) - c * S
    return jnp.logaddexp(jnp.log(jnp.maximum(pi, 1e-300)) + nonresponder,
                         jnp.log(jnp.maximum(1.0 - pi, 1e-300)) + log_gamma_marginal(N, S, shape, rate))


def log_nested_gamma_marginal(n: jnp.ndarray, S: jnp.ndarray, mask: jnp.ndarray, prior: GainPrior, a: jnp.ndarray,
                              nodes: jnp.ndarray, log_weights: jnp.ndarray) -> jnp.ndarray:
    """frailty.log_nested_gamma_marginal: per fish, a gain g ~ prior and a trial gain h ~ Gamma(a, a) on the whole intensity."""
    if prior.kind == "discrete":
        w, N = (n + a) * mask, (n * mask).sum(axis=1)
        log_terms = prior.rate + N[:, None] * prior.theta - jnp.einsum("ft,ftk->fk", w, jnp.log(a + S[:, :, None] * jnp.exp(prior.theta)))
        return jax.scipy.special.logsumexp(log_terms, axis=1) + (mask * (a * jnp.log(a) - gammaln(a) + gammaln(n + a))).sum(axis=1)
    n0, S0, mask0, a0 = (jax.lax.stop_gradient(x) for x in (n, S, mask, a))
    mode, sd = _log_gain_mode(n0, S0, mask0, prior.frozen(), a0, jnp.zeros(n.shape[0]))
    v = mode[:, None] + sd[:, None] * nodes
    w, N = (n + a) * mask, (n * mask).sum(axis=1)
    log_integrand = N[:, None] * v + prior.log_density(v) - jnp.einsum("ft,ftk->fk", w, jnp.log(a + S[:, :, None] * jnp.exp(v)[:, None, :]))
    constant = (mask * (a * jnp.log(a) - gammaln(a) + gammaln(n + a))).sum(axis=1)
    log_integral = jax.scipy.special.logsumexp(log_weights + log_integrand + nodes**2 / 2, axis=1) + jnp.log(sd) + 0.5 * jnp.log(2 * jnp.pi)
    return log_integral + constant


def _h_mode(x: jnp.ndarray, n: jnp.ndarray, S: jnp.ndarray, a: jnp.ndarray, kappa: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """ceiling._h_mode."""
    u = jnp.log((a + n) / (a + x * S))
    hess = -(a + n)
    for _ in range(ceiling.NEWTON_STEPS):
        y = x * jnp.exp(u)
        q = 1 / (1 + kappa * y)
        G = y * (1 + kappa) * q
        grad = a - a * jnp.exp(u) + (n - S * G) * q
        hess = jnp.minimum(-a * jnp.exp(u) - n * kappa * y * q**2 - S * G * (1 - kappa * y) * q**2, -1e-3 * (a + n))
        u = u - jnp.clip(grad / hess, -1.0, 1.0)
    return u, 1 / jnp.sqrt(-hess)


def log_h_integral(g: jnp.ndarray, n: jnp.ndarray, S: jnp.ndarray, a: jnp.ndarray, kappa: jnp.ndarray) -> jnp.ndarray:
    """ceiling.log_h_integral (the rule's placement not differentiated)."""
    g, n, S = jnp.broadcast_arrays(g, n, S)
    mode, sd = jax.lax.stop_gradient(_h_mode(g, n, S, a, kappa))
    z, w = (jnp.asarray(x) for x in ceiling.H_NODES)
    u = mode[..., None] + sd[..., None] * z
    G = (g[..., None] * jnp.exp(u)) * (1 + kappa) / (1 + kappa * g[..., None] * jnp.exp(u))
    log_f = a * u - a * jnp.exp(u) + n[..., None] * jnp.log(G) - S[..., None] * G
    terms = jnp.log(w / w.sum()) + z**2 / 2 + log_f
    return jax.scipy.special.logsumexp(terms, axis=-1) + jnp.log(sd) + 0.5 * jnp.log(2 * jnp.pi) + a * jnp.log(a) - gammaln(a)


def log_nested_ceiling_marginal(n: jnp.ndarray, S: jnp.ndarray, mask: jnp.ndarray, prior: GainPrior, a: jnp.ndarray, kappa: jnp.ndarray,
                                nodes: jnp.ndarray, log_weights: jnp.ndarray) -> jnp.ndarray:
    """ceiling.log_nested_ceiling_marginal, started from kappa = 0's mode and scale like frailty's."""
    n0, S0, mask0, a0, k0 = (jax.lax.stop_gradient(x) for x in (n, S, mask, a, kappa))
    frozen = prior.frozen()
    mode, sd = _log_gain_mode(n0, S0, mask0, frozen, a0, jnp.zeros(n.shape[0]))

    def log_terms(mode: jnp.ndarray, sd: jnp.ndarray, n, S, mask, prior, a, kappa) -> Tuple[jnp.ndarray, jnp.ndarray]:
        v = mode[:, None] + sd[:, None] * nodes
        per_trial = log_h_integral(jnp.exp(v)[:, None, :], n[:, :, None], S[:, :, None], a, kappa)
        return v, log_weights + nodes**2 / 2 + prior.log_density(v) + (mask[:, :, None] * per_trial).sum(axis=1)

    for _ in range(ceiling.RECENTRINGS):
        v, terms = log_terms(mode, sd, n0, S0, mask0, frozen, a0, k0)
        p = jnp.exp(terms - jax.scipy.special.logsumexp(terms, axis=1, keepdims=True))
        mode = (p * v).sum(axis=1)
        sd = jnp.clip(jnp.sqrt((p * (v - mode[:, None]) ** 2).sum(axis=1)), 1e-3, 3.0)
    _, terms = log_terms(mode, sd, n, S, mask, prior, a, kappa)
    return jax.scipy.special.logsumexp(terms, axis=1) + jnp.log(sd) + 0.5 * jnp.log(2 * jnp.pi)


def _log_ceiling(y: jnp.ndarray, kappa: jnp.ndarray) -> jnp.ndarray:
    return jnp.log(jnp.maximum(y * (1 + kappa) / (1 + kappa * y), 1e-300))


def _poly_moments(log_P: jnp.ndarray, log_G: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """ceiling._poly_moments."""
    k = jnp.arange(log_P.shape[-1])
    w = jax.nn.softmax(log_P + k * log_G[..., None], axis=-1)
    mean = (w * k).sum(axis=-1)
    return mean, (w * k**2).sum(axis=-1) - mean**2


def _t_poly_mode(g: jnp.ndarray, log_P: jnp.ndarray, S: jnp.ndarray, a: jnp.ndarray, kappa: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """ceiling._t_poly_mode."""
    t = jnp.cbrt(jnp.maximum(a + _poly_moments(log_P, _log_ceiling(g, kappa))[0] - 1 / 3, 1e-3) / (a + g * S))
    hess = -jnp.ones_like(t)
    for _ in range(ceiling.NEWTON_STEPS):
        y = g * t**3
        q = 1 / (1 + kappa * y)
        G = y * (1 + kappa) * q
        n, var = _poly_moments(log_P, _log_ceiling(y, kappa))
        grad = (3 * a - 1) / t - 3 * a * t**2 + (n - S * G) * 3 * q / t
        hess = (-(3 * a - 1) - 6 * a * t**3 + 9 * q**2 * (var - S * G) - 3 * (n - S * G) * (3 * kappa * q**2 * y + q)) / t**2
        hess = jnp.minimum(hess, -1e-3 * (a + n) / t**2)
        t = jnp.maximum(t - jnp.clip(grad / hess, -t / 2, t / 2), 1e-6)
    return t, 1 / jnp.sqrt(-hess)


def log_h_poly_integral(g: jnp.ndarray, log_P: jnp.ndarray, S: jnp.ndarray, a: jnp.ndarray, kappa: jnp.ndarray) -> jnp.ndarray:
    """ceiling.log_h_poly_integral (the rule's placement not differentiated)."""
    log_P = log_P[:, None, :]
    mode, sd = jax.lax.stop_gradient(_t_poly_mode(g, log_P, S, a, kappa))
    z, w = (jnp.asarray(x) for x in ceiling.H_NODES)
    t = mode[..., None] + sd[..., None] * z
    inside = t > 0
    t = jnp.where(inside, t, 1.0)
    log_G = _log_ceiling(g[..., None] * t**3, kappa)
    log_poly = jax.scipy.special.logsumexp(log_P[:, :, None, :] + jnp.arange(log_P.shape[-1]) * log_G[..., None], axis=-1)
    log_f = jnp.log(3.0) + (3 * a - 1) * jnp.log(t) - a * t**3 + log_poly - S[..., None] * jnp.exp(log_G)
    terms = jnp.where(inside, jnp.log(w / w.sum()) + z**2 / 2 + log_f, -jnp.inf)
    return jax.scipy.special.logsumexp(terms, axis=-1) + jnp.log(sd) + 0.5 * jnp.log(2 * jnp.pi) + a * jnp.log(a) - gammaln(a)


def log_nested_drive_ceiling(
    drive_rates: jnp.ndarray, burst_rates: jnp.ndarray, stream: jnp.ndarray, position: jnp.ndarray, max_events: int, S: jnp.ndarray,
    mask: jnp.ndarray, prior: GainPrior, a: jnp.ndarray, kappa: jnp.ndarray, log_mu: jnp.ndarray, nodes: jnp.ndarray, log_weights: jnp.ndarray,
) -> jnp.ndarray:
    """ceiling.log_nested_drive_ceiling from the rates (drive_rates, S: without mu_f), started like log_nested_drive_marginal."""
    n_fish, n_trials = S.shape
    total = jnp.maximum(drive_rates + burst_rates, 1e-300)
    pmf = poisson_binomial(drive_rates / total, stream, position, S.size, max_events)
    log_P = jnp.where(pmf > 0, jnp.log(jnp.where(pmf > 0, pmf, 1.0)), -jnp.inf)
    log_total = segment_sum(jnp.log(total), stream, S.size)
    mu_events = jnp.exp(log_mu)[jnp.minimum(stream // n_trials, n_fish - 1)]
    mode, sd = _drive_mode(drive_rates * mu_events, burst_rates, stream, S * jnp.exp(log_mu)[:, None], mask, prior, a)
    mode = mode - log_mu

    def node_terms(mode: jnp.ndarray, sd: jnp.ndarray, log_P, log_total, S, prior, a, kappa) -> Tuple[jnp.ndarray, jnp.ndarray]:
        v = mode[:, None] + sd[:, None] * nodes
        g = jnp.repeat(jnp.exp(v + log_mu[:, None]), n_trials, axis=0)
        log_z = (log_total[:, None] + log_h_poly_integral(g, log_P, S.ravel()[:, None], a, kappa)) * mask.ravel()[:, None]
        return v, log_weights + nodes**2 / 2 + prior.log_density(v) + log_z.reshape(n_fish, n_trials, -1).sum(axis=1)

    frozen = tuple(jax.lax.stop_gradient(x) for x in (log_P, log_total, S)) + (prior.frozen(),) + tuple(jax.lax.stop_gradient(x) for x in (a, kappa))
    for _ in range(ceiling.RECENTRINGS):
        v, terms = node_terms(mode, sd, *frozen)
        p = jnp.exp(terms - jax.scipy.special.logsumexp(terms, axis=1, keepdims=True))
        mode = (p * v).sum(axis=1)
        sd = jnp.clip(jnp.sqrt((p * (v - mode[:, None]) ** 2).sum(axis=1)), 1e-3, 3.0)
    _, terms = node_terms(mode, sd, log_P, log_total, S, prior, a, kappa)
    return jax.scipy.special.logsumexp(terms, axis=1) + jnp.log(sd) + 0.5 * jnp.log(2 * jnp.pi)


def engagement_terms(c: jnp.ndarray, p_disengage: jnp.ndarray, p_engage: jnp.ndarray, start: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """frailty.Engagement's log levels, log initial distribution and log transition matrix."""
    engaged = p_engage / (p_engage + p_disengage)
    log_levels = jnp.log(jnp.stack([c, jnp.ones_like(c)])) - jnp.log(c * (1 - engaged) + engaged)
    log_t = jnp.log(jnp.stack([jnp.stack([1 - p_engage, p_engage]), jnp.stack([p_disengage, 1 - p_disengage])]))
    return log_levels, jnp.log(jnp.stack([1 - start, start])), log_t


def log_nested_engaged_marginal(
    drive_rates: jnp.ndarray, burst_rates: jnp.ndarray, stream: jnp.ndarray, position: jnp.ndarray, max_events: int, S: jnp.ndarray,
    mask: jnp.ndarray, prior: GainPrior, a: jnp.ndarray, engagement: Tuple[jnp.ndarray, ...],
    nodes: jnp.ndarray, log_weights: jnp.ndarray, recentrings: int = 2,
) -> jnp.ndarray:
    """frailty.log_nested_engaged_marginal (engagement: c, p_disengage, p_engage, start), started from g's mode without engagement."""
    n_fish, n_trials = S.shape
    total = jnp.maximum(drive_rates + burst_rates, 1e-300)
    pmf = poisson_binomial(drive_rates / total, stream, position, S.size, max_events)
    k = jnp.arange(max_events + 1)
    log_coef = jnp.where(pmf > 0, jnp.log(jnp.where(pmf > 0, pmf, 1.0)), -jnp.inf) + gammaln(a + k) - gammaln(a)
    log_total = segment_sum(jnp.log(total), stream, S.size)
    mode, sd = _drive_mode(drive_rates, burst_rates, stream, S, mask, prior, a)

    def node_terms(mode: jnp.ndarray, sd: jnp.ndarray, log_coef, log_total, S, prior, a, engagement) -> Tuple[jnp.ndarray, jnp.ndarray]:
        log_levels, log_initial, log_t = engagement_terms(*engagement)
        v = mode[:, None] + sd[:, None] * nodes
        v_streams = jnp.repeat(v, n_trials, axis=0)[..., None] + log_levels  # streams x nodes x state
        log_c = jnp.log(a + jnp.exp(v_streams) * S.ravel()[:, None, None])
        log_poly = jax.scipy.special.logsumexp(log_coef[:, None, None, :] + k * (v_streams - log_c)[..., None], axis=-1)
        log_z = (a * jnp.log(a) + log_total)[:, None, None] - a * log_c + log_poly
        log_z = (log_z * mask.ravel()[:, None, None]).reshape(n_fish, n_trials, len(nodes), 2)

        def step(alpha: jnp.ndarray, emission: jnp.ndarray) -> Tuple[jnp.ndarray, None]:
            return jax.scipy.special.logsumexp(alpha[..., :, None] + log_t, axis=-2) + emission, None

        alpha, _ = jax.lax.scan(step, log_initial + log_z[:, 0], jnp.moveaxis(log_z[:, 1:], 1, 0))
        return v, log_weights + nodes**2 / 2 + prior.log_density(v) + jax.scipy.special.logsumexp(alpha, axis=-1)

    frozen = tuple(jax.lax.stop_gradient(x) for x in (log_coef, log_total, S)) + (prior.frozen(), jax.lax.stop_gradient(a),
                                                                                  tuple(jax.lax.stop_gradient(x) for x in engagement))
    for _ in range(recentrings):
        v, terms = node_terms(mode, sd, *frozen)
        p = jnp.exp(terms - jax.scipy.special.logsumexp(terms, axis=1, keepdims=True))
        mode = (p * v).sum(axis=1)
        sd = jnp.clip(jnp.sqrt((p * (v - mode[:, None]) ** 2).sum(axis=1)), 1e-3, 3.0)
    _, terms = node_terms(mode, sd, log_coef, log_total, S, prior, a, engagement)
    return jax.scipy.special.logsumexp(terms, axis=1) + jnp.log(sd) + 0.5 * jnp.log(2 * jnp.pi)


def active_terms(h: jnp.ndarray, k_on: jnp.ndarray, k_off: jnp.ndarray, cell_s: float) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """active_state.ActiveState's log levels, log initial distribution and log transition matrix."""
    active = k_on / (k_on + k_off)
    log_levels = jnp.log(jnp.stack([jnp.ones_like(h), h])) - jnp.log(1 - active + active * h)
    switch = 1 - jnp.exp(-(k_on + k_off) * cell_s)
    on, off = active * switch, (1 - active) * switch
    log_t = jnp.log(jnp.stack([jnp.stack([1 - on, on]), jnp.stack([off, 1 - off])]))
    return log_levels, jnp.log(jnp.stack([1 - active, active])), log_t


def log_active_marginal(
    drive_rates: jnp.ndarray, burst_rates: jnp.ndarray, event_cell: jnp.ndarray, D: jnp.ndarray, n_trials: int, shape: jnp.ndarray,
    rate: jnp.ndarray, state: Tuple[jnp.ndarray, ...], cell_s: float, nodes: jnp.ndarray, log_weights: jnp.ndarray, recentrings: int = 2,
) -> jnp.ndarray:
    """
    active_state.log_active_marginal (state: h, k_on, k_off): log per fish, started from g's mode without the state.
    Phantom events (padding) have a cell past the last, so the sums per cell drop them.
    """
    n_streams, n_cells = D.shape
    n_fish = n_streams // n_trials
    fish = jnp.minimum(event_cell // (n_cells * n_trials), n_fish)  # phantom events: fish n_fish, dropped per fish
    exposure = D.sum(axis=1).reshape(n_fish, n_trials).sum(axis=1)
    mode, curvature = (jax.lax.stop_gradient(y) for y in _log_gain_posterior_mode(
        *(jax.lax.stop_gradient(y) for y in (drive_rates, burst_rates)), fish, *(jax.lax.stop_gradient(y) for y in (exposure, shape, rate))))
    sd = 1 / jnp.sqrt(curvature)

    def node_terms(mode: jnp.ndarray, sd: jnp.ndarray, d, b, D, shape, rate, state) -> Tuple[jnp.ndarray, jnp.ndarray]:
        log_levels, log_initial, log_t = active_terms(*state, cell_s)
        v = mode[:, None] + sd[:, None] * nodes
        gs = jnp.exp(v[:, :, None] + log_levels)  # fish x nodes x state
        logs = jnp.log(jnp.maximum(d[:, None, None] * gs[jnp.minimum(fish, n_fish - 1)] + b[:, None, None], 1e-300))
        log_e = segment_sum(logs, event_cell, n_streams * n_cells).reshape(n_streams, n_cells, len(nodes), 2)
        log_e = log_e - D[:, :, None, None] * jnp.repeat(gs, n_trials, axis=0)[:, None]

        def step(alpha: jnp.ndarray, emission: jnp.ndarray) -> Tuple[jnp.ndarray, None]:
            return jax.scipy.special.logsumexp(alpha[..., :, None] + log_t, axis=-2) + emission, None

        alpha, _ = jax.lax.scan(step, log_initial + log_e[:, 0], jnp.moveaxis(log_e[:, 1:], 1, 0))
        log_lik = jax.scipy.special.logsumexp(alpha, axis=-1).reshape(n_fish, n_trials, -1).sum(axis=1)
        log_prior = shape * jnp.log(rate) - gammaln(shape) + shape * v - rate * jnp.exp(v)
        return v, log_weights + nodes**2 / 2 + log_prior + log_lik

    frozen = tuple(jax.lax.stop_gradient(x) for x in (drive_rates, burst_rates, D, shape, rate)) + (tuple(jax.lax.stop_gradient(x) for x in state),)
    for _ in range(recentrings):
        v, terms = node_terms(mode, sd, *frozen)
        p = jnp.exp(terms - jax.scipy.special.logsumexp(terms, axis=1, keepdims=True))
        mode = (p * v).sum(axis=1)
        sd = jnp.clip(jnp.sqrt((p * (v - mode[:, None]) ** 2).sum(axis=1)), 1e-3, 3.0)
    _, terms = node_terms(mode, sd, drive_rates, burst_rates, D, shape, rate, state)
    return jax.scipy.special.logsumexp(terms, axis=1) + jnp.log(sd) + 0.5 * jnp.log(2 * jnp.pi)
