"""
A ceiling on the gains: the rate scales with G(g h) = g h (1 + kappa) / (1 + kappa g h) instead of g h, linear
(G(x) = x) for kappa = 0, at most (1 + kappa) / kappa: very active fish and trials gain less than in proportion.

No closed forms: the trial gain h ~ Gamma(a, a) is integrated by Gauss-Hermite quadrature in u = log h centred
on each stream's mode (Newton), the fish gain in v = log g on nodes centred and scaled by the posterior's own
moments (recentring). Time rescaling and the fish gains' posteriors use a fixed grid in (log g, h).
"""
from typing import Dict, Tuple

import numpy as np
from scipy.special import gammaln, logsumexp
from scipy.stats import gamma as gamma_distribution

H_NODES = np.polynomial.hermite_e.hermegauss(12)  # the trial gain's rule in u = log h, for N(0, 1)
NEWTON_STEPS = 8  # Newton steps per stream for the mode of h: started from kappa = 0's, a few suffice
RECENTRINGS = 2  # moment recentrings of the fish gain's nodes, started from kappa = 0's mode and scale
GRID_V = np.linspace(-7.0, 3.0, 161)  # log g grid of time rescaling and fish gain posteriors
POSTERIOR_SPAN = 25.0  # grid points within this of a fish's highest log weight are kept


def ceiling(x: np.ndarray, kappa: float) -> np.ndarray:
    """G(x) = x (1 + kappa) / (1 + kappa x)."""
    return x * (1 + kappa) / (1 + kappa * x)


def _h_log_integrand(u: np.ndarray, x: np.ndarray, n: np.ndarray, S: np.ndarray, a: float, kappa: float) -> np.ndarray:
    """log of Gamma(a, a)'s density in u = log h times G^n e^(-G S), G = G(x e^u), up to a log a - log Gamma(a)."""
    G = ceiling(x * np.exp(u), kappa)
    return a * u - a * np.exp(u) + n * np.log(G) - S * G


def _h_mode(x: np.ndarray, n: np.ndarray, S: np.ndarray, a: float, kappa: float) -> Tuple[np.ndarray, np.ndarray]:
    """Mode and curvature scale in u of _h_log_integrand per stream and fish gain x (Newton from kappa = 0's mode)."""
    u = np.log((a + n) / (a + x * S))
    for _ in range(NEWTON_STEPS):
        y = x * np.exp(u)
        q = 1 / (1 + kappa * y)
        G = ceiling(y, kappa)
        grad = a - a * np.exp(u) + (n - S * G) * q
        hess = -a * np.exp(u) - n * kappa * y * q**2 - S * G * (1 - kappa * y) * q**2
        hess = np.minimum(hess, -1e-3 * (a + n))
        u = u - np.clip(grad / hess, -1.0, 1.0)
    return u, 1 / np.sqrt(-hess)


def log_h_integral(g: np.ndarray, n: np.ndarray, S: np.ndarray, a: float, kappa: float) -> np.ndarray:
    """log of the integral over h ~ Gamma(a, a) of G(g h)^n e^(-G(g h) S), broadcasting g, n and S."""
    g, n, S = np.broadcast_arrays(g, n, S)
    mode, sd = _h_mode(g, n, S, a, kappa)
    z, w = H_NODES
    u = mode[..., None] + sd[..., None] * z
    terms = np.log(w / w.sum()) + z**2 / 2 + _h_log_integrand(u, g[..., None], n[..., None], S[..., None], a, kappa)
    return logsumexp(terms, axis=-1) + np.log(sd) + 0.5 * np.log(2 * np.pi) + a * np.log(a) - gammaln(a)


def log_nested_ceiling_marginal(
    n: np.ndarray, S: np.ndarray, mask: np.ndarray, gain, a: float, kappa: float, nodes: np.ndarray, log_weights: np.ndarray,
    mode: np.ndarray, sd: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Per fish, log of the integral over g ~ gain of the product over its trials (mask) of log_h_integral; n, S: events
    and expected events (g = h = 1) per stream, fish x trial. The nodes in v = log g start at mode, sd (kappa = 0's)
    and are recentred RECENTRINGS times on the posterior's mean and standard deviation. Also returns those.
    """
    for recentring in range(RECENTRINGS + 1):
        v = mode[:, None] + sd[:, None] * nodes
        per_trial = log_h_integral(np.exp(v)[:, None, :], n[:, :, None], S[:, :, None], a, kappa)
        log_terms = log_weights + nodes**2 / 2 + gain.log_prior(v) + (mask[:, :, None] * per_trial).sum(axis=1)
        if recentring == RECENTRINGS:
            return logsumexp(log_terms, axis=1) + np.log(sd) + 0.5 * np.log(2 * np.pi), mode, sd
        p = np.exp(log_terms - logsumexp(log_terms, axis=1, keepdims=True))
        mode = (p * v).sum(axis=1)
        sd = np.clip(np.sqrt((p * (v - mode[:, None]) ** 2).sum(axis=1)), 1e-3, 3.0)


def _log_prior_grid(gain) -> np.ndarray:
    """The fish gain's log prior weights on GRID_V, normalized."""
    log_prior = gain.log_prior(GRID_V)
    return log_prior - logsumexp(log_prior)


def ceiling_trial_taus(
    gain, a: float, kappa: float, stream: np.ndarray, num_trials: int, num_fish: int, exposure: np.ndarray, censored: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Predictable compensator of every interval (streams in order, each ending with a censored one): -log of the
    probability of no event over its exposure, given the fish's earlier trials (on GRID_V, the grid points within
    POSTERIOR_SPAN of the fish's mode) and its own trial's earlier events (h integrated by log_h_integral).
    Also the fish gains' log posterior weights on GRID_V after all their trials.
    """
    log_g = np.tile(_log_prior_grid(gain), (num_fish, 1))
    fish, trial = stream // num_trials, stream % num_trials
    starts = np.flatnonzero(np.r_[True, stream[1:] != stream[:-1]])
    first = np.repeat(starts, np.diff(np.r_[starts, len(stream)]))
    S_after = np.cumsum(exposure)
    S_before = S_after - exposure - np.r_[0.0, S_after][first]
    n_before = (np.arange(len(stream)) - first).astype(float)
    taus = np.empty(len(stream))
    for m in range(num_trials):
        idx = np.flatnonzero(trial == m)
        if not len(idx):
            continue
        near = (log_g[np.unique(fish[idx])] > log_g[np.unique(fish[idx])].max(axis=1, keepdims=True) - POSTERIOR_SPAN).any(axis=0)
        g = np.exp(GRID_V[near])
        for chunk in np.array_split(idx, max(1, len(idx) // 1024)):
            prior = log_g[fish[chunk]][:, near]
            before = prior + log_h_integral(g, n_before[chunk, None], S_before[chunk, None], a, kappa)
            after = prior + log_h_integral(g, n_before[chunk, None], S_before[chunk, None] + exposure[chunk, None], a, kappa)
            taus[chunk] = logsumexp(before, axis=1) - logsumexp(after, axis=1)
        ends = idx[censored[idx]]  # each stream's last interval: its whole trial
        whole = log_h_integral(g, n_before[ends, None], S_before[ends, None] + exposure[ends, None], a, kappa)
        rows = fish[ends]
        log_g[rows] = np.where(near, log_g[rows], -np.inf)
        log_g[np.ix_(rows, np.flatnonzero(near))] += whole
        log_g[rows] -= logsumexp(log_g[rows], axis=1, keepdims=True)
    return taus, log_g


def ceiling_moments(gain, a: float, kappa: float, n_h: int = 64) -> Dict[str, float]:
    """Mean of G(g h) over the gains (the population's rate factor) and the squared coefficient of variation."""
    h = gamma_distribution.ppf((np.arange(n_h) + 0.5) / n_h, a, scale=1 / a)
    G = ceiling(np.exp(GRID_V)[:, None] * h[None, :], kappa)
    p = np.exp(_log_prior_grid(gain))[:, None] / n_h
    mean = float((p * G).sum())
    return {"mean": mean, "cv2": float((p * G**2).sum()) / mean**2 - 1}


def posterior_mean_gains(log_g: np.ndarray) -> np.ndarray:
    """Each fish's posterior mean gain from its log weights on GRID_V."""
    return np.exp(log_g) @ np.exp(GRID_V)


def _log_ceiling(y: np.ndarray, kappa: float) -> np.ndarray:
    """log G(y), at least log(1e-300) (G = 0 at y = 0)."""
    return np.log(np.maximum(ceiling(y, kappa), 1e-300))


def _poly_moments(log_P: np.ndarray, log_G: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Mean and variance of k under weights P_k G^k (log_P: ... x K, log_G: ...)."""
    k = np.arange(log_P.shape[-1])
    terms = log_P + k * log_G[..., None]
    w = np.exp(terms - logsumexp(terms, axis=-1, keepdims=True))
    mean = (w * k).sum(axis=-1)
    return mean, (w * k**2).sum(axis=-1) - mean**2


def _t_poly_mode(g: np.ndarray, log_P: np.ndarray, S: np.ndarray, a: float, kappa: float) -> Tuple[np.ndarray, np.ndarray]:
    """
    Mode and curvature scale of log_h_poly_integral's integrand in t = h^(1/3) (where a Gamma is nearly normal):
    (3a - 1) log t - a t^3 + log sum_k P_k G^k - S G, G = G(g t^3); Newton from kappa = 0's mode.
    """
    t = np.cbrt(np.maximum(a + _poly_moments(log_P, _log_ceiling(g, kappa))[0] - 1 / 3, 1e-3) / (a + g * S))
    for _ in range(NEWTON_STEPS):
        y = g * t**3
        q, G = 1 / (1 + kappa * y), ceiling(y, kappa)
        n, var = _poly_moments(log_P, _log_ceiling(y, kappa))
        grad = (3 * a - 1) / t - 3 * a * t**2 + (n - S * G) * 3 * q / t
        hess = (-(3 * a - 1) - 6 * a * t**3 + 9 * q**2 * (var - S * G) - 3 * (n - S * G) * (3 * kappa * q**2 * y + q)) / t**2
        hess = np.minimum(hess, -1e-3 * (a + n) / t**2)
        t = np.maximum(t - np.clip(grad / hess, -t / 2, t / 2), 1e-6)
    return t, 1 / np.sqrt(-hess)


def log_h_poly_integral(g: np.ndarray, log_P: np.ndarray, S: np.ndarray, a: float, kappa: float) -> np.ndarray:
    """
    log of the integral over h ~ Gamma(a, a) of sum_k P_k G(g h)^k e^(-G(g h) S): a trial whose events are driven with
    the Poisson-binomial probabilities P (the rest bursts). g, S: rows x nodes, log_P: rows x K. Gauss-Hermite in
    t = h^(1/3) (a skewed Gamma posterior in h is nearly normal there).
    """
    log_P = log_P[:, None, :]
    mode, sd = _t_poly_mode(g, log_P, S, a, kappa)
    z, w = H_NODES
    t = mode[..., None] + sd[..., None] * z
    inside = t > 0
    t = np.where(inside, t, 1.0)
    log_G = _log_ceiling(g[..., None] * t**3, kappa)
    log_poly = logsumexp(log_P[:, :, None, :] + np.arange(log_P.shape[-1]) * log_G[..., None], axis=-1)
    log_f = np.log(3) + (3 * a - 1) * np.log(t) - a * t**3 + log_poly - S[..., None] * np.exp(log_G)
    terms = np.where(inside, np.log(w / w.sum()) + z**2 / 2 + log_f, -np.inf)
    return logsumexp(terms, axis=-1) + np.log(sd) + 0.5 * np.log(2 * np.pi) + a * np.log(a) - gammaln(a)


def _drive_node_terms(
    log_P: np.ndarray, log_total: np.ndarray, S: np.ndarray, mask: np.ndarray, gain, a: float, kappa: float, nodes: np.ndarray,
    log_weights: np.ndarray, mode: np.ndarray, sd: np.ndarray, log_mu: np.ndarray, chunk: int = 256,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """v = log g (fish x nodes), each node's log term (fish x nodes) and each stream's log integral over h (streams x nodes)."""
    n_fish, n_trials = S.shape
    v = mode[:, None] + sd[:, None] * nodes
    g = np.exp(v + log_mu[:, None]).repeat(n_trials, axis=0)
    per_stream = np.concatenate([
        log_h_poly_integral(g[i : i + chunk], log_P[i : i + chunk], S.ravel()[i : i + chunk, None], a, kappa) for i in range(0, len(g), chunk)
    ])
    log_z = (log_total[:, None] + per_stream) * mask.ravel()[:, None]
    return v, log_weights + nodes**2 / 2 + gain.log_prior(v) + log_z.reshape(n_fish, n_trials, -1).sum(axis=1), per_stream


def log_nested_drive_ceiling(
    log_P: np.ndarray, log_total: np.ndarray, S: np.ndarray, mask: np.ndarray, gain, a: float, kappa: float, nodes: np.ndarray,
    log_weights: np.ndarray, mode: np.ndarray, sd: np.ndarray, log_mu: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    log_nested_ceiling_marginal for a gain on the driven rate: each stream's events driven with the Poisson-binomial
    probabilities P (log_P, streams x K; log_total: the log of the product of their total rates), S its driven
    exposure, the rate G(mu_f g h) d + b (log_mu per fish). Also the nodes' final centre and scale and each fish's
    posterior mean gain g.
    """
    for recentring in range(RECENTRINGS + 1):
        v, log_terms, _ = _drive_node_terms(log_P, log_total, S, mask, gain, a, kappa, nodes, log_weights, mode, sd, log_mu)
        p = np.exp(log_terms - logsumexp(log_terms, axis=1, keepdims=True))
        if recentring == RECENTRINGS:
            return logsumexp(log_terms, axis=1) + np.log(sd) + 0.5 * np.log(2 * np.pi), mode, sd, (p * np.exp(v)).sum(axis=1)
        mode = (p * v).sum(axis=1)
        sd = np.clip(np.sqrt((p * (v - mode[:, None]) ** 2).sum(axis=1)), 1e-3, 3.0)


def posterior_stream_ceiling_gains(
    log_P: np.ndarray, log_total: np.ndarray, S: np.ndarray, mask: np.ndarray, gain, a: float, kappa: float, nodes: np.ndarray,
    log_weights: np.ndarray, mode: np.ndarray, sd: np.ndarray, log_mu: np.ndarray,
) -> np.ndarray:
    """Posterior mean of G(mu_f g h) per stream (fish x trial), on log_nested_drive_ceiling's final nodes (mode, sd)."""
    args = (S, mask, gain, a, kappa, nodes, log_weights, mode, sd, log_mu)
    _, log_terms, per_stream = _drive_node_terms(log_P, log_total, *args)
    shifted = np.hstack([np.full((len(log_P), 1), -np.inf), log_P])  # sum_k P_k G^(k + 1)
    _, _, per_stream_G = _drive_node_terms(shifted, log_total, *args)
    p = np.exp(log_terms - logsumexp(log_terms, axis=1, keepdims=True)).repeat(S.shape[1], axis=0)
    return (p * np.exp(per_stream_G - per_stream)).sum(axis=1).reshape(S.shape)
