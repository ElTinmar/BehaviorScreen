"""
A hidden state within each trial for a gain on the driven rate (frailty.Frailty's active_state): the fish quiet or
active, a two-state Markov chain in time, the driven rate times g_f s(t). Its likelihood sums over the state's paths
(forward algorithm over the trial's cells of ACTIVE_CELL_S, where the state may switch), g_f by adaptive Gauss-Hermite
quadrature on log g. JAX version: gains_jax.log_active_marginal.
"""
from dataclasses import dataclass
from typing import Callable, Tuple

import numpy as np
from scipy.special import gammaln, logsumexp

from .renewal_process import ACTIVE_CELL_S


@dataclass(frozen=True)
class ActiveState:
    """
    The fish quiet (s = 1 / E) or active (s = h / E) along each trial, a Markov chain in time started from its
    stationary distribution: on at rate k_on, off at k_off (per s), switching at the edges of ACTIVE_CELL_S cells;
    E normalizes E[s] to 1.
    """

    h: float
    k_on: float
    k_off: float

    @property
    def active(self) -> float:
        """Stationary share of time active."""
        return self.k_on / (self.k_on + self.k_off)

    @property
    def log_levels(self) -> np.ndarray:
        """log s, quiet then active."""
        return np.log([1.0, self.h]) - np.log(1 - self.active + self.active * self.h)

    @property
    def log_initial(self) -> np.ndarray:
        return np.log([1 - self.active, self.active])

    @property
    def transition(self) -> np.ndarray:
        """P(state in the next cell | state), rows: quiet, active."""
        switch = 1 - np.exp(-(self.k_on + self.k_off) * ACTIVE_CELL_S)
        on, off = self.active * switch, (1 - self.active) * switch
        return np.array([[1 - on, on], [off, 1 - off]])

    def draw_path(self, rng: np.random.Generator, n_cells: int) -> np.ndarray:
        """s per cell along one trial."""
        state = [rng.random() < self.active]
        for _ in range(n_cells - 1):
            state.append(rng.random() < self.transition[int(state[-1]), 1])
        return np.exp(self.log_levels[np.array(state, dtype=int)])


def _log_gain_posterior_mode(
    base_rates: np.ndarray, history_rates: np.ndarray, fish: np.ndarray, exposure: np.ndarray, shape: float, rate: float, tol: float = 1e-10
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Per fish, the mode v of the integrand of gamma_gain_evidence_by_fish in v = log g
    and minus its second derivative there (Newton steps, capped at 1, from the mode without history rates).
    """
    n_fish, total_rate = len(exposure), exposure + rate
    per_fish = lambda w: np.bincount(fish, weights=w, minlength=n_fish)
    v = np.log((shape + np.bincount(fish, minlength=n_fish)) / total_rate)
    for _ in range(100):
        driven = np.exp(v)[fish] * base_rates
        q = np.divide(driven, driven + history_rates, out=np.ones_like(driven), where=driven + history_rates > 0)
        grad = shape + per_fish(q) - total_rate * np.exp(v)
        hess = np.minimum(per_fish(q * (1 - q)) - total_rate * np.exp(v), -shape)
        step = np.clip(grad / hess, -1.0, 1.0)
        v = v - step
        if np.max(np.abs(step), initial=0.0) < tol:
            break
    return v, shape + per_fish(q**2)


def emissions(
    drive_rates: np.ndarray, burst_rates: np.ndarray, event_cell: np.ndarray, D: np.ndarray, v: np.ndarray, n_trials: int, log_levels: np.ndarray
) -> np.ndarray:
    """
    log of each cell's driven term (streams x cells x nodes x state) at the fish's log gains v (fish x nodes): e^(-g s D)
    times its events' (d g s + b). event_cell: stream * cells + cell; D: driven exposure (streams x cells).
    """
    n_streams, n_cells = D.shape
    gs = np.exp(v[:, :, None] + log_levels)  # fish x nodes x state
    logs = np.log(np.maximum(drive_rates[:, None, None] * gs[event_cell // (n_cells * n_trials)] + burst_rates[:, None, None], 1e-300))
    out = np.zeros((n_streams * n_cells,) + gs.shape[1:])
    np.add.at(out, event_cell, logs)
    return out.reshape(n_streams, n_cells, *gs.shape[1:]) - D[:, :, None, None] * np.repeat(gs, n_trials, axis=0)[:, None]


def forward(log_e: np.ndarray, state: ActiveState) -> Tuple[np.ndarray, np.ndarray]:
    """log of each stream's sum over its state paths (streams x nodes) and the forward log weights (as log_e)."""
    log_t = np.log(state.transition)
    alpha = np.empty_like(log_e)
    alpha[:, 0] = state.log_initial + log_e[:, 0]
    for c in range(1, log_e.shape[1]):
        alpha[:, c] = logsumexp(alpha[:, c - 1, :, :, None] + log_t, axis=-2) + log_e[:, c]
    return logsumexp(alpha[:, -1], axis=-1), alpha


def _terms(
    drive_rates: np.ndarray, burst_rates: np.ndarray, event_cell: np.ndarray, D: np.ndarray, n_trials: int, shape: float, rate: float,
    state: ActiveState, nodes: np.ndarray, log_weights: np.ndarray, recentrings: int = 2,
) -> Tuple[np.ndarray, ...]:
    """log_active_marginal's pieces at its final nodes: v (fish x nodes), each node's log term, the emissions, the forward weights, the sd."""
    n_streams, n_cells = D.shape
    n_fish = n_streams // n_trials
    exposure = D.sum(axis=1).reshape(n_fish, n_trials).sum(axis=1)
    mode, curvature = _log_gain_posterior_mode(drive_rates, burst_rates, event_cell // (n_cells * n_trials), exposure, shape, rate)
    sd = 1 / np.sqrt(curvature)
    for recentring in range(recentrings + 1):
        v = mode[:, None] + sd[:, None] * nodes
        log_e = emissions(drive_rates, burst_rates, event_cell, D, v, n_trials, state.log_levels)
        log_lik, alpha = forward(log_e, state)
        log_prior = shape * np.log(rate) - gammaln(shape) + shape * v - rate * np.exp(v)
        log_terms = log_weights + nodes**2 / 2 + log_prior + log_lik.reshape(n_fish, n_trials, -1).sum(axis=1)
        if recentring == recentrings:
            return v, log_terms, log_e, alpha, sd
        p = np.exp(log_terms - logsumexp(log_terms, axis=1, keepdims=True))
        mode = (p * v).sum(axis=1)
        sd = np.clip(np.sqrt((p * (v - mode[:, None]) ** 2).sum(axis=1)), 1e-3, 3.0)


def log_active_marginal(
    drive_rates: np.ndarray, burst_rates: np.ndarray, event_cell: np.ndarray, D: np.ndarray, n_trials: int, shape: float, rate: float,
    state: ActiveState, nodes: np.ndarray, log_weights: np.ndarray,
) -> np.ndarray:
    """
    Per fish, log of the integral over g ~ Gamma(shape, rate) of its trials' driven terms summed over the state's paths
    (Gauss-Hermite on log g from the posterior mode without the state, recentred twice on the posterior's own mean and
    standard deviation). The burst exposure is left out (the state does not scale it).
    """
    _, log_terms, _, _, sd = _terms(drive_rates, burst_rates, event_cell, D, n_trials, shape, rate, state, nodes, log_weights)
    return logsumexp(log_terms, axis=1) + np.log(sd) + 0.5 * np.log(2 * np.pi)


def posterior_active_gains(
    drive_rates: np.ndarray, burst_rates: np.ndarray, event_cell: np.ndarray, D: np.ndarray, n_trials: int, shape: float, rate: float,
    state: ActiveState, nodes: np.ndarray, log_weights: np.ndarray,
) -> np.ndarray:
    """Posterior mean of g s per stream and cell (streams x cells): forward-backward over the states at every node of g."""
    v, log_terms, log_e, alpha, _ = _terms(drive_rates, burst_rates, event_cell, D, n_trials, shape, rate, state, nodes, log_weights)
    log_t = np.log(state.transition)
    beta = np.zeros_like(alpha)
    for c in range(alpha.shape[1] - 2, -1, -1):
        beta[:, c] = logsumexp(log_t + (log_e[:, c + 1] + beta[:, c + 1])[..., None, :], axis=-1)
    in_state = np.exp(alpha + beta - logsumexp(alpha[:, -1], axis=-1)[:, None, :, None])  # P(state in the cell | node, the stream's data)
    node = np.repeat(np.exp(log_terms - logsumexp(log_terms, axis=1, keepdims=True)), n_trials, axis=0)  # P(node | the fish's data)
    gs = np.repeat(np.exp(v[:, :, None] + state.log_levels), n_trials, axis=0)
    return np.einsum("sk,sckj,skj->sc", node, in_state, gs)


def sequential_active_taus(
    log_nodes: Callable[[float, float], Tuple[np.ndarray, np.ndarray]], state: ActiveState, stream: np.ndarray, num_trials: int, censored: np.ndarray,
    drive_rates: np.ndarray, burst_rates: np.ndarray, burst_exposure: np.ndarray, piece_interval: np.ndarray, piece_cell: np.ndarray,
    piece_drive: np.ndarray,
) -> np.ndarray:
    """
    Time rescaling with the state: each interval's tau = its burst exposure - log P(no event in it | the fish's earlier
    intervals), over g's posterior (log_nodes(n_events, exposure): the gain's nodes and log weights) and the state's,
    filtered piece by piece (an interval's part in one cell; the state switches between cells). The state starts every
    trial from its stationary distribution, g's posterior carries over the fish's trials. Intervals: streams (fish *
    num_trials + trial) in order, each one's last censored; rates: of the event ending each. All fish at once, trial by
    trial, piece by piece.
    """
    taus = burst_exposure.astype(float).copy()
    log_t, levels = np.log(state.transition), np.exp(state.log_levels)
    fish_of = stream // num_trials
    n_fish = int(fish_of.max()) + 1
    nodes = [log_nodes(float((~censored[fish_of == f]).sum()), float(piece_drive[fish_of[piece_interval] == f].sum())) for f in range(n_fish)]
    width = max(len(g) for g, _ in nodes)
    g = np.array([np.pad(g, (0, width - len(g))) for g, _ in nodes])  # fish x nodes, padded with weight 0
    log_w = np.array([np.pad(w, (0, width - len(w)), constant_values=-np.inf) for _, w in nodes])
    gs = g[:, :, None] * levels  # fish x nodes x state
    piece_stream = stream[piece_interval]
    last = np.append(piece_interval[1:] != piece_interval[:-1], True)
    event = last & ~censored[piece_interval]
    for m in range(num_trials):
        pieces = np.flatnonzero(piece_stream % num_trials == m)
        if not len(pieces):
            continue
        fish = fish_of[piece_interval[pieces]]
        start = np.flatnonzero(np.concatenate([[True], fish[1:] != fish[:-1]]))
        position = np.arange(len(pieces)) - np.repeat(start, np.diff(np.append(start, len(pieces))))
        table = np.full((len(start), position.max() + 1), -1)
        table[np.repeat(np.arange(len(start)), np.diff(np.append(start, len(pieces)))), position] = pieces
        rows = fish[start]
        alpha, cell = log_w[rows][:, :, None] + state.log_initial, np.zeros(len(rows), dtype=int)
        for column in table.T:
            on = column >= 0
            p = np.where(on, column, 0)
            for _ in range(int(np.max(np.where(on, piece_cell[p] - cell, 0), initial=0))):
                moving = on & (piece_cell[p] > cell)
                alpha[moving] = logsumexp(alpha[moving][:, :, :, None] + log_t, axis=2)
                cell = cell + moving
            before = logsumexp(alpha, axis=(1, 2))
            alpha = alpha - np.where(on, piece_drive[p], 0.0)[:, None, None] * gs[rows]
            np.add.at(taus, piece_interval[p[on]], (before - logsumexp(alpha, axis=(1, 2)))[on])
            ends = on & event[p]
            rates = np.log(np.maximum(drive_rates[piece_interval[p]][:, None, None] * gs[rows] + burst_rates[piece_interval[p]][:, None, None], 1e-300))
            alpha = alpha + np.where(ends[:, None, None], rates, 0.0)
        log_w[rows] = logsumexp(alpha, axis=2)
    return np.maximum(taus, 0.0)
