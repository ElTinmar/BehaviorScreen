"""
STAR (Pouzat & Chaffiol 2009, J Neurosci Methods): renewal models of the interspike intervals of neuron 1
of e070528spont, compared by AIC (compModels). Each interval distribution as a RenewalProcess: a rate of
1 times rho(lag), the distribution's hazard. The train starts at its first spike (history only) and ends
at its last, so the likelihood is that of the intervals. Hazards that are not smooth at lag 0 (Weibull and gamma of
shape < 1 diverge, the log-logistic's has a cusp) or jump (refractory exponential) need a fine integration grid.
"""
from typing import Callable, Dict, List, Tuple

import numpy as np

from BehaviorScreen.point_process.backend import special, xp
from BehaviorScreen.point_process.poisson_process import RateKernel
from BehaviorScreen.point_process.renewal_process import RenewalKernel, RenewalProcess
from .common import make_dataset, read_rda

PUBLISHED_AIC = {"invgauss": -594.6524, "lnorm": -573.2588, "llogis": -556.4574, "weibull": -505.4907, "rexp": -501.7978, "gamma": -489.7187}
SHORTEST, LONGEST = 1e-6, 3.0  # lag clip: hazards diverging at 0; survivals underflowing beyond every interval (1.1 s)


def clipped(lag: np.ndarray) -> np.ndarray:
    return xp.clip(lag, SHORTEST, LONGEST)


def weibull(lag: np.ndarray, p: List[float]) -> np.ndarray:
    k, s = p
    return k / s * (clipped(lag) / s) ** (k - 1)


def gamma(lag: np.ndarray, p: List[float]) -> np.ndarray:
    a, s = p
    x = clipped(lag) / s
    return xp.exp((a - 1) * xp.log(x) - x - special.gammaln(a) - xp.log(s)) / special.gammaincc(a, x)


def lnorm(lag: np.ndarray, p: List[float]) -> np.ndarray:
    sigma, median = p
    z = (xp.log(clipped(lag)) - xp.log(median)) / sigma
    return xp.exp(-0.5 * z ** 2 - 0.5 * np.log(2 * np.pi) - xp.log(sigma * clipped(lag)) - special.log_ndtr(-z))


def llogis(lag: np.ndarray, p: List[float]) -> np.ndarray:
    k, s = p
    x = clipped(lag) / s
    return k / s * x ** (k - 1) / (1 + x ** k)


def invgauss(lag: np.ndarray, p: List[float]) -> np.ndarray:
    mu, lam = p
    x = clipped(lag)
    r = xp.sqrt(lam / x)
    log_pdf = 0.5 * xp.log(lam / (2 * np.pi * x ** 3)) - lam * (x - mu) ** 2 / (2 * mu ** 2 * x)
    below, above = special.log_ndtr(-r * (x / mu - 1)), 2 * lam / mu + special.log_ndtr(-r * (x / mu + 1))
    return xp.exp(log_pdf - below - xp.log1p(-xp.exp(above - below)))


def rexp(lag: np.ndarray, p: List[float]) -> np.ndarray:
    delta, rate = p
    return xp.where(lag > delta, rate, 0.0)


FAMILIES: Dict[str, Tuple[Callable, List[str], List[float], List[Tuple[float, float]], float]] = {  # hazard, parameters, start, bounds, dt
    "invgauss": (invgauss, ["mu", "lambda"], [0.18, 0.1], [(1e-3, 5), (1e-3, 5)], 1e-4),
    "lnorm": (lnorm, ["sigma", "median"], [1.0, 0.1], [(0.05, 5), (1e-3, 5)], 1e-4),
    "llogis": (llogis, ["k", "scale"], [1.5, 0.1], [(0.2, 10), (1e-3, 5)], 2e-5),
    "weibull": (weibull, ["k", "scale"], [1.0, 0.2], [(0.1, 5), (1e-3, 5)], 2e-5),
    "rexp": (rexp, ["delta", "rate"], [0.0, 6.0], [(0.0, 0.0), (0.1, 50)], 2e-5),  # delta fixed below at its MLE
    "gamma": (gamma, ["shape", "scale"], [1.0, 0.2], [(0.1, 10), (0.02, 5)], 2e-5),
}

spikes = np.asarray(read_rda("https://raw.githubusercontent.com/cran/STAR/master/data/e070528spont.rda")["e070528spont"]["neuron 1"])
spikes = spikes - spikes[0]
dataset = make_dataset([(0, 0, spikes[1:])], 1, 1, duration_s=float(spikes[-1]), history=[(0, 0, np.r_[-1e-12, spikes[1:]])])
one = RateKernel(name="one", func=lambda t, trial, p: 1.0 + 0.0 * t + 0.0 * trial, param_names=[], initial_guesses=[], bounds=[],
                 integral_func=lambda t0, t1, trial, p: t1 - t0 + 0.0 * trial)
for name, (hazard, names, start, bounds, dt) in FAMILIES.items():
    if name == "rexp":  # the MLE of the dead time is just below the shortest interval
        start[0] = np.diff(spikes).min() * 0.999
        bounds[0] = (start[0], start[0])
    model = RenewalProcess(one, RenewalKernel(name=name, func=hazard, param_names=names, initial_guesses=start, bounds=bounds), integration_dt=dt)
    model.fit(dataset)
    print(f"{name:9s} AIC published {PUBLISHED_AIC[name]:9.3f}  ours {model.aic:9.3f}  ({', '.join(f'{n} {v:.5g}' for n, v in zip(names, model.params_))}; dt {dt:g} s)")
