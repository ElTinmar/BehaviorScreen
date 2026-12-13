"""
parfm (Munda, Rotolo & Legrand 2012, J Stat Softw 51(11)) on survival::kidney: time to catheter infection,
exponential proportional hazards with a gamma frailty shared by a patient's two catheters, sex (0 male,
1 female) + age. Patients are fish (one gain), catheters trials; a censored catheter's hazard stops at its
censoring time. (Gutierrez 2002, Stata J 2:22-44, fits Weibull versions to Stata's catheter.dta, which
differs from this copy of the data: not reproducible here.)
"""
import numpy as np
import pandas as pd

from BehaviorScreen.point_process.backend import is_jax, jnp, xp
from BehaviorScreen.point_process.frailty import GammaMixedEffectsProcess
from BehaviorScreen.point_process.poisson_process import RateKernel
from BehaviorScreen.point_process.survival_process import SurvivalProcess
from .common import RDATASETS, fetch, make_dataset, report, standard_errors

PUBLISHED = {"loglik": -333.248, "theta": 0.301, "lambda": 0.025, "SE theta": 0.157, "SE lambda": 0.015}

kidney = pd.read_csv(fetch(f"{RDATASETS}/survival/kidney.csv"))
X = np.column_stack([np.ones(len(kidney)), kidney.sex - 1, kidney.age])  # a row per catheter
stop = np.where(kidney.status == 1, np.inf, kidney.time).astype(float)  # censoring time


def exposure(t: np.ndarray, trial: np.ndarray, beta: np.ndarray) -> np.ndarray:
    """Cumulative hazard exp(x beta) min(t, censoring)."""
    design, c = (jnp.asarray(X), jnp.asarray(stop)) if is_jax(trial) else (X, stop)
    i = xp.asarray(trial).astype(int)
    return xp.exp(design[i] @ xp.stack(list(beta))) * xp.minimum(t, c[i])


def hazard(t: np.ndarray, trial: np.ndarray, beta: np.ndarray) -> np.ndarray:
    c = jnp.asarray(stop) if is_jax(trial) else stop
    i = xp.asarray(trial).astype(int)
    return xp.where(t < c[i], exposure(1.0 + 0.0 * t, trial, beta), 0.0)


kernel = RateKernel(name="exponential PH", func=hazard, param_names=["log_lambda", "sex", "age"], initial_guesses=[-4.0, -1.0, 0.0],
                    bounds=[(None, None)] * 3, integral_func=lambda t0, t1, trial, beta: exposure(t1, trial, beta) - exposure(t0, trial, beta))
streams = [(f, catheter, [t] if infected else []) for catheter, (f, t, infected) in enumerate(zip(kidney.id - 1, kidney.time, kidney.status))]
dataset = make_dataset(streams, kidney.id.max(), len(kidney), duration_s=float(kidney.time.max()) + 1)
model = GammaMixedEffectsProcess(SurvivalProcess(kernel), r_init=1.0).fit(dataset)
(log_lambda, *_, r), se = model.params_, dict(zip(model.param_names, standard_errors(model, dataset)))
report("exponential hazard, shared gamma frailty", PUBLISHED,
       {"loglik": model.log_likelihood, "theta": 1 / r, "lambda": np.exp(log_lambda),
        "SE theta": se["r_dispersion"] / r ** 2, "SE lambda": np.exp(log_lambda) * se["log_lambda"]})
