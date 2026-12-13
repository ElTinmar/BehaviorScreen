"""
Thall & Vail's epilepsy trial, Table 3 of arXiv:1709.06288: Poisson counts without random effects (GLM)
and with a multiplicative Gamma(A, A) patient effect (conjugate GLMM). Patients are fish (one gain each), visits trials of unit length; the
likelihood depends on the counts only, so the events are placed anywhere in their visit.
"""
import numpy as np
import pandas as pd
from scipy.special import gammaln

from BehaviorScreen.point_process.backend import is_jax, jnp, xp
from BehaviorScreen.point_process.frailty import GammaMixedEffectsProcess
from BehaviorScreen.point_process.poisson_process import PoissonProcess, RateKernel
from .common import RDATASETS, fetch, make_dataset, report, standard_errors

PUBLISHED_GLM = {"(Intercept)": (1.898, 0.043), "lbase": (0.949, 0.044), "trt": (-0.346, 0.061), "lage": (0.888, 0.116),
                 "V4": (-0.160, 0.055), "lbase:trt": (0.562, 0.064)}
PUBLISHED = {"(Intercept)": (1.932, 0.105), "lbase": (0.880, 0.126), "trt": (-0.282, 0.146), "lage": (0.505, 0.357),
             "V4": (-0.160, 0.055), "lbase:trt": (0.344, 0.193), "A": (3.935, 0.863)}

epil = pd.read_csv(fetch(f"{RDATASETS}/MASS/epil.csv"))  # lbase, lage centred
trt = (epil.trt == "progabide").astype(float)
X = np.column_stack([np.ones(len(epil)), epil.lbase, trt, epil.lage, epil.V4, epil.lbase * trt])  # a row per visit
patient = epil.subject.to_numpy() - 1
rng = np.random.default_rng(0)
dataset = make_dataset([(p, visit, np.sort(rng.uniform(0, 1, y))) for visit, (p, y) in enumerate(zip(patient, epil.y))],
                       patient.max() + 1, len(epil), duration_s=1.0)


def rate(t: np.ndarray, trial: np.ndarray, beta: np.ndarray) -> np.ndarray:
    design = jnp.asarray(X) if is_jax(trial) else X
    return xp.exp(design[trial.astype(int)] @ xp.stack(list(beta))) + 0.0 * t


kernel = RateKernel(name="log-linear epilepsy", func=rate, param_names=list(PUBLISHED)[:-1], initial_guesses=[1.5, 1, 0, 0, 0, 0],
                    bounds=[(None, None)] * 6, integral_func=lambda t0, t1, trial, beta: rate(0.0 * trial, trial, beta) * (t1 - t0))
glm = PoissonProcess(kernel).fit(dataset)
report("GLM estimates", {k: v[0] for k, v in PUBLISHED_GLM.items()}, dict(zip(PUBLISHED_GLM, glm.params_)))
report("GLM standard errors", {k: v[1] for k, v in PUBLISHED_GLM.items()}, dict(zip(PUBLISHED_GLM, standard_errors(glm, dataset))))
model = GammaMixedEffectsProcess(PoissonProcess(kernel), r_init=2.0).fit(dataset)
report("CGLMM estimates", {k: v[0] for k, v in PUBLISHED.items()}, dict(zip(PUBLISHED, model.params_)))
report("CGLMM standard errors", {k: v[1] for k, v in PUBLISHED.items()}, dict(zip(PUBLISHED, standard_errors(model, dataset))))

# The closed-form marginal likelihood (scipy) at our estimates and at the published (rounded) ones
y, Y = epil.y.to_numpy(), np.bincount(patient, epil.y)
beta, A = model.params_[:6], model.params_[6]
closed_form = lambda b, a: (y @ (X @ b) + np.sum(a * np.log(a) - gammaln(a) + gammaln(Y + a)
                                                  - (Y + a) * np.log(a + np.bincount(patient, np.exp(X @ b)))))
print(f"closed-form log-likelihood (without log y!): ours {closed_form(beta, A):.4f}, published {closed_form(np.array([v[0] for v in PUBLISHED.values()][:6]), 3.935):.4f}")
