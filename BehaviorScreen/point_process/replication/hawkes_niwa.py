"""
stelfi (Jones-Todd & van Helsdingen): univariate exponential Hawkes process on the retweets of NIWA's
leopard-seal tweet, in minutes (https://cmjt.github.io/stelfi/univariate-hawkes.html). Like stelfi, the
times are unique, from the first, and the window ends at the last event.
"""
import numpy as np

from BehaviorScreen.point_process.hawkes_process import HawkesProcess, HistoryKernelFactory
from BehaviorScreen.point_process.poisson_process import RateKernelFactory
from .common import make_dataset, read_rda, report, standard_errors

PUBLISHED = {"mu": (0.06328099, 0.017783908), "alpha": (0.07596531, 0.007777899), "beta": (0.07911346, 0.008109789)}

seconds = read_rda("https://raw.githubusercontent.com/cmjt/stelfi/master/data/retweets_niwa.rda")["retweets_niwa"]
minutes = np.unique(seconds - seconds.min()) / 60
dataset = make_dataset([(0, 0, minutes)], 1, 1, duration_s=minutes[-1])
model = HawkesProcess(RateKernelFactory.homogeneous_poisson(), HistoryKernelFactory.exponential(alpha_initial=0.05, beta_initial=0.1)).fit(dataset)
se = standard_errors(model, dataset)
report("estimates", {k: v[0] for k, v in PUBLISHED.items()}, dict(zip(PUBLISHED, model.params_)))
report("standard errors", {k: v[1] for k, v in PUBLISHED.items()}, dict(zip(PUBLISHED, se)))
