"""
stelfi (Jones-Todd & van Helsdingen): univariate exponential Hawkes process on the retweets of NIWA's
leopard-seal tweet, in minutes (https://cmjt.github.io/stelfi/univariate-hawkes.html). Like stelfi, the
times are unique, from the first, and the window ends at the last event. Then its goodness of fit
(show_hawkes_GOF): the time-rescaled intervals, against stelfi's closed-form compensator, their
Kolmogorov-Smirnov test against Exp(1) and lag-1 Ljung-Box test, and its four panels.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from BehaviorScreen.point_process.hawkes_process import HawkesProcess, HistoryKernelFactory
from BehaviorScreen.point_process.poisson_process import RateKernelFactory
from .common import make_dataset, read_rda, report, standard_errors

OUTPUT = Path(__file__).parent / "output"
PUBLISHED = {"mu": (0.06328099, 0.017783908), "alpha": (0.07596531, 0.007777899), "beta": (0.07911346, 0.008109789)}
PUBLISHED_GOF = {"KS D": 0.031122, "KS p": 0.0001937, "Ljung-Box X2": 3.3923, "Ljung-Box p": 0.0655}

seconds = read_rda("https://raw.githubusercontent.com/cmjt/stelfi/master/data/retweets_niwa.rda")["retweets_niwa"]
minutes = np.unique(seconds - seconds.min()) / 60
dataset = make_dataset([(0, 0, minutes)], 1, 1, duration_s=minutes[-1])
model = HawkesProcess(RateKernelFactory.homogeneous_poisson(), HistoryKernelFactory.exponential(alpha_initial=0.05, beta_initial=0.1)).fit(dataset)
se = standard_errors(model, dataset)
report("estimates", {k: v[0] for k, v in PUBLISHED.items()}, dict(zip(PUBLISHED, model.params_)))
report("standard errors", {k: v[1] for k, v in PUBLISHED.items()}, dict(zip(PUBLISHED, se)))

rescaling = model.time_rescaling(dataset)
taus = rescaling["residuals"][~rescaling["censored"]][1:]  # the first interval ends at the first event, at 0
mu, alpha, beta = model.params_
decay = np.zeros(len(minutes))  # stelfi's recursion: A_i = e^(-beta (t_i - t_(i-1))) (1 + A_(i-1))
for i in range(1, len(minutes)):
    decay[i] = np.exp(-beta * (minutes[i] - minutes[i - 1])) * (1 + decay[i - 1])
compensator = mu * minutes + alpha / beta * (np.arange(len(minutes)) - decay)
print(f"time rescaling: largest difference from the closed-form compensator {np.max(np.abs(taus - np.diff(compensator))):.2e}")
n, centred = len(taus), taus - taus.mean()
r1 = centred[:-1] @ centred[1:] / (centred @ centred)  # R's acf, as stelfi's Box.test; the library's interval_acf is of normal scores
ks = stats.kstest(taus, "expon", method="asymp")  # as R's ks.test for large samples
ljung_box = n * (n + 2) * r1 ** 2 / (n - 1)
report("goodness of fit", PUBLISHED_GOF, {"KS D": ks.statistic, "KS p": ks.pvalue, "Ljung-Box X2": ljung_box, "Ljung-Box p": stats.chi2.sf(ljung_box, 1)})

fig, axes = plt.subplots(2, 2, figsize=(9, 7), layout="constrained")
axes[0, 0].plot(minutes, np.arange(1, n + 2), label="observed")
axes[0, 0].plot(minutes, compensator, label="compensator Λ")
axes[0, 0].set(xlabel="Time (min)", ylabel="Events", title="Events and compensator")
axes[0, 0].legend()
p = (np.arange(1, 101) - 0.5) / 100
axes[0, 1].scatter(stats.expon.ppf(p), np.quantile(taus, p), s=8)
axes[0, 1].axline((0, 0), slope=1, color="red")
axes[0, 1].set(xlabel="Theoretical quantiles", ylabel="Observed quantiles", title="Rescaled intervals vs Exp(1)")
axes[1, 0].hist(taus[taus < 4], bins=np.arange(0, 4.05, 0.05))
axes[1, 0].set(xlabel="Rescaled interval", ylabel="Count", title="Rescaled intervals")
u = 1 - np.exp(-taus)
axes[1, 1].scatter(u[:-1], u[1:], s=2)
axes[1, 1].set(xlabel="F(τ_k)", ylabel="F(τ_k+1)", title="Consecutive rescaled intervals")
OUTPUT.mkdir(exist_ok=True)
fig.savefig(OUTPUT / "hawkes_niwa_gof.png", dpi=150)
