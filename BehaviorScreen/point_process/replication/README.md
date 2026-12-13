# Replications

Published point-process fits refitted with this library, each from the authors' public data (downloaded
into `data/` on the first run; needs `pip install rdata`). Run from the repository root, e.g.
`python -m BehaviorScreen.point_process.replication.hawkes_niwa`.

| script | published analysis | class | agreement |
|---|---|---|---|
| `hawkes_niwa` | stelfi (Jones-Todd & van Helsdingen), NIWA retweets: exponential Hawkes and its goodness of fit | `HawkesProcess`, `time_rescaling` | estimates and SEs within 0.02%; rescaled intervals equal stelfi's closed-form compensator (to 1e-11), KS and Ljung-Box statistics within 0.04%; its four-panel figure in `output/` |
| `renewal_star` | STAR (Pouzat & Chaffiol 2009), e070528spont neuron 1: AIC of six interval distributions | `RenewalProcess` | AIC within 0.07; needs a 20 µs grid where the hazard is not smooth at lag 0 (about 20 min) |
| `epilepsy_cglmm` | arXiv:1709.06288 Table 3, Thall & Vail epilepsy: Poisson GLM, and with a Gamma(A, A) patient effect | `PoissonProcess`, `GammaMixedEffectsProcess(PoissonProcess)` | to the published 3 decimals but lage, in both models (GLM 0.897 vs 0.888, GLMM 0.511 vs 0.505): the GLM's likelihood is concave and our estimates are its exact maximum (IRLS), so the paper's age covariate likely differs a little from MASS's |
| `catheter_parfm` | parfm (Munda, Rotolo & Legrand 2012), kidney catheters: exponential hazard, shared gamma frailty | `GammaMixedEffectsProcess(SurvivalProcess)` | log-likelihood, theta and lambda with SEs, to the published 3 decimals |

Not covered by a published fit: the sided processes, trial gains, renewal bursts, zero-inflated, lognormal
and two-class gains, time of day, and MultiGroupProcess.
