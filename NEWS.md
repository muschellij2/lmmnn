# lmmnn 0.2.0

* Retraining-bootstrap inference, wrapping pylmmnn's `bootstrap_variances()`,
  `test_random_effect()` and `residual_variance_crossfit()` (pin moved to
  `136fddf`): `bootstrap_variances(fit, B, kind, level, seed, warm_start,
  n_jobs)` gives intervals for the variances and ICCs that include the
  uncertainty from training the network (`lower`/`upper` are the recommended
  `normal_fb` interval); `confint(fit, method = "boot")` returns them;
  `test_random_effect(fit, factor, B, ...)` is a bootstrap likelihood-ratio
  test of a zero variance (`warm_start = FALSE` by default: warm starts oversize
  the test); `residual_variance_crossfit(fit, K, B, ...)` is a cross-fitted,
  bias-corrected residual variance for gaussian models (check it against
  `bootstrap_variances()`; see its help). They retrain the network `B` times
  (`K * (B + 1)` for the cross-fit), use the data the fit keeps (new `train`
  element) and error for random-slope and spatial models and for re-loaded
  fits.
* Python requirements: the pylmmnn pin moved to `136fddf` (needed for the three
  methods above), and `numpy<2.6` is required because NumPy 2.6.0 breaks
  `import tensorflow` on Python 3.12.
* Fixed: `lmmnn_fit()` and `lmmnn()` validate the response (e.g. counts for
  `poisson()`) before requiring Python, so those errors no longer need it.
* The vignette runs the bootstrap example (Wald vs retraining-bootstrap
  intervals, random-effect test).

# lmmnn 0.1.0

* Initial version: an R interface, via reticulate, to the Python `lmmnn`
  library (Simchoni and Rosset, 2023), pinned to commit `a5b6fae` of the
  `main` branch of <https://github.com/muschellij2/pylmmnn>.
* `lmmnn()`: `lme4`-style formula interface for crossed random intercepts,
  random slopes on time (`(1 + t | s)`, `(1 + poly(t, d) | s)`, `||`),
  spatial Gaussian-process effects (`gp(lon, lat)`) and logistic GLMMs
  (`family = binomial()`) with one or several crossed random intercepts
  (Laplace approximation and conditional modes, as in `lme4::glmer`; see
  `refit_variances` in `lmmnn_control()`). Probit GLMMs (`family =
  binomial("probit")`), Poisson GLMMs (`family = poisson()`, log link) and
  negative binomial GLMMs (`family = nbinom2()`, NB2 with log link, as
  `glmmTMB::nbinom2()`; the dispersion theta is estimated and reported by
  `print()`, `summary()` and `family(fit)$theta`) likewise. `lmmnn_fit()`:
  matrix interface.
* Approximate standard errors and Wald intervals for the variance components,
  the intraclass correlations (latent scale for binomial models) and the
  negative binomial theta of random-intercept models, from the observed
  information of the full-data refit with f(X) treated as known:
  `confint(fit)`, and a table in `summary(fit)` (`summary(fit)$variance_ci`).
* `ranef(fit, condVar = TRUE)` attaches the posterior variances of the random
  intercepts (attribute `"postVar"`, as `lme4`); `as.data.frame()` of the
  result gives `condval` and `condsd`.
* GLMM `predict()` returns, by default, the population mean for rows with a
  level not seen in training, averaging over the unknown random effect
  (`new.groups = "marginal"`); `new.groups = "zero"` gives the response at
  b = 0, as `lme4` does. `predict(type = "link", se.fit = TRUE)` also returns
  the standard deviation of each row's random-effect part.
* Variance components of random-intercept models (gaussian and GLMM) are
  re-estimated on the full training data with f(X) fixed; the minibatch (SGD)
  estimates are kept in `fit$varcomp$sigma2_b_minibatch` /
  `sigma2_e_minibatch`. Random-slope and spatial models report the minibatch
  estimates (no refit yet), and `print()` says so.
* `lmmnn_control()`: `validation_strategy` (`"within_groups"`, the default,
  or `"whole_groups"`), `restore_best_weights` (default `TRUE`) and
  `variance_tol`.
* `lmmnn_diagnostics()`: best epoch, validation rows, per-epoch SGD
  variances, SGD-vs-refit gap, Laplace convergence and solver status.
  `print()` flags any solver that did not converge; `summary()` shows the
  best epoch and solver status. The Python library's warnings (variance at
  its lower bound, solver not converged, SGD/refit gap, a validation split
  that leaves no validation rows) are raised as R warnings.
* Methods: `print`, `summary`, `VarCorr`, `ranef`, `confint`, `predict` (with
  `re.form`, `type`, `allow.new.levels`, `new.groups`, `se.fit`), `fitted`, `residuals` (response, Pearson and
  deviance), `plot`, `nobs`, `formula`, `family`. `print()` and `summary()`
  say how the variances were estimated, and `summary()` shows the variances
  from training alone when they were re-estimated.
* A grouping factor with a single level is an error, as in `lme4`; so is a
  gaussian model with as many levels as observations (the random-effect and
  residual variances are then not identifiable).
* `predict()` for `lmmnn_fit()` models matches named feature columns to the
  training columns by name (unnamed matrices are used by position), and
  errors on missing columns.
* `lmmnn_fit()` checks that `slope_degree` is a whole number >= 1.
* Fitted models keep all estimates in R and the network weights as bytes, so
  they survive `saveRDS()`/`readRDS()`; `save_lmmnn()`/`load_lmmnn()`.
* Python requirements are declared with `reticulate::py_require()` via
  `py_require_lmmnn()` (Python version from `LMMNN_PYTHON_VERSION`);
  `lmmnn_available()` and `install_lmmnn()` for users with their own
  environment.
