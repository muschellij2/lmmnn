# lmmnn 0.1.0

* Initial version: an R interface, via reticulate, to the Python `lmmnn`
  library (Simchoni and Rosset, 2023), pinned to commit `8cd654e` of the
  `main` branch of <https://github.com/muschellij2/pylmmnn>.
* `lmmnn()`: `lme4`-style formula interface for crossed random intercepts,
  random slopes on time (`(1 + t | s)`, `(1 + poly(t, d) | s)`, `||`),
  spatial Gaussian-process effects (`gp(lon, lat)`) and logistic GLMMs
  (`family = binomial()`) with one or several crossed random intercepts
  (Laplace approximation and conditional modes, as in `lme4::glmer`; see
  `refit_variances` in `lmmnn_control()`). Poisson GLMMs (`family =
  poisson()`, log link) likewise. `lmmnn_fit()`: matrix interface.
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
  its lower bound, solver not converged, SGD/refit gap) are raised as R
  warnings.
* Methods: `print`, `summary`, `VarCorr`, `ranef`, `predict` (with `re.form`,
  `type`, `allow.new.levels`), `fitted`, `residuals` (response, Pearson and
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
