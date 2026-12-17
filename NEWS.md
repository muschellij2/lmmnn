# lmmnn 0.1.0

* Initial version: an R interface, via reticulate, to the Python `lmmnn`
  library (Simchoni and Rosset, 2023), pinned to commit `5236fa7` of the
  `main` branch of <https://github.com/muschellij2/pylmmnn>.
* `lmmnn()`: `lme4`-style formula interface for crossed random intercepts,
  random slopes on time (`(1 + t | s)`, `(1 + poly(t, d) | s)`, `||`),
  spatial Gaussian-process effects (`gp(lon, lat)`) and logistic GLMMs
  (`family = binomial()`) with one or several crossed random intercepts
  (several use the Laplace approximation, as `lme4::glmer` does; see
  `refit_variances` in `lmmnn_control()`). `lmmnn_fit()`: matrix interface.
* Methods: `print`, `summary`, `VarCorr`, `ranef`, `predict` (with `re.form`,
  `type`, `allow.new.levels`), `fitted`, `residuals` (response, Pearson and
  deviance), `plot`, `nobs`, `formula`, `family`. For GLMMs, `print()` and
  `summary()` say how the model was estimated, and `summary()` shows the
  variances from training alone when they were re-estimated.
* A grouping factor with a single level is an error, as in `lme4`; so is a
  gaussian model with as many levels as observations (the random-effect and
  residual variances are then not identifiable).
* `predict()` for `lmmnn_fit()` models matches named feature columns to the
  training columns by name (unnamed matrices are used by position), and
  errors on missing columns.
* `lmmnn_fit()` checks that `slope_degree` is a whole number >= 1.
* Known issue: for binomial models with a single grouping factor, the Python
  library predicts the random effects with 5-point Gauss-Hermite quadrature,
  which is inaccurate for clusters of more than a few dozen observations and
  underflows to exactly 0 for very large clusters. `lmmnn()` warns when a
  predicted random effect is exactly 0.
* Fitted models keep all estimates in R and the network weights as bytes, so
  they survive `saveRDS()`/`readRDS()`; `save_lmmnn()`/`load_lmmnn()`.
* Python requirements are declared with `reticulate::py_require()` via
  `py_require_lmmnn()` (Python version from `LMMNN_PYTHON_VERSION`);
  `lmmnn_available()` and `install_lmmnn()` for users with their own
  environment.
