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
  `type`, `allow.new.levels`), `fitted`, `residuals`, `plot`, `nobs`,
  `formula`, `family`.
* Fitted models keep all estimates in R and the network weights as bytes, so
  they survive `saveRDS()`/`readRDS()`; `save_lmmnn()`/`load_lmmnn()`.
* Python requirements are declared with `reticulate::py_require()` via
  `py_require_lmmnn()` (Python version from `LMMNN_PYTHON_VERSION`);
  `lmmnn_available()` and `install_lmmnn()` for users with their own
  environment.
