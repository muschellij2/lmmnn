# lmmnn

<!-- badges: start -->
[![R-CMD-check](https://github.com/muschellij2/lmmnn/actions/workflows/R-CMD-check.yaml/badge.svg)](https://github.com/muschellij2/lmmnn/actions/workflows/R-CMD-check.yaml)
<!-- badges: end -->

R interface to **LMMNN** (Simchoni & Rosset, 2023, *JMLR* 24(156),
["Integrating Random Effects in Deep Neural Networks"](https://jmlr.org/papers/v24/22-0501.html)):
a dense neural network f(X) trained jointly with the variance components of a
mixed model by minimising the mixed-model negative log-likelihood, with the
random effects then predicted (by BLUP for Gaussian models; by conditional modes
for binary and count ones). It wraps the Python
[`lmmnn`](https://github.com/muschellij2/pylmmnn) library
via [reticulate](https://rstudio.github.io/reticulate/), with an `lme4`-style
formula interface.

## Installation

```r
# install.packages("remotes")
remotes::install_github("muschellij2/lmmnn")
```

Python is handled for you: with reticulate (>= 1.41) the package declares its
Python requirements (the `lmmnn` library and TensorFlow >= 2.16) with
`reticulate::py_require()`, and an isolated environment is provisioned the
first time a model is fitted. Nothing is installed when the package is loaded.
To choose the Python version of that environment, set `LMMNN_PYTHON_VERSION`
(e.g. `"3.11"`) before loading the package, or call
`py_require_lmmnn(python_version = "3.11")` before Python starts.

If you prefer your own environment:

```r
lmmnn::install_lmmnn(envname = "r-lmmnn")   # once
reticulate::use_virtualenv("r-lmmnn")        # before Python starts
lmmnn::lmmnn_available()
```

## Usage

```r
library(lmmnn)

# crossed random intercepts
fit <- lmmnn(y ~ x1 + x2 + (1 | school) + (1 | teacher), data, seed = 1)
VarCorr(fit)
ranef(fit)$school
confint(fit)                          # Wald intervals: variances and ICCs
ranef(fit, condVar = TRUE)            # with posterior variances
predict(fit, newdata)                 # f(X) + Zb; unseen levels get b = 0
predict(fit, newdata, re.form = NA)   # f(X) only

# longitudinal: random intercept and slope(s) on time, correlated (|) or not (||)
lmmnn(y ~ x1 + x2 + (1 + poly(time, 2) | subject), data)

# spatial Gaussian process; predict() kriges to new coordinates
lmmnn(y ~ x1 + x2 + gp(lon, lat), data)

# binary outcome (logit or probit link); predict() returns P(y = 1), for a
# cluster not seen in training the population mean
lmmnn(y ~ x1 + x2 + (1 | cluster), data, family = binomial())
lmmnn(y ~ x1 + x2 + (1 | cluster), data, family = binomial("probit"))

# counts; predict() returns the expected count
lmmnn(y ~ x1 + x2 + (1 | cluster), data, family = poisson())
lmmnn(y ~ x1 + x2 + (1 | cluster), data, family = nbinom2())   # overdispersed

# network and training settings
lmmnn(y ~ x1 + (1 | g), data,
      control = lmmnn_control(hidden_units = c(64, 32), dropout = 0.2, epochs = 200))
```

For random-intercept models the variance components are re-estimated on the
full data with f(X) fixed; random-slope and spatial models report the minibatch
(SGD) estimates. `confint(fit)` and `summary(fit)` give approximate Wald
intervals for the re-estimated variances, intraclass correlations and the
negative binomial dispersion; they treat f(X) as known, so they leave out the
uncertainty from training the network. `bootstrap_variances(fit, B = 200,
n_jobs = 4)` (or `confint(fit, method = "boot")`) gives intervals from a
parametric bootstrap that **retrains the network `B` times**, so they include
it; `test_random_effect(fit)` is the matching likelihood-ratio test of a zero
random-effect variance, and `residual_variance_crossfit(fit)` a cross-fitted
residual variance (see their help for cost and caveats). `lmmnn_diagnostics(fit)` shows the best epoch, the validation
rows and whether each solver converged.

Fitted models can be saved with `saveRDS()` (or `save_lmmnn()`) and used after
`readRDS()` in a new session: estimates are stored in R and the network
weights as bytes, and the network is rebuilt in Python on first use.

`seed` is passed to the Python estimator's `random_state`; results are
reproducible only on the same TensorFlow build.

See `vignette("lmmnn")` for worked examples and comparisons with `lme4`.

## Citation

```r
citation("lmmnn")
```

## License

The R package is GPL-3. **Note:** the Python `lmmnn` library it wraps does not
yet have a license file; the authors have not chosen one.
