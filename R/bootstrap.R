# Retraining-bootstrap inference ------------------------------------------------
#
# Wrappers for the Python estimator's bootstrap_variances(), test_random_effect()
# and residual_variance_crossfit(). Each retrains the network many times, on the
# data the model was fit on (kept in the fitted object as `train`).

# Checks shared by the three methods; returns the inputs for the Python call.
boot_inputs <- function(object, what, gaussian_only = FALSE) {
  if (!inherits(object, "lmmnn")) stop("`object` must be a fitted \"lmmnn\" model.", call. = FALSE)
  if (object$mode %in% c("slopes", "spatial")) {
    stop(what, " is not available for ", if (object$mode == "slopes") "random-slope" else "spatial",
         " models: it needs the full-data refit of the variance components, which only ",
         "random-intercept models (gaussian and GLMM) have.", call. = FALSE)
  }
  if (gaussian_only && (object$mode != "intercepts" || object$family$family != "gaussian")) {
    stop(what, " is only available for gaussian random-intercept models, not for family = ",
         object$family$family, "().", call. = FALSE)
  }
  if (isFALSE(object$control$refit_variances) || is.null(object$varcomp$log_vcov)) {
    stop(what, " needs the full-data refit of the variances: fit with ",
         "refit_variances = TRUE in lmmnn_control() (with the pinned Python library).",
         call. = FALSE)
  }
  if (!py_is_live(object$py)) {
    stop(what, " needs the Python estimator of the fit, which is gone (the object was ",
         "saved and re-loaded, or Python was restarted). Refit the model in this session.",
         call. = FALSE)
  }
  if (is.null(object$train)) {
    stop("This model does not keep its training data (fitted with an older version of lmmnn); ",
         "refit it.", call. = FALSE)
  }
  meth <- sub("\\(\\)$", "", what)
  if (!pyr(reticulate::py_has_attr(object$py, meth))) {
    stop("The installed Python lmmnn library has no ", meth, "(); it needs pylmmnn >= 136fddf. ",
         "See install_lmmnn().", call. = FALSE)
  }
  np <- reticulate::import("numpy", convert = FALSE)
  list(X = keras_features(object$train$X),
       y = np$asarray(object$y - object$y_center),
       groups = reticulate::r_to_py(object$train$groups))
}

check_boot_args <- function(B, level = NULL, n_jobs, seed) {
  stopifnot(is.numeric(B), length(B) == 1, B >= 1)
  if (!is.null(level)) stopifnot(is.numeric(level), length(level) == 1, level > 0, level < 1)
  stopifnot(is.numeric(n_jobs), length(n_jobs) == 1, n_jobs == -1 || n_jobs >= 1)
  if (!is.null(seed)) stopifnot(is.numeric(seed), length(seed) == 1)
  invisible(TRUE)
}

py_seed <- function(seed) if (is.null(seed)) NULL else as.integer(seed)

# Python row names -> the names VarCorr() and confint() use
r_variance_names <- function(nms) {
  nms[nms == "residual"] <- "Residual"
  sub("^icc:", "ICC:", nms)
}

nan_to_na <- function(df) {
  df[] <- lapply(df, function(v) if (is.numeric(v)) { v[is.nan(v)] <- NA; v } else v)
  df
}

py_frame <- function(x) {
  df <- as.data.frame(pyr(x), stringsAsFactors = FALSE)
  attr(df, "pandas.index") <- NULL
  nan_to_na(df)
}

py_series <- function(x) {
  s <- pyr(x$to_dict())
  lapply(s, function(v) if (is.numeric(v) && is.nan(v)) NA_real_ else v)
}

# a pandas attribute of the estimator as an R data frame (NULL if absent)
py_draws <- function(est, name) {
  if (!pyr(reticulate::py_has_attr(est, name))) return(NULL)
  py_frame(reticulate::py_get_attr(est, name))
}

#' Retraining-bootstrap inference for an lmmnn model
#'
#' The Wald intervals of [confint()] treat the network f(X) as known, so they
#' leave out the uncertainty from training it. These functions refit the whole
#' model, **network included**, on simulated data, and so account for it. They
#' wrap the methods of the same names of the Python `lmmnn` estimator
#' (`lmmnn/estimator.py`, pylmmnn commit 136fddf or later) and use the data the
#' model was fit on, which the fitted object keeps; you do not pass matrices.
#'
#' * `bootstrap_variances()`: intervals for the variance components and the
#'   intraclass correlations.
#' * `test_random_effect()`: a likelihood-ratio test of \eqn{\sigma_b^2 = 0}
#'   for a grouping factor.
#' * `residual_variance_crossfit()`: a cross-fitted, bias-corrected estimate
#'   of the residual variance with an interval (gaussian models only).
#'
#' All three are available for random-intercept models (gaussian and GLMM)
#' fitted with `refit_variances = TRUE` (the default). Random-slope and spatial
#' models have no full-data refit and give an error, as do models saved and
#' re-loaded (the Python estimator is needed): refit them in the session.
#'
#' @section Cost:
#' These are long calls. `bootstrap_variances()` and `test_random_effect()`
#' train the network `B` times from scratch (`B` = 200 by default), so they
#' take about `B` times as long as the original fit divided by `n_jobs`;
#' `residual_variance_crossfit()` trains `K * (B + 1)` networks (155 by
#' default). Start with a small `B` to time it, and use `n_jobs` to spread the
#' refits over processes (each uses one TensorFlow thread; `-1` is all cores).
#' The result does not depend on `n_jobs`. Refits that fail are dropped with a
#' warning. Warnings raised inside the refits are counted (`n_warned`), not
#' shown.
#'
#' @section Intervals of `bootstrap_variances()`:
#' The estimates are on the table of [confint()] (variances, `theta`, and
#' `ICC:<factor>`). `lower` and `upper` repeat `normal_fb_lower` and
#' `normal_fb_upper`, the recommended interval: a bias-corrected normal
#' interval on the log scale (variances, theta) or logit scale (ICCs), which
#' falls back to the natural-scale percentile interval of all draws (zeros
#' included) when the estimate is 0 or more than `(1 - level) / 2` of the draws
#' are at the bound. The table also has the `basic_`, `normal_` and
#' `percentile_` intervals, `n_boot` (draws used), `n_at_bound` and
#' `boundary`. In simulation the recommended interval had the best worst-case
#' coverage of the four for random-effect variances and ICCs. Treat the
#' residual-variance interval with caution when the network may overfit
#' (the refits overfit too), and expect some undercoverage for count
#' families (about 0.82 for a Poisson random-effect variance at level 0.95).
#'
#' @section Warm starts:
#' `warm_start = TRUE` starts each refit from the fitted weights, which is
#' faster but not checked by simulation for intervals. For
#' `test_random_effect()` it is known to hurt: warm-started null refits vary
#' less than the fit to the data, and the test rejected a true null 10% of the
#' time at level 0.05 (30 groups) against 6% for refits from scratch. **The
#' default is therefore `warm_start = FALSE`; keep it so for the test.**
#'
#' @section Warning for `residual_variance_crossfit()`:
#' The in-sample residual variance is too small when the network fits part of
#' the noise; a cross-fitted one is too large by the variance the out-of-fold
#' networks add. This function estimates that excess (Mendez and Lohr, 2011)
#' and removes it. In simulation (one grouping factor, `K = 5`, `B = 30`, 200
#' datasets per design, level 0.95) the interval covered 0.94 and 0.95 in two
#' designs with 4 rows per group, where the `bootstrap_variances()` interval
#' for the residual variance covered 0.75 and 0.76. With a misspecified network
#' (a mean the network cannot represent) it covered 0.80 of the attainable
#' residual variance, below the bootstrap's 0.92: the estimate is biased down
#' there. In a plasmode of an accelerometry (NHANES) study (2,000 participants,
#' about 6 rows each, smooth mean learned well) it covered 0.00, where the
#' bootstrap covered 0.94: the correction overcorrected by about a factor of 2,
#' so the estimate fell below the truth in every dataset. **Check it against
#' `bootstrap_variances()` before relying on it.** It was not evaluated with
#' crossed factors or when the network overfits, and `estimate` can be negative
#' (no interval then).
#'
#' @param object A fitted [lmmnn()] / [lmmnn_fit()] model of a random-intercept
#'   (gaussian or GLMM) family.
#' @param B Number of bootstrap fits (`bootstrap_variances()`,
#'   `test_random_effect()`; default 200) or bootstrap replicates of the
#'   cross-fit (`residual_variance_crossfit()`; default 30).
#' @param kind `"parametric"` simulates \eqn{y^* = \hat f(X) + Z b^* (+ e^*)}
#'   from the fitted variances (for GLMMs from the family, with `theta` for
#'   [nbinom2()]), keeping X and the grouping; `"cluster"` resamples the levels
#'   of the grouping factor with their rows (one grouping factor only).
#' @param level Confidence level.
#' @param seed Integer seed for the resampling and each refit's network (as
#'   the `seed` of [lmmnn()]; passed to Python's `random_state`), or `NULL`.
#'   The same seed gives the same result on the same TensorFlow build,
#'   whatever `n_jobs`.
#' @param warm_start Start each refit from the fitted weights; see
#'   "Warm starts". Default `FALSE`.
#' @param n_jobs Number of worker processes for the refits (`-1`: all cores).
#' @param factor For `test_random_effect()`: name of the grouping factor to
#'   test (default: the first).
#' @param K Number of folds of the cross-fit (default 5).
#' @param ... Unused.
#' @return
#' `bootstrap_variances()`: a data frame of class `"lmmnn_bootstrap"`, one row
#' per parameter named as in [confint()] (`Residual`, each grouping factor,
#' `theta`, `ICC:<factor>`), with the Python column names: `estimate`,
#' `lower`, `upper` (the recommended interval), `bias_corrected`, `n_boot`,
#' `basic_lower`, `basic_upper`, `normal_lower`, `normal_upper`,
#' `percentile_lower`, `percentile_upper`, `n_at_bound`, `boundary`,
#' `normal_fb_lower`, `normal_fb_upper` (the exact set is the Python
#' library's). Attributes: `draws` (one row per refit; `NA` for a failed
#' one), `info` (kind, B, level, seed, warm_start, n_failed, n_warned) and
#' `py_result`, the raw Python data frame.
#'
#' `test_random_effect()`: a list of class `"lmmnn_re_test"` with `statistic`
#' (the likelihood-ratio statistic), `p_value`, the bootstrap p-value `(1 + #{T* >= T}) /
#' (n_boot + 1)`, `p_value_chibar` (the asymptotic 50:50 chi-square mixture p-value, which
#' treats f as known), `n_boot` (refits that succeeded), `B` and `factor`.
#' Attributes: `null_draws` (the T*), `info` and `py_result` (the raw Python
#' series).
#'
#' `residual_variance_crossfit()`: a list of class `"lmmnn_crossfit"` with
#' `estimate`, `lower`, `upper`, `std_error`, `crossfit` (the cross-fit
#' residual variance), `K_hat` (the estimated excess), `n_boot`, `B` and `K`.
#' Attributes: `draws` (`K_hat` and `residual` per replicate), `info` and
#' `py_result`.
#' @seealso [confint()] (Wald, or `method = "boot"` for `bootstrap_variances()`),
#'   [lmmnn_control()].
#' @references Mendez, G. and Lohr, S. (2011). Estimating residual variance in
#'   random forest regression. *Computational Statistics & Data Analysis*,
#'   55(11), 2937--2950.
#' @name lmmnn-bootstrap
#' @examples
#' \dontrun{
#' fit <- lmmnn(y ~ x1 + x2 + x3 + (1 | school), d, seed = 1)
#' confint(fit)                          # Wald: f(X) treated as known
#' bt <- bootstrap_variances(fit, B = 50, seed = 1, n_jobs = 4)
#' bt                                    # retrains the network 50 times
#' confint(fit, method = "boot", B = 50, seed = 1)
#' test_random_effect(fit, B = 99, seed = 1)
#' residual_variance_crossfit(fit, K = 5, B = 30, seed = 1)
#' }
NULL

#' @rdname lmmnn-bootstrap
#' @export
bootstrap_variances <- function(object, ...) UseMethod("bootstrap_variances")

#' @rdname lmmnn-bootstrap
#' @export
bootstrap_variances.lmmnn <- function(object, B = 200, kind = c("parametric", "cluster"),
                                      level = 0.95, seed = NULL, warm_start = FALSE,
                                      n_jobs = 1, ...) {
  kind <- match.arg(kind)
  check_boot_args(B, level, n_jobs, seed)
  inp <- boot_inputs(object, "bootstrap_variances()")
  res <- with_python_warnings(object$py$bootstrap_variances(
    inp$X, inp$y, inp$groups, B = as.integer(B), kind = kind, level = level,
    random_state = py_seed(seed), warm_start = isTRUE(warm_start),
    n_jobs = as.integer(n_jobs)))
  out <- py_frame(res)
  rownames(out) <- r_variance_names(rownames(out))
  draws <- py_draws(object$py, "bootstrap_draws_")
  if (!is.null(draws)) names(draws) <- r_variance_names(names(draws))
  attr(out, "draws") <- draws
  attr(out, "info") <- pyr(object$py$bootstrap_info_)
  attr(out, "py_result") <- res
  class(out) <- c("lmmnn_bootstrap", "data.frame")
  out
}

#' @rdname lmmnn-bootstrap
#' @export
test_random_effect <- function(object, ...) UseMethod("test_random_effect")

#' @rdname lmmnn-bootstrap
#' @export
test_random_effect.lmmnn <- function(object, factor = NULL, B = 200, seed = NULL,
                                     warm_start = FALSE, n_jobs = 1, ...) {
  check_boot_args(B, NULL, n_jobs, seed)
  inp <- boot_inputs(object, "test_random_effect()")
  if (!is.null(factor)) {
    if (!is.character(factor) || length(factor) != 1 || !factor %in% names(object$levels)) {
      stop("`factor` must be one of: ", paste(names(object$levels), collapse = ", "), ".",
           call. = FALSE)
    }
  }
  res <- with_python_warnings(object$py$test_random_effect(
    inp$X, inp$y, inp$groups, factor = factor, B = as.integer(B),
    random_state = py_seed(seed), warm_start = isTRUE(warm_start),
    n_jobs = as.integer(n_jobs)))
  out <- py_series(res)
  info <- pyr(object$py$random_effect_test_)
  out$factor <- if (is.null(factor)) names(object$levels)[1] else factor
  out$n_boot <- as.integer(out$n_boot)
  out$B <- as.integer(out$B)
  attr(out, "null_draws") <- as.numeric(unlist(info$null_draws))
  attr(out, "info") <- info[setdiff(names(info), "null_draws")]
  attr(out, "py_result") <- res
  attr(out, "warm_start") <- isTRUE(warm_start)
  class(out) <- "lmmnn_re_test"
  out
}

#' @rdname lmmnn-bootstrap
#' @export
residual_variance_crossfit <- function(object, ...) UseMethod("residual_variance_crossfit")

#' @rdname lmmnn-bootstrap
#' @export
residual_variance_crossfit.lmmnn <- function(object, K = 5, B = 30, level = 0.95,
                                             seed = NULL, n_jobs = 1, ...) {
  check_boot_args(B, level, n_jobs, seed)
  stopifnot(is.numeric(K), length(K) == 1, K >= 2)
  inp <- boot_inputs(object, "residual_variance_crossfit()", gaussian_only = TRUE)
  res <- with_python_warnings(object$py$residual_variance_crossfit(
    inp$X, inp$y, inp$groups, K = as.integer(K), B = as.integer(B), level = level,
    random_state = py_seed(seed), n_jobs = as.integer(n_jobs)))
  out <- py_series(res)
  out$n_boot <- as.integer(out$n_boot)
  out$B <- as.integer(out$B)
  out$K <- as.integer(out$K)
  attr(out, "draws") <- py_draws(object$py, "crossfit_draws_")
  info <- pyr(object$py$crossfit_info_)
  attr(out, "info") <- info[setdiff(names(info), c("folds", "f_oof"))]
  attr(out, "py_result") <- res
  class(out) <- "lmmnn_crossfit"
  out
}

# Print methods -----------------------------------------------------------------

#' @export
as.data.frame.lmmnn_bootstrap <- function(x, ...) {
  for (a in c("draws", "info", "py_result")) attr(x, a) <- NULL
  class(x) <- "data.frame"
  x
}

#' @export
print.lmmnn_bootstrap <- function(x, digits = 3, ...) {
  info <- attr(x, "info")
  cat("Retraining bootstrap for the variance components (", info$kind, ", B = ", info$B,
      ", level ", format(info$level), ")\n", sep = "")
  cat("The network was retrained B times; f(X) uncertainty is included.\n")
  if (isTRUE(info$n_failed > 0)) cat(info$n_failed, "refit(s) failed and were dropped.\n")
  show <- intersect(c("estimate", "lower", "upper", "n_boot", "n_at_bound", "boundary"), names(x))
  tab <- as.data.frame(x)[show]
  tab[] <- lapply(tab, function(v) if (is.double(v)) signif(v, digits) else v)
  print(tab)
  cat("lower/upper: bias-corrected normal interval with a boundary fallback",
      "(normal_fb_*); other intervals are in the columns of the object.\n")
  invisible(x)
}

#' @export
print.lmmnn_re_test <- function(x, digits = 4, ...) {
  cat("Retraining-bootstrap likelihood-ratio test of sigma_b^2 = 0 for `", x$factor, "`\n", sep = "")
  cat(sprintf("  statistic = %s, p-value = %s (%d of B = %d refits used)\n",
              format(x$statistic, digits = digits), format(x$p_value, digits = digits),
              x$n_boot, x$B))
  cat(sprintf("  asymptotic chi-bar-square p-value (treats f as known): %s\n",
              format(x$p_value_chibar, digits = digits)))
  if (isTRUE(attr(x, "warm_start"))) {
    cat("  warm_start = TRUE: this test is oversized (about 0.10 at level 0.05); use FALSE.\n")
  }
  invisible(x)
}

#' @export
print.lmmnn_crossfit <- function(x, digits = 4, ...) {
  cat("Cross-fit residual variance (K = ", x$K, " folds, B = ", x$B, " replicates)\n", sep = "")
  tab <- data.frame(estimate = x$estimate, lower = x$lower, upper = x$upper,
                    std_error = x$std_error, crossfit = x$crossfit, K_hat = x$K_hat,
                    row.names = "Residual")
  tab[] <- lapply(tab, function(v) signif(v, digits))
  print(tab)
  cat("Check against bootstrap_variances() before relying on it: in a plasmode the",
      "correction overcorrected (coverage 0.00).\n")
  invisible(x)
}
