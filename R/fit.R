# Fitting ---------------------------------------------------------------------

#' Control settings for lmmnn fits
#'
#' Settings for the network f(X) and its training. These map one-to-one onto
#' the arguments of the Python `lmmnn.LMMNN` estimator, except
#' `standardize` and `center_y`, which are handled in R.
#'
#' @param hidden_units Integer vector of hidden-layer sizes. `integer(0)`
#'   gives a linear f(X), i.e. an ordinary linear (mixed) model.
#' @param dropout `NULL`, a single dropout rate used after every hidden layer,
#'   or one rate per layer. (In the current Python implementation no dropout
#'   is applied after the *last* hidden layer.)
#' @param activation Activation of the hidden layers (a Keras name).
#' @param batch_size,epochs Minibatch size and maximum number of epochs.
#' @param patience Early-stopping patience (epochs); `NULL` disables early
#'   stopping.
#' @param learning_rate Adam learning rate.
#' @param validation_split Fraction of the training rows held out to monitor
#'   early stopping (see `validation_strategy`). The rows used are returned by
#'   [lmmnn_diagnostics()].
#' @param validation_strategy How the validation rows are chosen, among the
#'   levels of the first grouping factor (locations in spatial models):
#'   `"within_groups"` (default) draws rows at random within groups, keeping
#'   at least one training row in every group, so the network is judged on
#'   groups it has seen; `"whole_groups"` holds out complete, randomly chosen
#'   groups, which assesses prediction for new groups (its validation loss can
#'   stop improving early, so with `restore_best_weights` the network may be
#'   undertrained). Either way, the variance refit and the random effects use
#'   all rows, validation rows included.
#' @param restore_best_weights Logical; with early stopping, keep the weights
#'   (network and variance components) from the epoch with the lowest
#'   monitored loss rather than from the last epoch.
#' @param max_n_blup In spatial mode, the BLUP uses a random subsample of at
#'   most this many training rows (it needs a dense n x n solve).
#' @param refit_variances Logical; random-intercept models (gaussian and GLMM)
#'   only. After training, re-estimate the variance components on the full
#'   training data with f(X) held fixed, and predict the random effects with
#'   them: by maximum likelihood for gaussian models (as
#'   `lme4::lmer(REML = FALSE)` with f(X) as an offset), by the Laplace
#'   likelihood for GLMMs (as `lme4::glmer`). The variances learnt by SGD on
#'   minibatches are biased, in a direction that depends on the data and the
#'   batching (in the Python library's simulations, upward for gaussian and
#'   Poisson responses and slightly downward for binomial ones), and usually
#'   have not converged when training stops; they are kept in
#'   `fit$varcomp$sigma2_b_minibatch` and `fit$varcomp$sigma2_e_minibatch`,
#'   but read the refit values ([VarCorr()][VarCorr.lmmnn]). Random-slope and
#'   spatial models have no refit: their variance components are always the
#'   SGD (minibatch) estimates, and this setting has no effect.
#' @param variance_tol With `refit_variances = FALSE`, warn when an SGD
#'   variance differs from the full-data estimate by more than this relative
#'   amount.
#' @param verbose Keras verbosity (0, 1 or 2).
#' @param standardize Logical; centre and scale numeric fixed-effect columns
#'   (the scaling is stored and re-applied by `predict()`).
#' @param center_y Logical; for gaussian models, subtract the mean of the
#'   response before training and add it back to f(X). This does not change
#'   the variance components, and saves the network from having to learn a
#'   large intercept slowly.
#' @return A list of class `"lmmnn_control"`.
#' @export
#' @examples
#' lmmnn_control(hidden_units = c(32, 16), epochs = 50)
lmmnn_control <- function(hidden_units = c(100L, 50L, 25L, 12L), dropout = NULL,
                          activation = "relu", batch_size = 100L, epochs = 100L,
                          patience = 10L, learning_rate = 1e-3,
                          validation_split = 0.1,
                          validation_strategy = c("within_groups", "whole_groups"),
                          restore_best_weights = TRUE, max_n_blup = 10000L,
                          refit_variances = TRUE, variance_tol = 0.2, verbose = 0L,
                          standardize = TRUE, center_y = TRUE) {
  validation_strategy <- match.arg(validation_strategy)
  stopifnot(
    is.numeric(hidden_units) || length(hidden_units) == 0,
    all(hidden_units >= 1),
    is.null(dropout) || (is.numeric(dropout) && all(dropout >= 0 & dropout < 1)),
    is.character(activation), length(activation) == 1,
    is.null(patience) || (length(patience) == 1 && patience >= 0),
    length(validation_split) == 1, validation_split >= 0, validation_split < 1,
    length(variance_tol) == 1, is.numeric(variance_tol), variance_tol > 0
  )
  structure(list(
    hidden_units = as.integer(hidden_units),
    dropout = if (is.null(dropout)) NULL else as.numeric(dropout),
    activation = activation,
    batch_size = as.integer(batch_size),
    epochs = as.integer(epochs),
    patience = if (is.null(patience)) NULL else as.integer(patience),
    learning_rate = as.numeric(learning_rate),
    validation_split = as.numeric(validation_split),
    validation_strategy = validation_strategy,
    restore_best_weights = isTRUE(restore_best_weights),
    max_n_blup = as.integer(max_n_blup),
    refit_variances = isTRUE(refit_variances),
    variance_tol = as.numeric(variance_tol),
    verbose = as.integer(verbose),
    standardize = isTRUE(standardize),
    center_y = isTRUE(center_y)
  ), class = "lmmnn_control")
}

#' Fit a deep neural network with random effects (LMMNN)
#'
#' Fits the model \eqn{y = f(X) + Zb + \varepsilon} (or its logistic
#' version), where \eqn{f} is a dense neural network, \eqn{b \sim N(0, D)}
#' are random effects and \eqn{\varepsilon \sim N(0, \sigma^2_e I)}. The
#' weights of \eqn{f} and the variance components are trained jointly by
#' minimising the mixed-model negative log-likelihood on minibatches, and the
#' random effects are then predicted (Simchoni and Rosset, 2023): by their BLUP
#' in Gaussian models; in GLMMs by their conditional modes (as `lme4::ranef()`
#' gives for `glmer`). The computation is done by
#' the Python `lmmnn` library through reticulate.
#'
#' @section Variance components:
#' In random-intercept models (gaussian and GLMM), the variance components
#' are re-estimated after training on the full data with f(X) held fixed
#' (`refit_variances` in [lmmnn_control()]), and the random effects are
#' predicted with these. The variances learnt by SGD on minibatches are
#' biased, because the summed minibatch losses are not the full-data
#' likelihood; they are kept in `fit$varcomp$sigma2_b_minibatch` (and
#' `sigma2_e_minibatch`) but [VarCorr()][VarCorr.lmmnn] reports the refit.
#' **Random-slope and spatial models have no refit yet**: their variance
#' components, correlations and kernel parameters are the minibatch
#' estimates. Early stopping keeps the weights of the best epoch
#' (`restore_best_weights`). The Python library warns (re-raised as R
#' warnings) when an SGD variance reaches its lower bound, when a solver does
#' not converge, and, with `refit_variances = FALSE`, when the SGD variances
#' are far from the full-data estimates; [lmmnn_diagnostics()] has the
#' details.
#'
#' With the refit, approximate standard errors and Wald intervals for the
#' variance components (and the intraclass correlations, and \eqn{\theta} for
#' [nbinom2()]) come from the observed information of the full-data
#' likelihood: see [confint()][confint.lmmnn] and [summary()][summary.lmmnn].
#' They treat f(X) as known, so they leave out the uncertainty from training
#' the network.
#'
#' For the negative binomial family the dispersion \eqn{\theta} (variance
#' \eqn{\mu + \mu^2/\theta}) is estimated with the variance components; it is
#' in `fit$varcomp$theta` and `family(fit)$theta`.
#'
#' The random-effect structure is given in `lme4` syntax; see
#' [parse_lmmnn_formula()] for what is supported:
#' * `y ~ x1 + x2 + (1 | school) + (1 | teacher)`: crossed random intercepts;
#' * `y ~ x1 + (1 + time | subject)` or `(1 + poly(time, 2) | subject)`:
#'   random intercept and slopes on raw powers of `time` (`||` for
#'   uncorrelated random coefficients);
#' * `y ~ x1 + gp(lon, lat)`: spatial Gaussian-process random effect;
#' * `family = binomial()` (logit or probit link), `poisson()` or
#'   [nbinom2()] with `(1 | cluster)` or crossed `(1 | g1) + (1 | g2)`:
#'   binomial, Poisson or negative binomial GLMM.
#'
#' The fixed-effect part is turned into a matrix with [stats::model.matrix()]
#' (factors get treatment contrasts) without the intercept column, since
#' f(X) has its own bias. Numeric columns are standardised (see
#' [lmmnn_control()]). Grouping variables are passed to Python as character,
#' and random effects are reported by their original level labels.
#'
#' @section Reproducibility:
#' `seed` is passed to the Python estimator's `random_state`, which seeds
#' Python, NumPy and TensorFlow. Results are reproducible only on the same
#' TensorFlow build (version, platform and CPU/GPU); different builds can give
#' slightly different fits for the same seed.
#'
#' @section Saving fitted models:
#' Python objects do not survive [saveRDS()]. A fitted `lmmnn` object keeps
#' every estimated quantity in R, and (with `keep_weights = TRUE`) the
#' trained network as serialised Keras weights, so a saved object can be
#' re-loaded with [readRDS()] (or [load_lmmnn()]) and used for prediction;
#' the network is rebuilt in Python on first use.
#'
#' @param formula A two-sided `lme4`-style formula (see Details).
#' @param data A data frame.
#' @param family `gaussian()` (default), `binomial()` (logit or probit
#'   link), `poisson()` (log link) or [nbinom2()] (negative binomial, log
#'   link, dispersion estimated); all but gaussian fit a GLMM (mode
#'   `"glmm"`).
#' @param seed Integer seed passed to `random_state`, or `NULL`.
#' @param control Training settings, see [lmmnn_control()].
#' @param na.action How to handle missing values, see [stats::na.action()].
#' @param contrasts Optional list of contrasts for factors, as in
#'   [stats::model.matrix()].
#' @param keep_weights Logical; store the trained network's weights in the
#'   returned object so that it can be saved and re-loaded.
#' @return An object of class `"lmmnn"`. Use [VarCorr()][VarCorr.lmmnn],
#'   [ranef()][ranef.lmmnn], [predict()][predict.lmmnn], [fitted()],
#'   [residuals()], [summary()] and [plot()] on it.
#' @references Simchoni, G. and Rosset, S. (2023). Integrating Random Effects
#'   in Deep Neural Networks. *Journal of Machine Learning Research*,
#'   24(156), 1--57. <https://jmlr.org/papers/v24/22-0501.html>
#' @seealso [lmmnn_fit()] for the matrix interface.
#' @export
#' @examples
#' # Formula parsing needs no Python:
#' parse_lmmnn_formula(y ~ x1 + x2 + (1 | school) + (1 | teacher))
#'
#' \dontrun{
#' set.seed(1)
#' n <- 2000; q <- 50
#' d <- data.frame(x1 = runif(n, -1, 1), x2 = runif(n, -1, 1), x3 = runif(n, -1, 1),
#'                 school = factor(sample(sprintf("s%02d", 1:q), n, TRUE)))
#' b <- rnorm(q, sd = sqrt(2))
#' d$y <- cos(2 * d$x1) + d$x2^2 + d$x1 * d$x3 + b[d$school] + rnorm(n)
#' fit <- lmmnn(y ~ x1 + x2 + x3 + (1 | school), d, seed = 1,
#'              control = lmmnn_control(hidden_units = c(32, 16), epochs = 60))
#' fit
#' VarCorr(fit)
#' head(ranef(fit)$school)
#' predict(fit, newdata = d[1:5, ])
#' predict(fit, newdata = d[1:5, ], re.form = NA)  # f(X) only
#' }
lmmnn <- function(formula, data = NULL, family = stats::gaussian(), seed = NULL,
                  control = lmmnn_control(), na.action = stats::na.omit,
                  contrasts = NULL, keep_weights = TRUE) {
  cl <- match.call()
  family <- check_family(family)
  stopifnot(inherits(control, "lmmnn_control"))
  pf <- parse_lmmnn_formula(formula, family)
  pf <- expand_dot(pf, data)
  env <- environment(stats::as.formula(formula))

  # one model frame over every variable, so NA handling is joint
  vars <- model_vars(pf)
  all_f <- stats::reformulate(sprintf("`%s`", vars), env = env)
  mf_all <- stats::model.frame(all_f, data = data, na.action = na.action,
                               drop.unused.levels = TRUE)
  na_act <- attr(mf_all, "na.action")
  if (!nrow(mf_all)) stop("No complete observations.", call. = FALSE)

  mf <- stats::model.frame(pf$fixed, data = mf_all, drop.unused.levels = TRUE)
  tt <- stats::terms(mf)
  y <- stats::model.response(mf)
  X <- fixed_matrix(tt, mf, contrasts)
  num_cols <- numeric_columns(tt, X, mf)
  scaling <- make_scaling(X, if (control$standardize) num_cols else rep(FALSE, ncol(X)))

  groups <- NULL; levels_list <- NULL; time <- NULL; coords <- NULL
  if (length(pf$groups)) {
    groups <- group_values(pf$groups, mf_all)
    levels_list <- group_levels(pf$groups, mf_all, groups)
  }
  if (!is.null(pf$time)) {
    time <- mf_all[[pf$time]]
    if (!is.numeric(time)) stop("The time variable `", pf$time, "` must be numeric.", call. = FALSE)
  }
  if (!is.null(pf$coords)) {
    coords <- as.matrix(mf_all[pf$coords])
    if (!is.numeric(coords)) stop("gp() coordinates must be numeric.", call. = FALSE)
  }

  obj <- lmmnn_engine(
    X = apply_scaling(X, scaling), y = y, mode = pf$mode, groups = groups,
    levels = levels_list, time = time, coords = coords,
    slope_degree = pf$slope_degree, estimate_cors = pf$estimate_cors,
    re_names = pf$re_names, family = family, seed = seed, control = control,
    keep_weights = keep_weights
  )
  obj$call <- cl
  obj$interface <- "formula"
  obj$formula <- stats::as.formula(formula)
  obj$parsed <- pf
  obj$terms <- tt
  obj$xlevels <- stats::.getXlevels(tt, mf)
  obj$contrasts <- attr(X, "contrasts")
  obj$x_colnames <- colnames(X)
  obj$scaling <- scaling
  obj$na.action <- na_act
  if (!is.null(pf$coords)) names(obj$ranef[[1]])[seq_along(pf$coords)] <- pf$coords
  obj
}

#' Fit LMMNN from matrices (no formula)
#'
#' Matrix interface to the same model as [lmmnn()]. The mode is inferred from
#' the arguments: `coords` gives `"spatial"`, `time` gives `"slopes"`,
#' a non-gaussian `family` gives `"glmm"`, otherwise
#' `"intercepts"`.
#'
#' @param x Numeric matrix (or data frame of numeric columns) of fixed-effect
#'   features, n x p (p may be 0).
#' @param y Response: numeric; 0/1, logical or a two-level factor for
#'   `binomial()`; non-negative whole numbers for `poisson()` and
#'   [nbinom2()].
#' @param groups Grouping labels: a vector, or a data frame / matrix with one
#'   column per (crossed) grouping factor.
#' @param time Numeric vector of times (slopes mode).
#' @param coords Numeric n x 2 matrix of locations (spatial mode).
#' @param family `gaussian()`, `binomial()` (logit or probit link),
#'   `poisson()` or [nbinom2()].
#' @param slope_degree Highest power of `time` with a random coefficient.
#' @param estimate_cors `TRUE` (estimate all correlations between the random
#'   coefficients), `FALSE` (none), or a character vector of index pairs as
#'   used by Python, e.g. `"01"`.
#' @inheritParams lmmnn
#' @return An object of class `"lmmnn"`; for prediction pass the new feature
#'   matrix as `newdata` and `groups`, `time`, `coords` as further arguments
#'   to [predict.lmmnn()].
#' @export
#' @examples
#' \dontrun{
#' n <- 1000
#' x <- matrix(runif(3 * n, -1, 1), n)
#' g <- sample(letters, n, TRUE)
#' y <- x[, 1] + rnorm(26)[match(g, letters)] + rnorm(n)
#' fit <- lmmnn_fit(x, y, groups = g, seed = 1)
#' predict(fit, x[1:3, ], groups = g[1:3])
#' }
lmmnn_fit <- function(x, y, groups = NULL, time = NULL, coords = NULL,
                      family = stats::gaussian(), slope_degree = 1L,
                      estimate_cors = TRUE, seed = NULL,
                      control = lmmnn_control(), keep_weights = TRUE) {
  cl <- match.call()
  family <- check_family(family)
  stopifnot(inherits(control, "lmmnn_control"))
  x <- as_feature_matrix(x)
  n <- nrow(x)
  if (length(y) != n) stop("`x` and `y` have different numbers of rows.", call. = FALSE)

  if (!is.null(coords)) {
    if (!is.null(groups)) stop("Spatial (`coords`) and grouping (`groups`) random effects cannot be combined.", call. = FALSE)
    if (family$family != "gaussian") {
      stop("Spatial random effects are not supported with family = ", family$family, "().", call. = FALSE)
    }
    mode <- "spatial"
  } else if (!is.null(time)) {
    mode <- "slopes"
    if (family$family != "gaussian") {
      stop("Random slopes are not supported with family = ", family$family, "().", call. = FALSE)
    }
  } else if (family$family != "gaussian") {
    mode <- "glmm"
  } else {
    mode <- "intercepts"
  }

  levels_list <- NULL; gdf <- NULL; group_spec <- NULL
  if (mode != "spatial") {
    if (is.null(groups)) stop("`groups` is required unless `coords` is given.", call. = FALSE)
    gdf <- as_group_frame(groups)
    if (nrow(gdf) != n) stop("`groups` has ", nrow(gdf), " rows, `x` has ", n, ".", call. = FALSE)
    if (mode == "slopes" && ncol(gdf) != 1) {
      stop("mode '", mode, "' supports a single grouping variable.", call. = FALSE)
    }
    orig <- if (is.data.frame(groups)) groups else as.data.frame(groups, stringsAsFactors = FALSE)
    group_spec <- lapply(names(gdf), function(nm) list(name = nm, expr = as.name(nm)))
    names(orig) <- names(gdf)
    levels_list <- group_levels(group_spec, orig, gdf)
  }
  if (mode == "slopes") {
    time <- as.numeric(time)
    if (length(time) != n) stop("`time` must have one value per row.", call. = FALSE)
  }
  if (!is.null(coords)) {
    coords <- as.matrix(coords)
    if (nrow(coords) != n || ncol(coords) < 2 || !is.numeric(coords)) {
      stop("`coords` must be a numeric n x 2 matrix.", call. = FALSE)
    }
    if (is.null(colnames(coords))) colnames(coords) <- paste0("coord", seq_len(ncol(coords)))
  }
  cors <- character()
  if (mode == "slopes") {
    if (length(slope_degree) != 1 || !is.numeric(slope_degree) || is.na(slope_degree) ||
        slope_degree < 1 || slope_degree != round(slope_degree)) {
      stop("`slope_degree` must be a whole number >= 1. For random intercepts only, ",
           "leave out `time`.", call. = FALSE)
    }
    slope_degree <- as.integer(slope_degree)
    cors <- if (isTRUE(estimate_cors)) {
      apply(utils::combn(0:slope_degree, 2), 2, paste0, collapse = "")
    } else if (isFALSE(estimate_cors)) character() else as.character(estimate_cors)
  }

  scaling <- make_scaling(x, rep(control$standardize, ncol(x)))
  re_names <- if (mode == "slopes") slope_names("time", slope_degree) else NULL
  obj <- lmmnn_engine(
    X = apply_scaling(x, scaling), y = y, mode = mode, groups = gdf, levels = levels_list,
    time = time, coords = coords, slope_degree = slope_degree, estimate_cors = cors,
    re_names = re_names, family = family, seed = seed, control = control,
    keep_weights = keep_weights
  )
  obj$call <- cl
  obj$interface <- "matrix"
  obj$x_colnames <- colnames(x)
  obj$scaling <- scaling
  obj$parsed <- list(mode = mode, groups = group_spec, time = if (mode == "slopes") "time",
                     slope_degree = if (mode == "slopes") slope_degree,
                     estimate_cors = cors, coords = colnames(coords), family = family,
                     re_names = re_names)
  if (!is.null(coords)) names(obj$ranef[[1]])[seq_len(ncol(coords))] <- colnames(coords)
  obj
}

as_feature_matrix <- function(x) {
  if (is.data.frame(x)) x <- as.matrix(x)
  if (is.null(dim(x))) x <- matrix(x, ncol = 1)
  if (!is.numeric(x)) stop("`x` must be numeric.", call. = FALSE)
  storage.mode(x) <- "double"
  if (is.null(colnames(x)) && ncol(x)) colnames(x) <- paste0("x", seq_len(ncol(x)))
  x
}

as_group_frame <- function(groups) {
  if (is.null(dim(groups))) {
    out <- data.frame(group = as.character(groups), stringsAsFactors = FALSE)
  } else {
    g <- as.data.frame(groups, stringsAsFactors = FALSE)
    nms <- names(g)
    if (is.null(colnames(groups))) nms <- paste0("group", seq_along(g))
    out <- as.data.frame(lapply(g, as.character), stringsAsFactors = FALSE)
    names(out) <- nms
  }
  out
}

# Python call + extraction of all estimates into R -----------------------------

lmmnn_engine <- function(X, y, mode, groups, levels, time, coords, slope_degree,
                         estimate_cors, re_names, family, seed, control, keep_weights) {
  one <- names(levels)[lengths(levels) < 2]
  if (length(one)) {
    stop("Grouping factor(s) ", paste(one, collapse = ", "),
         " must have more than one level (as in lme4).", call. = FALSE)
  }
  many <- names(levels)[lengths(levels) >= nrow(X)]
  if (family$family == "gaussian" && length(many)) {
    stop("Grouping factor(s) ", paste(many, collapse = ", "), " must have fewer levels than ",
         "observations (as in lme4): otherwise the random-effect and residual variances ",
         "are not identifiable.", call. = FALSE)
  }
  n <- nrow(X)
  y_raw <- y
  y <- switch(family$family, binomial = binary_response(y),
              poisson = , nbinom2 = count_response(y, family$family),
              as.numeric(y))
  if (anyNA(y)) stop("Missing values in the response.", call. = FALSE)
  y_center <- if (family$family == "gaussian" && control$center_y) mean(y) else 0

  check_python()  # after the input checks above, which need no Python
  dropout <- control$dropout
  if (!is.null(dropout)) dropout <- if (length(dropout) == 1) dropout else as.list(dropout)
  est <- .lmmnn_py$LMMNN(
    mode = mode,
    family = py_family(family),
    hidden_units = do.call(reticulate::tuple, as.list(control$hidden_units)),
    dropout = dropout,
    activation = control$activation,
    slope_degree = if (is.null(slope_degree)) 1L else as.integer(slope_degree),
    estimate_cors = as.list(estimate_cors),
    batch_size = control$batch_size,
    epochs = control$epochs,
    patience = control$patience,
    learning_rate = control$learning_rate,
    validation_split = control$validation_split,
    validation_strategy = control_value(control, "validation_strategy", "within_groups"),
    restore_best_weights = control_value(control, "restore_best_weights", TRUE),
    max_n_blup = control$max_n_blup,
    refit_variances = !isFALSE(control$refit_variances),
    variance_tol = control_value(control, "variance_tol", 0.2),
    random_state = if (is.null(seed)) NULL else as.integer(seed),
    verbose = control$verbose
  )
  np <- reticulate::import("numpy", convert = FALSE)
  args <- list(keras_features(X), np$asarray(y - y_center))
  if (!is.null(groups)) args$groups <- reticulate::r_to_py(groups)
  if (!is.null(time)) args$time <- np$asarray(as.numeric(time))
  if (!is.null(coords)) args$coords <- np$asarray(unname(coords))
  with_python_warnings(do.call(est$fit, args))

  # --- variance components
  sigma2_e <- py_none_or(est$sigma2_e_, as.numeric)
  sb <- unlist(pyr(est$sigma2_b_))
  if (mode == "slopes" && length(sb)) names(sb) <- re_names
  rho <- unlist(pyr(est$rho_))
  spatial <- NULL
  if (mode == "spatial") {
    sp <- pyr(est$spatial_params_)
    spatial <- list(
      sigma2 = as.numeric(sp$sigma2), lengthscale2 = as.numeric(sp$lengthscale2),
      locations = matrix(pyr(est$locations_), ncol = ncol(coords),
                         dimnames = list(NULL, colnames(coords))),
      u = as.numeric(pyr(reticulate::py_get_attr(est, "_spatial_u")))
    )
  }
  sb_mb <- unlist(pyr(est$sigma2_b_minibatch_))
  if (mode == "slopes" && length(sb_mb)) names(sb_mb) <- re_names
  theta <- py_attr_or_null(est, "theta_", as.numeric)
  varcomp <- list(sigma2_e = sigma2_e, sigma2_b = sb,
                  sigma2_e_minibatch = py_none_or(est$sigma2_e_minibatch_, as.numeric),
                  sigma2_b_minibatch = sb_mb,
                  rho = if (length(rho)) rho else NULL, spatial = spatial,
                  theta = theta,
                  theta_minibatch = py_attr_or_null(est, "theta_minibatch_", as.numeric),
                  log_vcov = extract_log_vcov(est))
  if (family$family == "nbinom2") family <- nbinom2_family(theta)

  # --- random effects, keyed by original level labels, and their posterior
  # variances (random intercepts only)
  ranef <- extract_ranef(est, mode, groups, levels, re_names, spatial)
  ranef_var <- extract_ranef_var(est, groups, levels)

  hist <- pyr(est$history_$history)
  hist <- lapply(hist, function(h) as.numeric(unlist(h)))

  cache <- new.env(parent = emptyenv())
  fixed_model <- est$fixed_model_
  cache$fixed_model <- fixed_model

  obj <- structure(list(
    py = est,
    cache = cache,
    mode = mode,
    family = family,
    control = control,
    seed = seed,
    nobs = n,
    y = y,
    y_center = y_center,
    # what the retraining-bootstrap methods refit on (the estimator keeps no data)
    train = if (mode %in% c("intercepts", "glmm")) list(X = X, groups = groups),
    varcomp = varcomp,
    ranef = ranef,
    ranef_var = ranef_var,
    levels = levels,
    history = hist,
    n_epochs = as.integer(pyr(est$n_epochs_)),
    diagnostics = extract_diagnostics(est, mode, sb, rho),
    weights_raw = if (keep_weights) keras_to_raw(fixed_model) else NULL,
    python = list(ref = .lmmnn_python_ref,
                  lmmnn = tryCatch(pyr(.lmmnn_py$`__version__`), error = function(e) NA),
                  tensorflow = tryCatch(pyr(reticulate::import("tensorflow", convert = FALSE)$`__version__`),
                                        error = function(e) NA))
  ), class = "lmmnn")

  f_train <- predict_f_scaled(obj, X)
  re <- re_parts(obj, groups, time, coords)
  eta <- f_train + re$zb
  obj$f_train <- f_train
  obj$linear.predictors <- eta
  obj$fitted.values <- family$linkinv(eta)
  obj$re_sd_train <- if (!is.null(re$post_var)) sqrt(re$post_var) else NULL
  obj
}

# A Python attribute converted with f, or NULL when the estimator lacks it
# (older library versions) or it is None.
py_attr_or_null <- function(est, name, f = identity) {
  if (!pyr(reticulate::py_has_attr(est, name))) return(NULL)
  py_none_or(reticulate::py_get_attr(est, name), f)
}

is_py_none <- function(x) {
  reticulate::py_eval("lambda x: x is None", convert = TRUE)(x)
}

# Covariance of the log-variances from the observed information of the refit
# (variance_cov_), as a matrix named as in VarCorr() ("Residual", factors,
# "theta"); NULL without a refit.
extract_log_vcov <- function(est) {
  if (!pyr(reticulate::py_has_attr(est, "variance_cov_"))) return(NULL)
  cov <- est$variance_cov_
  if (is_py_none(cov)) return(NULL)
  nms <- as.character(unlist(pyr(cov$index$tolist())))
  nms[nms == "residual"] <- "Residual"
  m <- matrix(as.numeric(pyr(cov$to_numpy())), length(nms), length(nms),
              dimnames = list(nms, nms))
  m
}

# Posterior (conditional) variances of the random intercepts, one named vector
# per grouping factor in the order of `levels`; NULL when not available.
extract_ranef_var <- function(est, groups, levels) {
  if (!pyr(reticulate::py_has_attr(est, "random_effects_var_"))) return(NULL)
  rv <- est$random_effects_var_
  if (is_py_none(rv)) return(NULL)
  gnames <- names(groups)
  out <- lapply(seq_along(gnames), function(k) {
    s <- if (length(gnames) == 1) rv else reticulate::py_get_item(rv, gnames[k])
    v <- as.numeric(pyr(s$to_numpy()))
    names(v) <- as.character(unlist(pyr(s$index$tolist())))
    v[levels[[k]]]
  })
  names(out) <- gnames
  out
}

# A setting of a control object, with a default for objects made by older
# versions of the package (e.g. a re-loaded fit's control).
control_value <- function(control, name, default) {
  if (is.null(control[[name]])) default else control[[name]]
}

# Run a Python call, re-raising the Python lmmnn library's warnings (variance
# at its lower bound, solver not converged, SGD/refit gap) as R warnings.
# pylmmnn gives them their own class, lmmnn.LMMNNWarning (a RuntimeWarning);
# older versions raise plain RuntimeWarnings, which cannot be told apart from
# other libraries' by file (their stacklevel points at the caller), so there
# every RuntimeWarning is re-raised. Other Python warnings (e.g. Keras
# deprecations) are shown as before.
with_python_warnings <- function(expr) {
  pywarn <- reticulate::import("warnings", convert = FALSE)
  builtins <- reticulate::import_builtins(convert = FALSE)
  cls <- lmmnn_warning_class()
  ctx <- pywarn$catch_warnings(record = TRUE)
  log <- ctx$`__enter__`()
  exited <- FALSE
  on.exit(if (!exited) ctx$`__exit__`(NULL, NULL, NULL), add = TRUE)
  pywarn$simplefilter("always", category = cls)
  res <- force(expr)
  ctx$`__exit__`(NULL, NULL, NULL)
  exited <- TRUE
  for (w in reticulate::iterate(log)) {
    if (pyr(builtins$issubclass(w$category, cls))) {
      warning(pyr(builtins$str(w$message)), call. = FALSE)
    } else {
      pywarn$showwarning(w$message, w$category, w$filename, w$lineno)
    }
  }
  res
}

lmmnn_warning_class <- function() {
  if (pyr(reticulate::py_has_attr(.lmmnn_py, "LMMNNWarning"))) {
    return(.lmmnn_py$LMMNNWarning)
  }
  reticulate::import_builtins(convert = FALSE)$RuntimeWarning
}

# Training and solver diagnostics, converted to R types: 1-based row
# positions, named vectors, a data frame of the per-epoch variances.
extract_diagnostics <- function(est, mode, sigma2_b, rho) {
  attr_or_null <- function(name) {
    if (pyr(reticulate::py_has_attr(est, name))) reticulate::py_get_attr(est, name) else NULL
  }
  num_or_null <- function(name) {
    v <- attr_or_null(name)
    if (is.null(v)) NULL else py_none_or(v, as.numeric)
  }
  named_vec <- function(name, f) {
    v <- attr_or_null(name)
    if (is.null(v)) return(NULL)
    v <- pyr(v)
    if (!length(v)) return(NULL)
    vapply(v, f, f(v[[1]]))
  }
  vidx <- attr_or_null("validation_index_")
  vidx <- if (is.null(vidx)) integer() else as.integer(pyr(vidx)) + 1L

  # per-epoch SGD variances, columns named as in VarCorr()
  vh <- attr_or_null("variance_history_")
  if (!is.null(vh)) {
    vh <- pyr(vh$reset_index())
    vh <- as.data.frame(lapply(vh, as.numeric), check.names = FALSE)
    nms <- names(vh)
    b_names <- if (mode == "spatial") c("sigma2", "lengthscale2") else names(sigma2_b)
    for (k in seq_along(b_names)) nms[nms == paste0("sigma2_b", k - 1)] <- b_names[k]
    for (k in seq_along(rho)) nms[nms == paste0("rho", k - 1)] <- paste0("rho_", names(rho)[k])
    nms[nms == "sigma2_e"] <- "Residual"
    names(vh) <- nms
    vh$epoch <- as.integer(vh$epoch)
  }

  solver_info <- attr_or_null("solver_info_")
  list(
    best_epoch = { b <- num_or_null("best_epoch_"); if (is.null(b)) NULL else as.integer(b) },
    validation_index = vidx,
    variance_history = vh,
    variance_gap = rename_residual(named_vec("variance_gap_", as.numeric)),
    laplace_max_step = num_or_null("laplace_max_step_"),
    converged = named_vec("converged_", isTRUE),
    solver_info = if (is.null(solver_info)) NULL else pyr(solver_info)
  )
}

rename_residual <- function(v) {
  if (length(v)) names(v)[names(v) == "residual"] <- "Residual"
  v
}

extract_ranef <- function(est, mode, groups, levels, re_names, spatial) {
  re <- est$random_effects_
  if (mode == "spatial") {
    df <- as.data.frame(spatial$locations)
    df$b <- as.numeric(spatial$sigma2 * exp(-sq_dist(spatial$locations, spatial$locations) /
                                              (2 * spatial$lengthscale2)) %*% spatial$u)
    out <- list(df)
    names(out) <- "gp"
    return(structure(out, class = "ranef.lmmnn"))
  }
  series_to_vec <- function(s) {
    v <- as.numeric(pyr(s$to_numpy()))
    names(v) <- as.character(unlist(pyr(s$index$tolist())))
    v
  }
  gnames <- names(groups)
  if (mode == "slopes") {
    m <- matrix(pyr(re$to_numpy()), ncol = length(re_names))
    lev_py <- as.character(unlist(pyr(re$index$tolist())))
    lv <- levels[[1]]
    df <- as.data.frame(m[match(lv, lev_py), , drop = FALSE])
    names(df) <- re_names
    rownames(df) <- lv
    out <- list(df)
    names(out) <- gnames
    return(structure(out, class = "ranef.lmmnn"))
  }
  vals <- if (length(gnames) == 1) {
    list(series_to_vec(re))
  } else {
    lapply(gnames, function(g) series_to_vec(reticulate::py_get_item(re, g)))
  }
  out <- lapply(seq_along(gnames), function(k) {
    lv <- levels[[k]]
    data.frame(`(Intercept)` = unname(vals[[k]][lv]), row.names = lv, check.names = FALSE)
  })
  names(out) <- gnames
  structure(out, class = "ranef.lmmnn")
}

sq_dist <- function(A, B) {
  A <- as.matrix(A); B <- as.matrix(B)
  pmax(outer(rowSums(A^2), rowSums(B^2), "+") - 2 * tcrossprod(A, B), 0)
}
