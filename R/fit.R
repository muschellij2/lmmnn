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
#' @param validation_split Fraction of the training data used for validation
#'   (early stopping). Note: the Python estimator sorts the data by group so
#'   that minibatches hold whole clusters; the validation set is therefore the
#'   *last groups* in that order, not a random subsample.
#' @param max_n_blup In spatial mode, the BLUP uses a random subsample of at
#'   most this many training rows (it needs a dense n x n solve).
#' @param refit_variances Logical; binomial models with several grouping
#'   factors only. After training, re-estimate the variance components on the
#'   full training data with f(X) held fixed, by maximising the Laplace
#'   likelihood (as `lme4::glmer` does with f(X) as an offset), and predict the
#'   random effects with them. The estimates from the minibatch loss alone,
#'   which can differ noticeably from the full-data estimates, are kept in
#'   `fit$varcomp$sigma2_b_minibatch`.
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
                          validation_split = 0.1, max_n_blup = 10000L,
                          refit_variances = TRUE, verbose = 0L, standardize = TRUE, center_y = TRUE) {
  stopifnot(
    is.numeric(hidden_units) || length(hidden_units) == 0,
    all(hidden_units >= 1),
    is.null(dropout) || (is.numeric(dropout) && all(dropout >= 0 & dropout < 1)),
    is.character(activation), length(activation) == 1,
    is.null(patience) || (length(patience) == 1 && patience >= 0),
    length(validation_split) == 1, validation_split >= 0, validation_split < 1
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
    max_n_blup = as.integer(max_n_blup),
    refit_variances = isTRUE(refit_variances),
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
#' in Gaussian models; in binomial models by their posterior means (one
#' grouping factor) or conditional modes (several). The computation is done by the Python `lmmnn` library through
#' reticulate.
#'
#' The random-effect structure is given in `lme4` syntax; see
#' [parse_lmmnn_formula()] for what is supported:
#' * `y ~ x1 + x2 + (1 | school) + (1 | teacher)`: crossed random intercepts;
#' * `y ~ x1 + (1 + time | subject)` or `(1 + poly(time, 2) | subject)`:
#'   random intercept and slopes on raw powers of `time` (`||` for
#'   uncorrelated random coefficients);
#' * `y ~ x1 + gp(lon, lat)`: spatial Gaussian-process random effect;
#' * `family = binomial()` with `(1 | cluster)` or crossed
#'   `(1 | g1) + (1 | g2)`: logistic GLMM.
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
#' @param family `gaussian()` (default) or `binomial()` (logit link, mode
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
#' `family = binomial()` gives `"glmm"`, otherwise `"intercepts"`.
#'
#' @param x Numeric matrix (or data frame of numeric columns) of fixed-effect
#'   features, n x p (p may be 0).
#' @param y Response: numeric, or 0/1 / logical / two-level factor for
#'   `binomial()`.
#' @param groups Grouping labels: a vector, or a data frame / matrix with one
#'   column per (crossed) grouping factor.
#' @param time Numeric vector of times (slopes mode).
#' @param coords Numeric n x 2 matrix of locations (spatial mode).
#' @param family `gaussian()` or `binomial()`.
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
    if (family$family == "binomial") stop("Spatial random effects are not supported with family = binomial().", call. = FALSE)
    mode <- "spatial"
  } else if (!is.null(time)) {
    mode <- "slopes"
    if (family$family == "binomial") stop("Random slopes are not supported with family = binomial().", call. = FALSE)
  } else if (family$family == "binomial") {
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
  check_python()
  n <- nrow(X)
  y_raw <- y
  y <- if (family$family == "binomial") binary_response(y) else as.numeric(y)
  if (anyNA(y)) stop("Missing values in the response.", call. = FALSE)
  y_center <- if (family$family == "gaussian" && control$center_y) mean(y) else 0

  dropout <- control$dropout
  if (!is.null(dropout)) dropout <- if (length(dropout) == 1) dropout else as.list(dropout)
  est <- .lmmnn_py$LMMNN(
    mode = mode,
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
    max_n_blup = control$max_n_blup,
    refit_variances = !isFALSE(control$refit_variances),
    random_state = if (is.null(seed)) NULL else as.integer(seed),
    verbose = control$verbose
  )
  np <- reticulate::import("numpy", convert = FALSE)
  args <- list(keras_features(X), np$asarray(y - y_center))
  if (!is.null(groups)) args$groups <- reticulate::r_to_py(groups)
  if (!is.null(time)) args$time <- np$asarray(as.numeric(time))
  if (!is.null(coords)) args$coords <- np$asarray(unname(coords))
  do.call(est$fit, args)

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
  varcomp <- list(sigma2_e = sigma2_e, sigma2_b = sb, sigma2_b_minibatch = sb_mb,
                  rho = if (length(rho)) rho else NULL, spatial = spatial)

  # --- random effects, keyed by original level labels
  ranef <- extract_ranef(est, mode, groups, levels, re_names, spatial)
  check_zero_ranef(ranef, varcomp, mode)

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
    varcomp = varcomp,
    ranef = ranef,
    levels = levels,
    history = hist,
    n_epochs = as.integer(pyr(est$n_epochs_)),
    weights_raw = if (keep_weights) keras_to_raw(fixed_model) else NULL,
    python = list(ref = .lmmnn_python_ref,
                  lmmnn = tryCatch(pyr(.lmmnn_py$`__version__`), error = function(e) NA),
                  tensorflow = tryCatch(pyr(reticulate::import("tensorflow", convert = FALSE)$`__version__`),
                                        error = function(e) NA))
  ), class = "lmmnn")

  f_train <- predict_f_scaled(obj, X)
  eta <- f_train + re_contribution(obj, groups, time, coords)
  obj$f_train <- f_train
  obj$linear.predictors <- eta
  obj$fitted.values <- family$linkinv(eta)
  obj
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

# pylmmnn (at the pinned commit) predicts the random effects of a single-factor
# binomial GLMM with fixed 5-point Gauss-Hermite quadrature, which underflows
# for large clusters and then returns exactly 0. A real estimate is (almost
# surely) never exactly 0, so warn when that happens.
check_zero_ranef <- function(ranef, varcomp, mode) {
  if (mode != "glmm" || length(ranef) != 1) return(invisible(FALSE))
  b <- ranef[[1]][[1]]
  zero <- sum(b == 0, na.rm = TRUE)
  if (zero && any(varcomp$sigma2_b > 1e-8)) {
    warning(zero, " of ", length(b), " predicted random effects are exactly 0. The Python ",
            "lmmnn library's single-factor binomial GLMM underflows for large clusters; ",
            "predictions for these groups ignore their random effect.", call. = FALSE)
    return(invisible(TRUE))
  }
  invisible(FALSE)
}

sq_dist <- function(A, B) {
  A <- as.matrix(A); B <- as.matrix(B)
  pmax(outer(rowSums(A^2), rowSums(B^2), "+") - 2 * tcrossprod(A, B), 0)
}
