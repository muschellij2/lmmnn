# S3 methods -----------------------------------------------------------------

#' @importFrom nlme ranef VarCorr
#' @export
nlme::ranef

#' @export
nlme::VarCorr

# Random-effect parts of new rows, computed in R from the stored estimates
# (as the Python estimator's _random_part()): zb = Z b_hat over the seen
# levels; post_var = summed posterior variances of those levels' effects
# (NULL when unavailable: slopes, spatial, older fits); prior_var = summed
# variances sigma2_b of the factors whose level is unseen.
re_parts <- function(object, groups = NULL, time = NULL, coords = NULL,
                     allow.new.levels = TRUE, which = NULL) {
  mode <- object$mode
  if (mode == "spatial") {
    sp <- object$varcomp$spatial
    coords <- as.matrix(coords)
    K <- sp$sigma2 * exp(-sq_dist(coords, sp$locations) / (2 * sp$lengthscale2))
    zb <- as.numeric(K %*% sp$u)
    return(list(zb = zb, post_var = NULL, prior_var = numeric(length(zb))))
  }
  n <- nrow(groups)
  zb <- numeric(n)
  prior_var <- numeric(n)
  rv <- if (mode %in% c("intercepts", "glmm")) object$ranef_var else NULL
  post_var <- if (!is.null(rv)) numeric(n) else NULL
  gnames <- names(object$ranef)
  if (is.null(which)) which <- gnames
  for (k in seq_along(gnames)) {
    if (!gnames[k] %in% which) next
    re <- object$ranef[[k]]
    g <- groups[[k]]
    idx <- match(g, rownames(re))
    new <- is.na(idx) & !is.na(g)
    if (any(new) && !allow.new.levels) {
      stop("New levels of `", gnames[k], "` in newdata: ",
           paste(utils::head(unique(g[new]), 5), collapse = ", "),
           ". Use allow.new.levels = TRUE to predict them.", call. = FALSE)
    }
    seen <- !is.na(idx)
    if (mode == "slopes") {
      B <- as.matrix(re)
      powers <- outer(as.numeric(time), 0:(ncol(B) - 1), `^`)
      contrib <- rowSums(B[idx[seen], , drop = FALSE] * powers[seen, , drop = FALSE])
    } else {
      contrib <- re[[1]][idx[seen]]
      prior_var[new] <- prior_var[new] + object$varcomp$sigma2_b[[gnames[k]]]
      if (!is.null(post_var)) post_var[seen] <- post_var[seen] + rv[[k]][idx[seen]]
    }
    zb[seen] <- zb[seen] + contrib
    zb[is.na(g)] <- NA
  }
  if (mode == "slopes") zb[is.na(time)] <- NA
  list(zb = zb, post_var = post_var, prior_var = prior_var)
}

re_contribution <- function(...) re_parts(...)$zb

# Put new feature columns in training order: by name when newdata has column
# names, by position otherwise (or when training used the default x1, x2, ...
# names and newdata's names are different ones).
match_feature_columns <- function(X, train_names, named) {
  p <- length(train_names)
  if (ncol(X) != p) {
    stop("newdata gives ", ncol(X), " fixed-effect columns, the model has ", p, ".", call. = FALSE)
  }
  if (!named || !p || identical(colnames(X), train_names)) return(X)
  miss <- setdiff(train_names, colnames(X))
  if (!length(miss)) return(X[, train_names, drop = FALSE])
  if (identical(train_names, paste0("x", seq_len(p)))) return(X)
  stop("newdata lacks column(s) ", paste(miss, collapse = ", "),
       " used in fitting.", call. = FALSE)
}

# Which grouping factors a re.form selects (NULL = all, character() = none).
re_form_groups <- function(object, re.form) {
  if (is.null(re.form)) return(names(object$ranef))
  if (length(re.form) == 1 && is.na(re.form)) return(character())
  if (inherits(re.form, "formula")) {
    rhs <- re.form[[length(re.form)]]
    if (identical(rhs, 0) || identical(rhs, 0L)) return(character())
    if (object$mode == "spatial") {
      if (length(find_gp(rhs))) return(names(object$ranef))
      return(character())
    }
    bars <- reformulas::findbars(re.form)
    nms <- vapply(bars, function(b) deparse1(b[[3]]), character(1))
    bad <- setdiff(nms, names(object$ranef))
    if (length(bad)) stop("re.form refers to unknown grouping factor(s): ", paste(bad, collapse = ", "), call. = FALSE)
    if (object$mode == "slopes" && length(nms)) return(names(object$ranef))
    return(nms)
  }
  stop("`re.form` must be NULL, NA, ~0 or a formula of random-effect terms.", call. = FALSE)
}

# Assemble the pieces of new data: scaled X, groups, time, coords.
new_data_parts <- function(object, newdata, groups = NULL, time = NULL, coords = NULL,
                           need_re = TRUE) {
  pf <- object$parsed
  if (identical(object$interface, "formula")) {
    if (!is.data.frame(newdata)) newdata <- as.data.frame(newdata)
    tt <- stats::delete.response(object$terms)
    mf <- stats::model.frame(tt, newdata, xlev = object$xlevels, na.action = stats::na.pass)
    X <- fixed_matrix(tt, mf, object$contrasts)
    n <- nrow(newdata)
    if (need_re) {
      if (length(pf$groups)) {
        miss <- setdiff(unlist(lapply(pf$groups, function(g) all.vars(g$expr))), names(newdata))
        if (length(miss)) stop("newdata lacks grouping variable(s): ", paste(miss, collapse = ", "), call. = FALSE)
        groups <- group_values(pf$groups, newdata)
      }
      if (!is.null(pf$time)) time <- newdata[[pf$time]]
      if (!is.null(pf$coords)) coords <- as.matrix(newdata[pf$coords])
    }
  } else {
    named <- !is.null(colnames(newdata))
    X <- as_feature_matrix(newdata)
    X <- match_feature_columns(X, object$x_colnames, named)
    n <- nrow(X)
    if (need_re && object$mode != "spatial") {
      if (is.null(groups)) stop("Supply `groups` for the new rows.", call. = FALSE)
      groups <- as_group_frame(groups)
      names(groups) <- names(object$ranef)
    }
  }
  if (need_re) {
    if (object$mode == "slopes" && (is.null(time) || length(time) != n)) {
      stop("Supply `time` for every new row.", call. = FALSE)
    }
    if (object$mode == "spatial" && (is.null(coords) || nrow(as.matrix(coords)) != n)) {
      stop("Supply coordinates for every new row.", call. = FALSE)
    }
  }
  list(X = apply_scaling(X, object$scaling), groups = groups, time = time,
       coords = coords, n = n)
}

#' Predictions from an lmmnn model
#'
#' @param object A fitted `"lmmnn"` object.
#' @param newdata For formula fits, a data frame with the fixed-effect
#'   variables and (unless `re.form = NA`) the grouping / time / coordinate
#'   variables. For [lmmnn_fit()] fits, the new feature matrix, with
#'   `groups`, `time` or `coords` passed in `...`. If `NULL`, predictions for
#'   the training data are returned.
#' @param type `"response"` (default; probabilities for binomial models,
#'   expected counts for Poisson and negative binomial models) or `"link"`
#'   (the linear predictor f(X) + Zb).
#' @param re.form Which random effects to include, as in `lme4`: `NULL`
#'   (all), `NA` or `~0` (none: the network f(X) alone), or a formula such as
#'   `~ (1 | school)` selecting some of several crossed intercepts.
#' @param allow.new.levels Logical. When `TRUE` (the default here, unlike
#'   `lme4`), levels not seen in training are predicted as set by
#'   `new.groups`; when `FALSE` they raise an error. In spatial models every
#'   location is "new"-safe: effects at new coordinates are obtained by
#'   kriging.
#' @param new.groups How GLMMs predict, on the response scale, a row with a
#'   level not seen in training, whose random effect \eqn{b_k \sim N(0,
#'   \sigma^2_{b_k})} is unknown. `"marginal"` (default) averages over it,
#'   giving the population mean for a new group: \eqn{\exp(\eta + \sum_k
#'   \sigma^2_{b_k}/2)} for Poisson and negative binomial models,
#'   \eqn{\Phi(\eta / \sqrt{1 + \sum_k \sigma^2_{b_k}})} for the probit link,
#'   and 30-point Gauss-Hermite quadrature for the logit link, where \eqn{\eta}
#'   is f(X) plus the effects of the row's seen levels (a crossed row with
#'   one level seen integrates over the unseen factor only). `"zero"` sets the
#'   unknown effects to 0 and returns \eqn{g^{-1}(\eta)}, the response of a
#'   typical (median) new group, as `lme4`'s `predict(allow.new.levels =
#'   TRUE)` does. Rows whose levels were all seen, gaussian models, the link
#'   scale and factors left out by `re.form` are unaffected.
#' @param se.fit Logical; random-intercept models (gaussian and GLMM) with
#'   `type = "link"` only. Also return the standard deviation of the
#'   random-effect part \eqn{Zb} of each row: the square root of the summed
#'   posterior (conditional) variances of the row's seen levels (see
#'   `ranef(condVar = TRUE)`), plus \eqn{\sigma^2_{b_k}} for each unseen level.
#'   It conditions on the estimated f(X) and variance components, and leaves
#'   out the residual variance and the uncertainty in f(X), so it is not the
#'   standard error of the whole prediction.
#' @param ... For matrix fits: `groups`, `time`, `coords` for the new rows.
#' @return A numeric vector; with `se.fit = TRUE`, a list with elements
#'   `fit` and `se.fit`.
#' @export
#' @examples
#' \dontrun{
#' predict(fit, newdata = d)                 # f(X) + Zb
#' predict(fit, newdata = d, re.form = NA)   # f(X)
#' predict(fit, newdata = d, type = "link", se.fit = TRUE)
#' }
predict.lmmnn <- function(object, newdata = NULL, type = c("response", "link"),
                          re.form = NULL, allow.new.levels = TRUE,
                          new.groups = c("marginal", "zero"), se.fit = FALSE, ...) {
  type <- match.arg(type)
  new.groups <- match.arg(new.groups)
  which <- re_form_groups(object, re.form)
  include_re <- length(which) > 0
  if (se.fit) check_se_fit(object, type, include_re)
  if (is.null(newdata)) {
    all_re <- include_re && setequal(which, names(object$ranef))
    if (include_re && !all_re) stop("Partial re.form needs `newdata`.", call. = FALSE)
    eta <- if (all_re) object$linear.predictors else object$f_train
    out <- if (type == "response") object$family$linkinv(eta) else eta
    out <- stats::napredict(object$na.action, out)
    if (se.fit) {
      if (is.null(object$re_sd_train)) stop(se_fit_unavailable(), call. = FALSE)
      return(list(fit = out, se.fit = stats::napredict(object$na.action, object$re_sd_train)))
    }
    return(out)
  }
  dots <- list(...)
  parts <- new_data_parts(object, newdata, groups = dots$groups, time = dots$time,
                          coords = dots$coords, need_re = include_re)
  eta <- predict_f_scaled(object, parts$X)
  re <- NULL
  if (include_re) {
    re <- re_parts(object, parts$groups, parts$time, parts$coords,
                   allow.new.levels = allow.new.levels, which = which)
    eta <- eta + re$zb
  }
  out <- if (type == "link") {
    eta
  } else if (object$mode == "glmm" && new.groups == "marginal" && !is.null(re)) {
    glmm_marginal_mean(eta, re$prior_var, object$family)
  } else {
    object$family$linkinv(eta)
  }
  if (se.fit) {
    if (is.null(re$post_var)) stop(se_fit_unavailable(), call. = FALSE)
    return(list(fit = out, se.fit = sqrt(re$post_var + re$prior_var)))
  }
  out
}

check_se_fit <- function(object, type, include_re) {
  if (!object$mode %in% c("intercepts", "glmm")) {
    stop("se.fit = TRUE is available for random-intercept models only.", call. = FALSE)
  }
  if (type != "link") {
    stop("se.fit is the standard deviation of Zb on the link scale: use type = \"link\".",
         call. = FALSE)
  }
  if (!include_re) stop("se.fit = TRUE needs the random effects (re.form = NULL).", call. = FALSE)
  if (is.null(object$ranef_var)) stop(se_fit_unavailable(), call. = FALSE)
}

se_fit_unavailable <- function() {
  paste("Posterior variances of the random effects are not available for this fit",
        "(fitted with an older version of the Python lmmnn library, or their",
        "computation failed): refit the model.")
}

#' Predicted random effects of an lmmnn model
#'
#' Predicted random effects: BLUPs for Gaussian models; conditional modes for
#' GLMMs.
#' One data frame per grouping factor with the
#' original level labels as row names (like `lme4::ranef()`): column
#' `(Intercept)` for random intercepts, plus one column per power of time
#' for random slopes. For spatial models, a single data frame `gp` with the
#' unique training locations and their effect `b`.
#'
#' @param object A fitted `"lmmnn"` object.
#' @param condVar Logical; random-intercept models only. Attach the posterior
#'   (conditional) variances of the random effects to each data frame as
#'   attribute `"postVar"`, a 1 x 1 x (number of levels) array, as `lme4` does.
#'   Gaussian models: \eqn{diag((Z'Z/\sigma^2_e + D^{-1})^{-1})}; GLMMs: the
#'   Laplace approximation \eqn{diag((Z'WZ + D^{-1})^{-1})} at the conditional
#'   modes. They condition on the estimated variance components and f(X).
#'   With crossed factors each is the variance of one factor's effect (the
#'   covariance between factors is not kept, as in `lme4`).
#'   `as.data.frame()` gives them as standard deviations (`condsd`).
#' @param ... Unused.
#' @return A list of data frames, of class `"ranef.lmmnn"`.
#' @export
#' @examples
#' \dontrun{
#' ranef(fit)$school
#' as.data.frame(ranef(fit, condVar = TRUE))
#' }
#' @method ranef lmmnn
ranef.lmmnn <- function(object, condVar = FALSE, ...) {
  out <- object$ranef
  if (!condVar) return(out)
  if (!object$mode %in% c("intercepts", "glmm")) {
    stop("condVar = TRUE is available for random-intercept models only.", call. = FALSE)
  }
  if (is.null(object$ranef_var)) stop(se_fit_unavailable(), call. = FALSE)
  for (k in seq_along(out)) {
    v <- object$ranef_var[[k]]
    attr(out[[k]], "postVar") <- array(unname(v), c(1L, 1L, length(v)))
  }
  out
}

#' @export
print.ranef.lmmnn <- function(x, ...) {
  print(lapply(unclass(x), function(d) { attr(d, "postVar") <- NULL; d }), ...)
  invisible(x)
}

#' @export
as.data.frame.ranef.lmmnn <- function(x, row.names = NULL, optional = FALSE, ...) {
  rows <- lapply(names(x), function(g) {
    d <- x[[g]]
    pv <- attr(d, "postVar")
    do.call(rbind, lapply(seq_along(d), function(j) {
      out <- data.frame(grpvar = g, term = names(d)[j],
                        grp = factor(rownames(d), levels = rownames(d)),
                        condval = d[[j]], stringsAsFactors = FALSE)
      if (!is.null(pv)) out$condsd <- sqrt(as.numeric(pv))
      out
    }))
  })
  out <- do.call(rbind, rows)
  rownames(out) <- NULL
  out
}

#' Variance components of an lmmnn model
#'
#' @param x A fitted `"lmmnn"` object.
#' @param sigma Unused (for compatibility with the generic).
#' @param ... Unused.
#' The variances reported are the full-data re-estimates with f(X) fixed for
#' random-intercept models (unless `refit_variances = FALSE` in
#' [lmmnn_control()]), and the SGD (minibatch) estimates for random-slope and
#' spatial models, which have no refit. The minibatch estimates of
#' random-intercept models are in `x$varcomp$sigma2_b_minibatch` (and
#' `sigma2_e_minibatch`); they are biased and should not be preferred to the
#' refit values.
#'
#' @return An object of class `"VarCorr.lmmnn"`; `as.data.frame()` gives a
#'   data frame in the same layout as `lme4`'s (`grp`, `var1`, `var2`,
#'   `vcov`, `sdcor`). For spatial models the kernel variance is listed with
#'   `var1 = "sigma2"` and the squared length-scale with
#'   `var1 = "lengthscale"` (`vcov` = \eqn{\ell^2}, `sdcor` = \eqn{\ell}).
#' @export
#' @examples
#' \dontrun{
#' VarCorr(fit)
#' as.data.frame(VarCorr(fit))
#' }
#' @method VarCorr lmmnn
VarCorr.lmmnn <- function(x, sigma = 1, ...) {
  vc <- x$varcomp
  rows <- list()
  add <- function(grp, var1, var2, vcov, sdcor) {
    rows[[length(rows) + 1]] <<- data.frame(grp = grp, var1 = var1, var2 = var2,
                                            vcov = vcov, sdcor = sdcor,
                                            stringsAsFactors = FALSE)
  }
  corr <- NULL
  if (x$mode == "spatial") {
    sp <- vc$spatial
    lab <- if (!is.null(x$parsed$gp_label)) x$parsed$gp_label else "gp"
    add(lab, "sigma2", NA, sp$sigma2, sqrt(sp$sigma2))
    add(lab, "lengthscale", NA, sp$lengthscale2, sqrt(sp$lengthscale2))
  } else if (x$mode == "slopes") {
    g <- names(x$ranef)
    nm <- names(vc$sigma2_b)
    s2 <- unname(vc$sigma2_b)
    for (j in seq_along(s2)) add(g, nm[j], NA, s2[j], sqrt(s2[j]))
    corr <- diag(length(s2))
    dimnames(corr) <- list(nm, nm)
    fixed_zero <- matrix(TRUE, length(s2), length(s2))
    diag(fixed_zero) <- FALSE
    for (key in names(vc$rho)) {
      ij <- as.integer(strsplit(key, "")[[1]]) + 1
      r <- vc$rho[[key]]
      corr[ij[1], ij[2]] <- corr[ij[2], ij[1]] <- r
      fixed_zero[ij[1], ij[2]] <- fixed_zero[ij[2], ij[1]] <- FALSE
      add(g, nm[ij[1]], nm[ij[2]], r * sqrt(s2[ij[1]] * s2[ij[2]]), r)
    }
    attr(corr, "fixed_zero") <- fixed_zero
  } else {
    for (g in names(vc$sigma2_b)) add(g, "(Intercept)", NA, vc$sigma2_b[[g]], sqrt(vc$sigma2_b[[g]]))
  }
  if (!is.null(vc$sigma2_e)) add("Residual", NA, NA, vc$sigma2_e, sqrt(vc$sigma2_e))
  structure(list(table = do.call(rbind, rows), mode = x$mode, corr = corr),
            class = "VarCorr.lmmnn")
}

#' @export
as.data.frame.VarCorr.lmmnn <- function(x, row.names = NULL, optional = FALSE, ...) {
  x$table
}

#' @export
print.VarCorr.lmmnn <- function(x, digits = max(3, getOption("digits") - 2), ...) {
  tab <- x$table
  main <- tab[is.na(tab$var2), ]
  if (x$mode == "spatial") {
    sp <- main[which(main$var1 == "sigma2"), ]
    ls <- main[which(main$var1 == "lengthscale"), ]
    out <- data.frame(Groups = c(sp$grp, if ("Residual" %in% main$grp) "Residual"),
                      Name = c("sigma2", if ("Residual" %in% main$grp) ""),
                      Variance = c(sp$vcov, main$vcov[main$grp == "Residual"]),
                      Std.Dev. = c(sp$sdcor, main$sdcor[main$grp == "Residual"]))
    print(format_vc(out, digits), right = FALSE, row.names = FALSE)
    cat("Length-scale:", format(ls$sdcor, digits = digits),
        " (squared:", format(ls$vcov, digits = digits), ")\n")
    return(invisible(x))
  }
  out <- data.frame(Groups = ifelse(duplicated(main$grp), "", main$grp),
                    Name = ifelse(is.na(main$var1), "", main$var1),
                    Variance = main$vcov, Std.Dev. = main$sdcor,
                    stringsAsFactors = FALSE)
  out <- format_vc(out, digits)
  if (!is.null(x$corr)) {
    k <- nrow(x$corr)
    fz <- attr(x$corr, "fixed_zero")
    cols <- lapply(seq_len(k - 1), function(j) {
      vapply(seq_len(nrow(out)), function(i) {
        if (i <= j || i > k) return("")
        if (fz[i, j]) "." else formatC(x$corr[i, j], digits = 2, format = "f")
      }, "")
    })
    # distinct blank names: as.data.frame() would deparse empty ones
    names(cols) <- c("Corr", strrep(" ", seq_len(max(0, k - 2))))
    out <- cbind(out, as.data.frame(cols, check.names = FALSE, stringsAsFactors = FALSE))
  }
  print(out, right = FALSE, row.names = FALSE)
  if (!is.null(x$corr) && any(attr(x$corr, "fixed_zero"))) {
    cat("(\".\" = correlation fixed at 0)\n")
  }
  invisible(x)
}

format_vc <- function(out, digits) {
  out$Variance <- format(out$Variance, digits = digits)
  out$Std.Dev. <- format(out$Std.Dev., digits = digits)
  out
}

# Estimates, standard errors and Wald intervals of the variance components
# (and theta), on the log scale, and of the ICCs, on the logit scale by the
# delta method; as the Python estimator's variance_summary(). NULL without
# the refit's covariance.
variance_ci_table <- function(object, level = 0.95) {
  V <- object$varcomp$log_vcov
  if (is.null(V)) return(NULL)
  stopifnot(length(level) == 1, level > 0, level < 1)
  vc <- object$varcomp
  nms <- rownames(V)
  est <- vapply(nms, function(k) {
    switch(k, Residual = vc$sigma2_e, theta = vc$theta, vc$sigma2_b[[k]])
  }, numeric(1))
  z <- stats::qnorm(0.5 + level / 2)
  se_log <- sqrt(diag(V))
  out <- data.frame(estimate = est, std_error = est * se_log,
                    lower = est * exp(-z * se_log), upper = est * exp(z * se_log),
                    row.names = nms)
  resid <- latent_residual_variance(object$family)
  if (is.null(resid) || !is.na(resid)) out <- rbind(out, icc_ci_table(est, V, resid, z))
  out[] <- lapply(out, function(v) { v[is.nan(v)] <- NA; v })
  out
}

icc_ci_table <- function(theta, V, residual, z) {
  nms <- names(theta)
  b <- setdiff(nms, c("Residual", "theta"))
  total <- sum(theta[b]) + if (is.null(residual)) theta[["Residual"]] else residual
  free <- stats::setNames(is.finite(diag(V)), nms)
  rows <- lapply(b, function(k) {
    icc <- theta[[k]] / total
    rest <- total - theta[[k]]
    if (!free[[k]]) return(c(icc, NA, NA, NA))
    grad <- -theta / rest
    grad[[k]] <- 1
    g <- grad[free]
    se_logit <- sqrt(drop(t(g) %*% V[free, free, drop = FALSE] %*% g))
    lg <- stats::qlogis(icc)
    c(icc, icc * (1 - icc) * se_logit,
      stats::plogis(lg - z * se_logit), stats::plogis(lg + z * se_logit))
  })
  out <- as.data.frame(do.call(rbind, rows))
  names(out) <- c("estimate", "std_error", "lower", "upper")
  rownames(out) <- paste0("ICC:", b)
  out
}

no_ci_message <- function(object) {
  if (object$mode %in% c("slopes", "spatial")) {
    return("Standard errors are not available for random-slope and spatial models (no full-data refit).")
  }
  if (isFALSE(object$control$refit_variances)) {
    return("Standard errors need refit_variances = TRUE in lmmnn_control().")
  }
  "Standard errors are not available for this fit (older Python lmmnn library); refit the model."
}

#' Wald confidence intervals for the variance components of an lmmnn model
#'
#' Approximate intervals for the variance components of random-intercept
#' models (gaussian and GLMM, with `refit_variances = TRUE`), from the observed
#' information of the full-data likelihood that the refit maximises (the exact
#' Gaussian likelihood, or the Laplace likelihood for GLMMs). Variances
#' (and the negative binomial dispersion `theta`) get intervals on the log
#' scale; the intraclass correlations `ICC:<factor>`, \eqn{\sigma^2_{b_k} /
#' (\sum_j \sigma^2_{b_j} + \sigma^2_e)}, on the logit scale by the delta
#' method. For binomial GLMMs the ICC is on the latent scale, with residual
#' variance \eqn{\pi^2/3} (logit link) or 1 (probit link); Poisson and
#' negative binomial models have no ICC, because theirs depends on the mean.
#' A variance estimated at its lower bound (0) has no interval (`NA`).
#'
#' **f(X) is treated as known**, as in Wald inference for a mixed model with
#' a fixed offset: the intervals leave out the uncertainty from training the
#' network, so they are too narrow when f(X) is poorly determined.
#' In simulations with few observations per group, coverage of the residual
#' variance fell as low as 7-23% and of the ICC to 28-62% (nominal 95%);
#' the random-intercept variance was less affected. A bootstrap that retrains
#' the network recovered most of the coverage in pilot runs but is not yet in
#' the package. Until it is, read these intervals as lower bounds on the
#' uncertainty, especially with few observations per group. The same applies
#' to `se.fit` in [predict()][predict.lmmnn] and to `ranef(condVar = TRUE)`.
#'
#' @param object A fitted `"lmmnn"` object.
#' @param parm Names (as in the row names of the result) or indices of the
#'   parameters; all by default.
#' @param level Confidence level.
#' @param method `"wald"` (default; the intervals described above) or
#'   `"boot"`: the retraining parametric bootstrap, [bootstrap_variances()],
#'   whose `lower` / `upper` (the recommended `normal_fb` interval) are
#'   returned. It retrains the network `B` times, so it takes much longer; see
#'   [bootstrap_variances()] for the cost and the intervals.
#' @param ... Unused with `method = "wald"`; with `method = "boot"` further
#'   arguments of [bootstrap_variances()] (`B`, `kind`, `seed`, `warm_start`,
#'   `n_jobs`).
#' @return A matrix with one row per parameter and columns for the lower and
#'   upper limits. `summary(fit)$variance_ci` has the estimates and standard
#'   errors too. With `method = "boot"` the bootstrap result is the attribute
#'   `"bootstrap"`.
#' @export
#' @examples
#' \dontrun{
#' confint(fit)
#' }
confint.lmmnn <- function(object, parm, level = 0.95, method = c("wald", "boot"), ...) {
  method <- match.arg(method)
  tab <- if (method == "boot") {
    boot <- bootstrap_variances(object, level = level, ...)
    as.data.frame(boot)[c("lower", "upper")]
  } else {
    variance_ci_table(object, level)
  }
  if (is.null(tab)) stop(no_ci_message(object), call. = FALSE)
  if (!missing(parm)) tab <- tab[parm, , drop = FALSE]
  out <- as.matrix(tab[c("lower", "upper")])
  colnames(out) <- paste(format(100 * c(1 - level, 1 + level) / 2, trim = TRUE,
                                scientific = FALSE, digits = 3), "%")
  if (method == "boot") attr(out, "bootstrap") <- boot
  out
}

#' @export
fitted.lmmnn <- function(object, ...) {
  stats::napredict(object$na.action, object$fitted.values)
}

#' Residuals of an lmmnn model
#'
#' @param object A fitted `"lmmnn"` object.
#' @param type `"response"` (observed minus fitted, the latter including the
#'   random effects), `"pearson"` (divided by the residual standard
#'   deviation, by \eqn{\sqrt{p(1-p)}} for binomial models, by
#'   \eqn{\sqrt{\mu}} for Poisson models, or by \eqn{\sqrt{\mu + \mu^2/\theta}}
#'   for negative binomial models) or
#'   `"deviance"` (signed square roots of the observations' contributions to
#'   the deviance; the default for `lme4::glmer` fits, and equal to the
#'   response residuals for gaussian models).
#' @param ... Unused.
#' @return A numeric vector.
#' @export
residuals.lmmnn <- function(object, type = c("response", "pearson", "deviance"), ...) {
  type <- match.arg(type)
  mu <- object$fitted.values
  y <- object$y
  r <- y - mu
  fam <- object$family$family
  if (type == "pearson") {
    r <- switch(fam,
                binomial = r / sqrt(mu * (1 - mu)),
                poisson = r / sqrt(mu),
                nbinom2 = r / sqrt(object$family$variance(mu)),
                r / sqrt(object$varcomp$sigma2_e))
  } else if (type == "deviance" && fam != "gaussian") {
    r <- sign(r) * sqrt(object$family$dev.resids(y, mu, rep(1, length(y))))
  }
  stats::naresid(object$na.action, r)
}

#' @export
nobs.lmmnn <- function(object, ...) object$nobs

#' @export
formula.lmmnn <- function(x, ...) x$formula

#' @export
family.lmmnn <- function(object, ...) object$family

describe_network <- function(object) {
  hu <- object$control$hidden_units
  p <- length(object$x_colnames)
  arch <- paste(c(p, hu, 1), collapse = " -> ")
  paste0(arch, " (", object$control$activation,
         if (!is.null(object$control$dropout)) paste0(", dropout ", paste(object$control$dropout, collapse = "/")),
         ")")
}

group_summary <- function(object) {
  if (object$mode == "spatial") {
    return(paste0("locations, ", nrow(object$varcomp$spatial$locations)))
  }
  paste(names(object$ranef), vapply(object$ranef, nrow, 1L), sep = ", ", collapse = "; ")
}

family_label <- function(family) {
  canonical <- c(gaussian = "identity", binomial = "logit", poisson = "log", nbinom2 = "log")
  if (identical(unname(canonical[family$family]), family$link)) return(family$family)
  paste0(family$family, " (", family$link, " link)")
}

estimation_note <- function(object) {
  refit <- !isFALSE(object$control$refit_variances)
  if (object$mode %in% c("slopes", "spatial")) {
    return("variance components are minibatch (SGD) estimates (no full-data refit)")
  }
  if (object$mode == "glmm") {
    return(paste0("Laplace approximation; random effects are conditional modes",
                  if (refit) paste0("; variance", if (length(object$varcomp$sigma2_b) > 1) "s",
                                    if (!is.null(object$varcomp$theta)) " and theta",
                                    " re-estimated on the full training data with f(X) fixed")))
  }
  # gaussian random intercepts: older fits (no residual minibatch estimate) had no refit
  if (refit && !is.null(object$varcomp$sigma2_e_minibatch)) {
    return("variances re-estimated by maximum likelihood on the full training data with f(X) fixed")
  }
  NULL
}

# The SGD (minibatch) variances, when they differ from the reported ones.
minibatch_variances <- function(object) {
  vc <- object$varcomp
  mb <- c(vc$sigma2_b_minibatch, Residual = vc$sigma2_e_minibatch, theta = vc$theta_minibatch)
  rep <- c(vc$sigma2_b, Residual = if (!is.null(vc$sigma2_e_minibatch)) vc$sigma2_e,
           theta = if (!is.null(vc$theta_minibatch)) vc$theta)
  if (!length(mb) || identical(unname(mb), unname(rep[names(mb)]))) return(NULL)
  mb
}

convergence_problems <- function(object) {
  conv <- object$diagnostics$converged
  if (!length(conv)) return(character())
  names(conv)[!conv]
}

#' Training and solver diagnostics of an lmmnn fit
#'
#' What the Python estimator records about training and about the solvers
#' run after it.
#'
#' @param object A fitted `"lmmnn"` object.
#' @return A list of class `"lmmnn_diagnostics"` with elements
#'   * `n_epochs`: epochs trained;
#'   * `best_epoch`: the epoch whose weights were kept (equal to `n_epochs`
#'     unless `restore_best_weights` restored an earlier one);
#'   * `validation_index`: positions (1-based, among the `nobs()` observations
#'     used in the fit) of the rows held out for early stopping;
#'   * `variance_history`: data frame of the SGD variance components at the
#'     end of each epoch, with columns named as in [VarCorr()][VarCorr.lmmnn];
#'   * `variance_gap`: relative difference \eqn{|SGD - refit| / refit} per
#'     variance component (random-intercept models; `NULL` otherwise);
#'   * `laplace_max_step`: GLMMs only, the largest change of the Laplace mode
#'     over the last Newton step of the minibatch loss, at the fitted values
#'     (above 1e-6, it had not converged);
#'   * `converged`: named logical vector, as applicable: `laplace_loss`,
#'     `refit` (the full-data variance refit), `random_effects` (BLUP or
#'     conditional-mode solve);
#'   * `solver_info`: the solvers' details, as a list.
#'
#'   Elements are `NULL` for fits made with an older version of the Python
#'   library.
#' @export
#' @examples
#' \dontrun{
#' lmmnn_diagnostics(fit)$converged
#' }
lmmnn_diagnostics <- function(object) {
  stopifnot(inherits(object, "lmmnn"))
  d <- object$diagnostics
  if (is.null(d)) d <- list()
  structure(c(list(n_epochs = object$n_epochs), d), class = "lmmnn_diagnostics")
}

#' @export
print.lmmnn_diagnostics <- function(x, digits = max(3, getOption("digits") - 3), ...) {
  cat("Epochs trained:", x$n_epochs)
  if (!is.null(x$best_epoch)) cat("; weights from epoch", x$best_epoch)
  cat("\n")
  cat("Validation rows:", length(x$validation_index), "\n")
  if (length(x$variance_gap)) {
    cat("Relative gap, SGD vs refit variances: ",
        paste(names(x$variance_gap), format(x$variance_gap, digits = digits),
              sep = " ", collapse = ", "), "\n", sep = "")
  }
  if (!is.null(x$laplace_max_step)) {
    cat("Laplace loss, last Newton step:", format(x$laplace_max_step, digits = digits), "\n")
  }
  if (length(x$converged)) {
    cat("Converged: ", paste(names(x$converged), ifelse(x$converged, "yes", "NO"),
                             sep = " ", collapse = ", "), "\n", sep = "")
  }
  invisible(x)
}

python_status <- function(object) {
  if (has_live_network(object)) return(NULL)
  if (!is.null(object$weights_raw)) {
    return("Python network not loaded; it will be rebuilt from the stored weights on first prediction.")
  }
  NA_character_
}

#' @export
print.lmmnn <- function(x, digits = max(3, getOption("digits") - 3), ...) {
  cat("LMMNN fit (mode: ", x$mode, ", family: ", family_label(x$family), ")\n", sep = "")
  if (!is.null(x$formula)) cat("Formula:", deparse1(x$formula), "\n")
  cat("Network:", describe_network(x), "\n")
  est <- estimation_note(x)
  if (!is.null(est)) cat("Estimation:", est, "\n")
  cat("Random effects:\n")
  print(VarCorr(x), digits = digits)
  if (!is.null(x$varcomp$theta)) {
    cat("Dispersion (theta):", format(x$varcomp$theta, digits = digits), "\n")
  }
  cat("Number of obs: ", x$nobs, ", groups: ", group_summary(x), "\n", sep = "")
  cat("Epochs:", x$n_epochs, "\n")
  bad <- convergence_problems(x)
  if (length(bad)) {
    cat("Warning: not converged: ", paste(bad, collapse = ", "),
        " (see lmmnn_diagnostics())\n", sep = "")
  }
  st <- python_status(x)
  if (!is.null(st)) {
    if (is.na(st)) {
      warning("The Python model of this lmmnn object is gone (NULL reference) and ",
              "no weights were stored (keep_weights = FALSE): predict() will fail.",
              call. = FALSE)
    } else {
      cat("Note:", st, "\n")
    }
  }
  invisible(x)
}

#' Summarise an lmmnn fit
#'
#' @param object A fitted `"lmmnn"` object.
#' @param level Confidence level of the Wald intervals of the variance
#'   components (see [confint.lmmnn()]).
#' @param ... Unused.
#' @return An object of class `"summary.lmmnn"` with the variance
#'   components, group sizes, scaled residuals, network description and
#'   training history summary; `variance_ci` is a data frame with the
#'   estimate, standard error and Wald interval of each variance component,
#'   intraclass correlation and dispersion (random-intercept models with the
#'   full-data refit; `NULL` otherwise).
#' @export
summary.lmmnn <- function(object, level = 0.95, ...) {
  h <- object$history
  last <- function(v) if (length(v)) v[length(v)] else NA_real_
  structure(list(
    call = object$call, mode = object$mode, family = object$family,
    formula = object$formula, network = describe_network(object),
    estimation = estimation_note(object),
    sigma2_b_minibatch = minibatch_variances(object),
    best_epoch = object$diagnostics$best_epoch,
    converged = object$diagnostics$converged,
    varcor = VarCorr(object), theta = object$varcomp$theta,
    variance_ci = variance_ci_table(object, level), level = level,
    nobs = object$nobs, groups = group_summary(object),
    resid = stats::quantile(residuals(object, type = "pearson"), na.rm = TRUE),
    n_epochs = object$n_epochs, epochs_max = object$control$epochs,
    loss = last(h$loss), val_loss = last(h$val_loss),
    best_val_loss = if (length(h$val_loss)) min(h$val_loss) else NA_real_,
    seed = object$seed, python = object$python, status = python_status(object)
  ), class = "summary.lmmnn")
}

#' @export
print.summary.lmmnn <- function(x, digits = max(3, getOption("digits") - 3), ...) {
  cat("LMMNN fit (mode: ", x$mode, ", family: ", family_label(x$family), ")\n", sep = "")
  if (!is.null(x$formula)) cat("Formula:", deparse1(x$formula), "\n")
  cat("Network:", x$network, "\n")
  if (!is.null(x$estimation)) cat("Estimation:", x$estimation, "\n")
  cat("\n")
  cat("Scaled residuals:\n")
  r <- x$resid
  names(r) <- c("Min", "1Q", "Median", "3Q", "Max")
  print(r, digits = digits)
  cat("\nRandom effects:\n")
  print(x$varcor, digits = digits)
  if (!is.null(x$theta)) cat("Dispersion (theta):", format(x$theta, digits = digits), "\n")
  if (!is.null(x$variance_ci)) {
    cat("\nApproximate ", format(100 * x$level), "% Wald intervals (f(X) treated as known):\n",
        sep = "")
    ci <- x$variance_ci
    names(ci) <- c("Estimate", "Std.Error", "Lower", "Upper")
    print(ci, digits = digits)
    cat("\n")
  }
  if (length(x$sigma2_b_minibatch)) {
    cat("Variances from training alone: ",
        paste(names(x$sigma2_b_minibatch), format(x$sigma2_b_minibatch, digits = digits),
              collapse = ", "), "\n", sep = "")
  }
  cat("Number of obs: ", x$nobs, ", groups: ", x$groups, "\n\n", sep = "")
  cat("Training: ", x$n_epochs, " of ", x$epochs_max, " epochs", sep = "")
  if (!is.null(x$best_epoch) && x$best_epoch < x$n_epochs) {
    cat(" (weights from epoch ", x$best_epoch, ")", sep = "")
  }
  cat("; final loss ", format(x$loss, digits = digits), sep = "")
  if (!is.na(x$val_loss)) {
    cat(", val_loss ", format(x$val_loss, digits = digits), " (best ",
        format(x$best_val_loss, digits = digits), ")", sep = "")
  }
  cat("\n")
  if (length(x$converged)) {
    cat("Converged: ", paste(names(x$converged), ifelse(x$converged, "yes", "NO"),
                             sep = " ", collapse = ", "), "\n", sep = "")
  }
  cat("Seed: ", if (is.null(x$seed)) "none" else x$seed,
      "; Python lmmnn ", x$python$lmmnn, ", TensorFlow ", x$python$tensorflow, "\n", sep = "")
  if (!is.null(x$status) && !is.na(x$status)) cat("Note:", x$status, "\n")
  invisible(x)
}

#' Plot the training history of an lmmnn fit
#'
#' Plots the training (and validation) negative log-likelihood by epoch.
#'
#' @param x A fitted `"lmmnn"` object.
#' @param log Passed to [graphics::plot()], e.g. `"y"`.
#' @param ... Further graphical parameters passed to [graphics::plot()].
#' @return `x`, invisibly.
#' @export
plot.lmmnn <- function(x, log = "", ...) {
  h <- x$history
  ep <- seq_along(h$loss)
  rng <- range(c(h$loss, h$val_loss), finite = TRUE)
  graphics::plot(ep, h$loss, type = "l", ylim = rng, xlab = "Epoch",
                 ylab = "Negative log-likelihood", log = log, ...)
  if (length(h$val_loss)) {
    graphics::lines(seq_along(h$val_loss), h$val_loss, lty = 2)
    graphics::legend("topright", c("training", "validation"), lty = 1:2, bty = "n")
  }
  invisible(x)
}
