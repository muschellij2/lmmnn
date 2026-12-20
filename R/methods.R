# S3 methods -----------------------------------------------------------------

#' @importFrom nlme ranef VarCorr
#' @export
nlme::ranef

#' @export
nlme::VarCorr

# Contribution Z b_hat of the random effects, computed in R from the stored
# predicted random effects (identical to the Python estimator's
# predict_random_effects()).
re_contribution <- function(object, groups = NULL, time = NULL, coords = NULL,
                            allow.new.levels = TRUE, which = NULL) {
  mode <- object$mode
  if (mode == "spatial") {
    sp <- object$varcomp$spatial
    coords <- as.matrix(coords)
    K <- sp$sigma2 * exp(-sq_dist(coords, sp$locations) / (2 * sp$lengthscale2))
    return(as.numeric(K %*% sp$u))
  }
  n <- nrow(groups)
  out <- numeric(n)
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
           ". Use allow.new.levels = TRUE to predict them with a zero random effect.",
           call. = FALSE)
    }
    seen <- !is.na(idx)
    if (mode == "slopes") {
      B <- as.matrix(re)
      powers <- outer(as.numeric(time), 0:(ncol(B) - 1), `^`)
      contrib <- rowSums(B[idx[seen], , drop = FALSE] * powers[seen, , drop = FALSE])
    } else {
      contrib <- re[[1]][idx[seen]]
    }
    out[seen] <- out[seen] + contrib
    out[is.na(g)] <- NA
  }
  if (mode == "slopes") out[is.na(time)] <- NA
  out
}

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
#'   expected counts for Poisson models) or `"link"` (the linear predictor
#'   f(X) + Zb).
#' @param re.form Which random effects to include, as in `lme4`: `NULL`
#'   (all), `NA` or `~0` (none: the network f(X) alone), or a formula such as
#'   `~ (1 | school)` selecting some of several crossed intercepts.
#' @param allow.new.levels Logical. Levels not seen in training get a random
#'   effect of 0 when `TRUE` (the default here, unlike `lme4`); when `FALSE`
#'   they raise an error. In spatial models every location is "new"-safe:
#'   effects at new coordinates are obtained by kriging.
#' @param ... For matrix fits: `groups`, `time`, `coords` for the new rows.
#' @return A numeric vector.
#' @export
#' @examples
#' \dontrun{
#' predict(fit, newdata = d)                 # f(X) + Zb
#' predict(fit, newdata = d, re.form = NA)   # f(X)
#' }
predict.lmmnn <- function(object, newdata = NULL, type = c("response", "link"),
                          re.form = NULL, allow.new.levels = TRUE, ...) {
  type <- match.arg(type)
  which <- re_form_groups(object, re.form)
  include_re <- length(which) > 0
  if (is.null(newdata)) {
    eta <- if (include_re && setequal(which, names(object$ranef))) {
      object$linear.predictors
    } else {
      if (include_re) stop("Partial re.form needs `newdata`.", call. = FALSE)
      object$f_train
    }
    out <- if (type == "response") object$family$linkinv(eta) else eta
    return(stats::napredict(object$na.action, out))
  }
  dots <- list(...)
  parts <- new_data_parts(object, newdata, groups = dots$groups, time = dots$time,
                          coords = dots$coords, need_re = include_re)
  eta <- predict_f_scaled(object, parts$X)
  if (include_re) {
    eta <- eta + re_contribution(object, parts$groups, parts$time, parts$coords,
                                 allow.new.levels = allow.new.levels, which = which)
  }
  if (type == "response") object$family$linkinv(eta) else eta
}

#' Predicted random effects of an lmmnn model
#'
#' Predicted random effects: BLUPs for Gaussian models; conditional modes for
#' binomial and Poisson models.
#' One data frame per grouping factor with the
#' original level labels as row names (like `lme4::ranef()`): column
#' `(Intercept)` for random intercepts, plus one column per power of time
#' for random slopes. For spatial models, a single data frame `gp` with the
#' unique training locations and their effect `b`.
#'
#' @param object A fitted `"lmmnn"` object.
#' @param ... Unused.
#' @return A list of data frames, of class `"ranef.lmmnn"`.
#' @export
#' @examples
#' \dontrun{
#' ranef(fit)$school
#' }
#' @method ranef lmmnn
ranef.lmmnn <- function(object, ...) {
  object$ranef
}

#' @export
print.ranef.lmmnn <- function(x, ...) {
  print(unclass(x), ...)
  invisible(x)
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

#' @export
fitted.lmmnn <- function(object, ...) {
  stats::napredict(object$na.action, object$fitted.values)
}

#' Residuals of an lmmnn model
#'
#' @param object A fitted `"lmmnn"` object.
#' @param type `"response"` (observed minus fitted, the latter including the
#'   random effects), `"pearson"` (divided by the residual standard
#'   deviation, by \eqn{\sqrt{p(1-p)}} for binomial models, or by
#'   \eqn{\sqrt{\mu}} for Poisson models) or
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

estimation_note <- function(object) {
  refit <- !isFALSE(object$control$refit_variances)
  if (object$mode %in% c("slopes", "spatial")) {
    return("variance components are minibatch (SGD) estimates (no full-data refit)")
  }
  if (object$mode == "glmm") {
    return(paste0("Laplace approximation; random effects are conditional modes",
                  if (refit) paste0("; variance", if (length(object$varcomp$sigma2_b) > 1) "s",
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
  mb <- c(vc$sigma2_b_minibatch, Residual = vc$sigma2_e_minibatch)
  rep <- c(vc$sigma2_b, Residual = if (!is.null(vc$sigma2_e_minibatch)) vc$sigma2_e)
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
  cat("LMMNN fit (mode: ", x$mode, ", family: ", x$family$family, ")\n", sep = "")
  if (!is.null(x$formula)) cat("Formula:", deparse1(x$formula), "\n")
  cat("Network:", describe_network(x), "\n")
  est <- estimation_note(x)
  if (!is.null(est)) cat("Estimation:", est, "\n")
  cat("Random effects:\n")
  print(VarCorr(x), digits = digits)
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
#' @param ... Unused.
#' @return An object of class `"summary.lmmnn"` with the variance
#'   components, group sizes, scaled residuals, network description and
#'   training history summary.
#' @export
summary.lmmnn <- function(object, ...) {
  h <- object$history
  last <- function(v) if (length(v)) v[length(v)] else NA_real_
  structure(list(
    call = object$call, mode = object$mode, family = object$family,
    formula = object$formula, network = describe_network(object),
    estimation = estimation_note(object),
    sigma2_b_minibatch = minibatch_variances(object),
    best_epoch = object$diagnostics$best_epoch,
    converged = object$diagnostics$converged,
    varcor = VarCorr(object), nobs = object$nobs, groups = group_summary(object),
    resid = stats::quantile(residuals(object, type = "pearson"), na.rm = TRUE),
    n_epochs = object$n_epochs, epochs_max = object$control$epochs,
    loss = last(h$loss), val_loss = last(h$val_loss),
    best_val_loss = if (length(h$val_loss)) min(h$val_loss) else NA_real_,
    seed = object$seed, python = object$python, status = python_status(object)
  ), class = "summary.lmmnn")
}

#' @export
print.summary.lmmnn <- function(x, digits = max(3, getOption("digits") - 3), ...) {
  cat("LMMNN fit (mode: ", x$mode, ", family: ", x$family$family, ")\n", sep = "")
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
