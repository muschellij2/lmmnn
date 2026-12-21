# lme4-style formula parsing -------------------------------------------------

#' Spatial Gaussian-process random effect (formula term)
#'
#' Used only inside an [lmmnn()] formula, e.g. `y ~ x1 + x2 + gp(lon, lat)`,
#' to request a spatial random effect over the given coordinates with the
#' squared-exponential kernel
#' \deqn{k(s, s') = \sigma^2_b \exp(-\|s - s'\|^2 / (2 \ell^2)).}
#' Coordinates are used as given (they are not standardised), so the
#' estimated length-scale is in the units of the coordinates. Predictions at
#' new coordinates are obtained by kriging.
#'
#' @param ... Two (or more) numeric coordinate variables.
#' @return Not meant to be called; signals an error if evaluated.
#' @export
#' @examples
#' f <- y ~ x1 + gp(lon, lat)
gp <- function(...) {
  stop("gp() is only meaningful inside an lmmnn() formula.", call. = FALSE)
}

# Walk the RHS, collecting `|` and `||` terms with their operator.
collect_bars <- function(expr) {
  if (!is.call(expr)) return(list())
  op <- as.character(expr[[1]])
  if (op %in% c("|", "||")) {
    return(list(list(lhs = expr[[2]], rhs = expr[[3]], double = identical(op, "||"))))
  }
  if (op == "(") return(collect_bars(expr[[2]]))
  if (op %in% c("+", "-") ) {
    return(do.call(c, lapply(as.list(expr)[-1], collect_bars)))
  }
  list()
}

find_gp <- function(expr) {
  if (!is.call(expr)) return(list())
  if (identical(expr[[1]], as.name("gp"))) return(list(expr))
  if (as.character(expr[[1]]) %in% c("+", "(")) {
    return(do.call(c, lapply(as.list(expr)[-1], find_gp)))
  }
  list()
}

# Interpret the LHS of a bar: intercept only, or intercept + powers of time.
parse_bar_lhs <- function(lhs) {
  tt <- stats::terms(stats::as.formula(call("~", lhs)))
  labs <- attr(tt, "term.labels")
  if (attr(tt, "intercept") != 1) {
    stop("Random-effect terms must include an intercept: `(0 + x | g)` / ",
         "`(-1 + x | g)` are not supported.", call. = FALSE)
  }
  if (length(labs) == 0) return(list(type = "intercept"))
  parsed <- lapply(labs, function(l) str2lang(l))
  # poly(t, d) / poly(t, d, raw = TRUE)
  if (length(parsed) == 1 && is.call(parsed[[1]]) &&
      identical(parsed[[1]][[1]], as.name("poly"))) {
    pc <- match.call(function(x, degree = 1, ..., raw = FALSE) NULL, parsed[[1]])
    if (!is.name(pc$x)) stop("poly() in a random-effect term must be applied to a variable.", call. = FALSE)
    deg <- if (is.null(pc$degree)) 1L else as.integer(eval(pc$degree, baseenv()))
    if (is.na(deg) || deg < 1) stop("Invalid poly() degree in random-effect term.", call. = FALSE)
    return(list(type = "slopes", time = as.character(pc$x), degree = deg))
  }
  # t, or t + I(t^2) + ... + I(t^d)
  first <- parsed[[1]]
  if (!is.name(first)) {
    stop("Unsupported random-effect term `", deparse(lhs), "`: use `1 + time`, ",
         "`1 + poly(time, d)` or `1 + time + I(time^2) + ...`.", call. = FALSE)
  }
  tv <- as.character(first)
  if (length(parsed) > 1) {
    for (j in 2:length(parsed)) {
      expected <- str2lang(sprintf("I(%s^%d)", tv, j))
      if (!identical(parsed[[j]], expected)) {
        stop("Unsupported random-effect term `", deparse(lhs), "`: random slopes ",
             "must be consecutive powers of a single time variable, e.g. ",
             "`1 + ", tv, " + I(", tv, "^2)`.", call. = FALSE)
      }
    }
  }
  list(type = "slopes", time = tv, degree = length(parsed))
}

#' Parse an lmmnn formula
#'
#' Splits an `lme4`-style formula into the fixed-effect part (fed to the
#' network f(X)) and the random-effect structure, and determines the LMMNN
#' mode. Exported for transparency and testing; it does not need Python.
#'
#' * `(1 | g1) + (1 | g2)`, `(1 | a/b)`, `(1 | a:b)`: crossed random intercepts
#'   (`"intercepts"`).
#' * `(1 + t | s)`, `(1 + poly(t, 2) | s)`, `(1 + t + I(t^2) | s)`: random
#'   intercept and random coefficients on the *raw* powers \eqn{t, t^2, \ldots}
#'   (`"slopes"`). `|` estimates all correlations between the random
#'   coefficients, `||` fixes them at zero.
#' * `+ gp(lon, lat)`: spatial Gaussian-process random effect (`"spatial"`).
#' * `family = binomial()` (logit or probit link), `poisson()` or
#'   [nbinom2()] with `(1 | g)` or crossed `(1 | g1) + (1 | g2)`: binomial,
#'   Poisson or negative binomial GLMM (`"glmm"`), fitted with the Laplace
#'   approximation, as `lme4::glmer` and `glmmTMB` do.
#'
#' @param formula A two-sided formula.
#' @param family A [stats::family()] object (or function / name): `gaussian`
#'   (identity link), `binomial` (logit or probit link), `poisson` (log link)
#'   or [nbinom2()] (negative binomial, log link).
#' @return A list of class `"lmmnn_formula"` with elements `mode`, `fixed`
#'   (the fixed-effect formula, response included), `groups` (list of
#'   grouping terms, each with `name` and `expr`), `time`, `slope_degree`,
#'   `estimate_cors`, `coords` and `family`.
#' @export
#' @examples
#' parse_lmmnn_formula(y ~ x1 + x2 + (1 | school) + (1 | teacher))$mode
#' p <- parse_lmmnn_formula(y ~ x + (1 + poly(time, 2) | subject))
#' p$slope_degree
#' p$estimate_cors
#' parse_lmmnn_formula(y ~ x + gp(lon, lat))$coords
parse_lmmnn_formula <- function(formula, family = stats::gaussian()) {
  family <- check_family(family)
  formula <- stats::as.formula(formula)
  if (length(formula) != 3) stop("`formula` must have a response (left-hand side).", call. = FALSE)
  rhs <- formula[[3]]

  bars <- collect_bars(rhs)
  gps <- find_gp(rhs)
  fixed <- reformulas::nobars(formula)
  if (is.null(fixed) || length(fixed) != 3) {
    fixed <- stats::as.formula(call("~", formula[[2]], 1), env = environment(formula))
  }
  # remove gp() terms from the fixed part
  if (length(gps)) {
    tt <- stats::terms(fixed, specials = "gp", keep.order = TRUE)
    labs <- attr(tt, "term.labels")
    is_gp <- grepl("^gp\\(", labs)
    keep <- labs[!is_gp]
    int <- attr(tt, "intercept")
    fixed <- stats::reformulate(if (length(keep)) keep else "1", response = formula[[2]],
                                intercept = int == 1, env = environment(formula))
  }
  environment(fixed) <- environment(formula)

  out <- list(mode = NULL, fixed = fixed, groups = list(), time = NULL,
              slope_degree = NULL, estimate_cors = character(), coords = NULL,
              family = family, formula = formula)

  if (length(gps) > 1) stop("Only one gp() term is supported.", call. = FALSE)
  if (length(gps) == 1) {
    if (length(bars)) {
      stop("Combining a spatial gp() term with grouping random effects ",
           "(`(... | g)`) is not supported by the Python lmmnn estimator.", call. = FALSE)
    }
    if (family$family != "gaussian") {
      stop("Spatial random effects are not supported with family = ", family$family, "().",
           call. = FALSE)
    }
    cv <- as.list(gps[[1]])[-1]
    if (length(cv) < 2 || !all(vapply(cv, is.name, logical(1)))) {
      stop("gp() takes two or more coordinate variables, e.g. gp(lon, lat).", call. = FALSE)
    }
    out$mode <- "spatial"
    out$coords <- vapply(cv, as.character, character(1))
    out$gp_label <- deparse1(gps[[1]])
    return(structure(out, class = "lmmnn_formula"))
  }

  if (!length(bars)) {
    stop("The formula has no random effects: add `(1 | group)`, ",
         "`(1 + time | subject)` or `gp(x, y)`.", call. = FALSE)
  }

  lhs_info <- lapply(bars, function(b) parse_bar_lhs(b$lhs))
  is_slopes <- vapply(lhs_info, function(x) x$type == "slopes", logical(1))

  # expand nesting (a/b) via reformulas::findbars on the single-bar version
  expand_groups <- function(b) {
    fb <- reformulas::findbars(stats::as.formula(call("~", call("(", call("|", 1, b$rhs)))))
    lapply(fb, function(x) list(name = deparse1(x[[3]]), expr = x[[3]]))
  }

  if (any(is_slopes)) {
    if (length(bars) > 1) {
      stop("Random slopes are supported for a single grouping factor only ",
           "(no other random-effect terms).", call. = FALSE)
    }
    if (family$family != "gaussian") {
      stop("Random slopes are not supported with family = ", family$family, "().",
           call. = FALSE)
    }
    grp <- expand_groups(bars[[1]])
    if (length(grp) != 1) {
      stop("Random slopes need a single (non-nested) grouping factor.", call. = FALSE)
    }
    info <- lhs_info[[1]]
    d <- info$degree
    cors <- character()
    if (!bars[[1]]$double) {
      pairs <- utils::combn(0:d, 2)
      cors <- apply(pairs, 2, paste0, collapse = "")
    }
    out$mode <- "slopes"
    out$groups <- grp
    out$time <- info$time
    out$slope_degree <- d
    out$estimate_cors <- cors
    out$re_names <- slope_names(info$time, d)
    return(structure(out, class = "lmmnn_formula"))
  }

  groups <- do.call(c, lapply(bars, expand_groups))
  nms <- vapply(groups, `[[`, character(1), "name")
  if (anyDuplicated(nms)) {
    stop("Grouping factor(s) ", paste(unique(nms[duplicated(nms)]), collapse = ", "),
         " appear in more than one random-effect term.", call. = FALSE)
  }
  out$mode <- if (family$family == "gaussian") "intercepts" else "glmm"
  out$groups <- groups
  structure(out, class = "lmmnn_formula")
}

slope_names <- function(time, d) {
  c("(Intercept)", time, if (d > 1) sprintf("I(%s^%d)", time, 2:d))
}

check_family <- function(family) {
  if (is.character(family)) family <- get(family, mode = "function", envir = parent.frame(2))
  if (is.function(family)) family <- family()
  if (!inherits(family, "family")) stop("`family` must be a family object.", call. = FALSE)
  ok <- switch(family$family,
               gaussian = family$link == "identity",
               binomial = family$link %in% c("logit", "probit"),
               poisson = family$link == "log",
               nbinom2 = family$link == "log",
               FALSE)
  if (ok) {
    # glmmTMB::nbinom2() and ours: the estimated theta is filled in after fitting
    return(if (family$family == "nbinom2") nbinom2_family(NULL) else family)
  }
  if (grepl("^Negative Binomial", family$family)) {
    stop("A negative binomial with fixed theta (MASS::negative.binomial()) is not supported; ",
         "use family = nbinom2(), which estimates theta.", call. = FALSE)
  }
  stop("Only gaussian(link = 'identity'), binomial(link = 'logit' or 'probit'), ",
       "poisson(link = 'log') and nbinom2() are supported.", call. = FALSE)
}

#' @export
print.lmmnn_formula <- function(x, ...) {
  cat("lmmnn formula, mode:", x$mode, "\n")
  cat("  fixed:  ", deparse1(x$fixed), "\n")
  if (length(x$groups)) cat("  groups: ", paste(vapply(x$groups, `[[`, "", "name"), collapse = ", "), "\n")
  if (!is.null(x$time)) cat("  time:   ", x$time, " (degree ", x$slope_degree, ")\n", sep = "")
  if (length(x$estimate_cors)) cat("  cors:   ", paste(x$estimate_cors, collapse = ", "), "\n")
  if (!is.null(x$coords)) cat("  coords: ", paste(x$coords, collapse = ", "), "\n")
  invisible(x)
}
