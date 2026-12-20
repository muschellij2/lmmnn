# Fixed-effect design, grouping variables and scaling -----------------------

# Variables needed to build all parts of the model.
model_vars <- function(pf) {
  v <- all.vars(pf$fixed)
  v <- c(v, unlist(lapply(pf$groups, function(g) all.vars(g$expr))), pf$time, pf$coords)
  unique(v)
}

# Expand `.` in the fixed formula to the data columns not used elsewhere.
expand_dot <- function(pf, data) {
  if (!"." %in% all.vars(pf$fixed[[3]])) return(pf)
  if (is.null(data)) stop("`.` in the formula needs `data`.", call. = FALSE)
  used <- c(all.vars(pf$fixed[[2]]),
            unlist(lapply(pf$groups, function(g) all.vars(g$expr))), pf$coords)
  avail <- setdiff(names(data), used)
  env <- environment(pf$fixed)
  pf$fixed <- stats::formula(stats::terms(pf$fixed, data = data[, avail, drop = FALSE]))
  environment(pf$fixed) <- env
  pf
}

# Build the fixed-effect matrix: model.matrix with an intercept (so factors get
# treatment contrasts), then drop the intercept column (f(X) has its own bias).
fixed_matrix <- function(tt, mf, contrasts = NULL) {
  mm <- stats::model.matrix(tt, mf, contrasts.arg = contrasts)
  assign <- attr(mm, "assign")
  ctr <- attr(mm, "contrasts")
  keep <- assign != 0
  X <- mm[, keep, drop = FALSE]
  attr(X, "assign") <- assign[keep]
  attr(X, "contrasts") <- ctr
  X
}

# Which columns to standardise: those whose term involves numeric variables only.
numeric_columns <- function(tt, X, mf) {
  assign <- attr(X, "assign")
  fac <- attr(tt, "factors")
  if (!length(assign)) return(logical())
  vars <- rownames(fac)
  is_num <- vapply(vars, function(v) {
    val <- mf[[v]]
    is.numeric(val) && !is.logical(val)
  }, logical(1))
  term_numeric <- vapply(seq_len(ncol(fac)), function(j) all(is_num[fac[, j] > 0]), logical(1))
  term_numeric[assign]
}

make_scaling <- function(X, which) {
  center <- rep(0, ncol(X))
  scale <- rep(1, ncol(X))
  if (any(which)) {
    center[which] <- colMeans(X[, which, drop = FALSE])
    s <- apply(X[, which, drop = FALSE], 2, stats::sd)
    s[!is.finite(s) | s == 0] <- 1
    scale[which] <- s
  }
  names(center) <- names(scale) <- colnames(X)
  list(center = center, scale = scale, which = which)
}

apply_scaling <- function(X, scaling) {
  if (!ncol(X)) return(X)
  X <- sweep(X, 2, scaling$center, "-")
  sweep(X, 2, scaling$scale, "/")
}

# Grouping factor values as character (labels "a:b" for interactions).
group_values <- function(groups, data) {
  out <- lapply(groups, function(g) {
    vars <- all.vars(g$expr)
    vals <- lapply(vars, function(v) as.character(data[[v]]))
    if (length(vals) == 1) vals[[1]] else do.call(paste, c(vals, sep = ":"))
  })
  names(out) <- vapply(groups, `[[`, character(1), "name")
  as.data.frame(out, stringsAsFactors = FALSE, optional = TRUE)
}

# Level order to report random effects in (factor levels when available).
group_levels <- function(groups, data, values) {
  out <- lapply(seq_along(groups), function(k) {
    vars <- all.vars(groups[[k]]$expr)
    v <- values[[k]]
    if (length(vars) == 1 && is.factor(data[[vars]])) {
      lv <- levels(droplevels(data[[vars]]))
    } else if (length(vars) == 1 && is.numeric(data[[vars]])) {
      lv <- as.character(sort(unique(data[[vars]])))
    } else {
      lv <- sort(unique(v))
    }
    lv[lv %in% v]
  })
  names(out) <- names(values)
  out
}

# Response for the binomial family: 0/1 numeric, logical, or two-level factor.
binary_response <- function(y) {
  if (is.factor(y)) {
    if (nlevels(y) != 2) stop("A factor response for binomial() must have 2 levels.", call. = FALSE)
    return(as.numeric(y != levels(y)[1]))
  }
  if (is.logical(y)) return(as.numeric(y))
  if (is.matrix(y)) stop("cbind(successes, failures) responses are not supported.", call. = FALSE)
  y <- as.numeric(y)
  if (!all(y %in% c(0, 1))) stop("family = binomial() needs a 0/1 response.", call. = FALSE)
  y
}

# Response for count families (poisson, nbinom2): non-negative whole numbers.
count_response <- function(y, family = "poisson") {
  if (is.factor(y) || is.logical(y) || is.matrix(y) || !is.numeric(y)) {
    stop("family = ", family, "() needs a numeric count response.", call. = FALSE)
  }
  y <- as.numeric(y)
  ok <- is.na(y) | (y >= 0 & y == round(y))
  if (!all(ok)) stop("family = ", family, "() needs non-negative whole-number counts.", call. = FALSE)
  y
}
