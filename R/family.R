# Families --------------------------------------------------------------------

#' Negative binomial family (NB2) for lmmnn GLMMs
#'
#' The negative binomial distribution with mean \eqn{\mu} and variance
#' \eqn{\mu + \mu^2 / \theta}, with a log link (the "NB2" parametrisation of
#' `glmmTMB::nbinom2()` and `lme4::glmer.nb()`), for overdispersed counts. The
#' dispersion \eqn{\theta} is estimated: it is learnt with the network and then
#' re-estimated on the full training data together with the variance
#' components (see `refit_variances` in [lmmnn_control()]). `glmmTMB::nbinom2()`
#' is accepted too. `MASS::negative.binomial(theta)`, which fixes \eqn{\theta},
#' is not supported.
#'
#' @param link Only `"log"` is supported.
#' @return An object of class `"family"`. After fitting, `family(fit)` is the
#'   same family with the estimated \eqn{\theta} filled in (element `theta`), so
#'   that its `variance()` and `dev.resids()` can be evaluated.
#' @export
#' @examples
#' nbinom2()
#' \dontrun{
#' fit <- lmmnn(count ~ x1 + x2 + (1 | site), d, family = nbinom2())
#' family(fit)$theta
#' }
nbinom2 <- function(link = "log") {
  link <- if (is.character(link)) link else deparse1(substitute(link))
  if (!identical(link, "log")) stop("nbinom2() supports the log link only.", call. = FALSE)
  nbinom2_family(NULL)
}

nbinom2_family <- function(theta = NULL) {
  lk <- stats::make.link("log")
  need_theta <- function() {
    if (is.null(theta)) stop("theta is estimated when the model is fitted.", call. = FALSE)
  }
  structure(list(
    family = "nbinom2", link = "log",
    linkfun = lk$linkfun, linkinv = lk$linkinv, mu.eta = lk$mu.eta, valideta = lk$valideta,
    variance = function(mu) { need_theta(); mu + mu^2 / theta },
    dev.resids = function(y, mu, wt) {
      need_theta()
      2 * wt * (y * log(pmax(1, y) / mu) - (y + theta) * log((y + theta) / (mu + theta)))
    },
    aic = function(...) NA_real_,
    validmu = function(mu) all(is.finite(mu)) && all(mu > 0),
    theta = theta
  ), class = "family")
}

# The family argument of the Python estimator (ignored outside 'glmm' mode).
py_family <- function(family) {
  switch(family$family,
         binomial = if (family$link == "probit") "binomial_probit" else "binomial",
         poisson = "poisson",
         nbinom2 = "negbin",
         "binomial")
}

# Latent-scale residual variance for ICCs: NULL when the residual variance is
# estimated (gaussian), NA when no ICC is defined (counts).
latent_residual_variance <- function(family) {
  switch(family$family,
         gaussian = NULL,
         binomial = if (family$link == "probit") 1 else pi^2 / 3,
         NA_real_)
}

# Mean of g^-1(eta + u), u ~ N(0, var), elementwise: the population mean for
# rows whose random effects are unknown (levels unseen in training). As the
# Python library's glmm_marginal_mean().
glmm_marginal_mean <- function(eta, var, family) {
  var[is.na(var)] <- 0
  if (family$family %in% c("poisson", "nbinom2")) return(exp(eta + var / 2))
  if (family$link == "probit") return(stats::pnorm(eta / sqrt(1 + var)))
  out <- stats::plogis(eta)
  pos <- which(var > 0 & !is.na(eta))
  if (length(pos)) {
    gh <- gauss_hermite(30L)
    nodes <- eta[pos] + outer(sqrt(2 * var[pos]), gh$x)
    out[pos] <- as.numeric(stats::plogis(nodes) %*% gh$w) / sqrt(pi)
  }
  out
}

# Gauss-Hermite nodes and weights (weight function exp(-x^2)), by the
# Golub-Welsch eigenvalue method.
gauss_hermite <- function(n) {
  i <- seq_len(n - 1)
  J <- matrix(0, n, n)
  J[cbind(i, i + 1)] <- J[cbind(i + 1, i)] <- sqrt(i / 2)
  e <- eigen(J, symmetric = TRUE)
  list(x = e$values, w = sqrt(pi) * e$vectors[1, ]^2)
}
