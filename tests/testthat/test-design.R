# Design matrix and scaling: no Python needed

test_that("model matrix drops the intercept and keeps treatment contrasts", {
  d <- data.frame(y = 1:6, x = c(1, 4, 2, 8, 5, 7), f = factor(c("a", "b", "c", "a", "b", "c")))
  mf <- model.frame(y ~ x + f, d)
  X <- lmmnn:::fixed_matrix(terms(mf), mf)
  expect_equal(colnames(X), c("x", "fb", "fc"))
  num <- lmmnn:::numeric_columns(terms(mf), X, mf)
  expect_equal(num, c(TRUE, FALSE, FALSE))
  s <- lmmnn:::make_scaling(X, num)
  Xs <- lmmnn:::apply_scaling(X, s)
  expect_equal(mean(Xs[, "x"]), 0)
  expect_equal(sd(Xs[, "x"]), 1)
  expect_equal(unname(Xs[, "fb"]), unname(X[, "fb"]))
})

test_that("zero-variance columns are not divided by zero", {
  X <- cbind(a = rep(3, 5), b = 1:5)
  s <- lmmnn:::make_scaling(X, c(TRUE, TRUE))
  expect_equal(unname(s$scale[1]), 1)
  expect_true(all(is.finite(lmmnn:::apply_scaling(X, s))))
})

test_that("grouping values are character, interactions labelled a:b", {
  d <- data.frame(a = factor(c("x", "y")), b = c(10, 2))
  g <- lmmnn:::group_values(list(list(name = "a", expr = quote(a)),
                                 list(name = "b:a", expr = quote(b:a))), d)
  expect_type(g$a, "character")
  expect_equal(g[["b:a"]], c("10:x", "2:y"))
  lv <- lmmnn:::group_levels(list(list(name = "b", expr = quote(b))), d, list(b = c("10", "2")))
  expect_equal(lv$b, c("2", "10"))   # numeric order, not lexicographic
})

test_that("binary responses", {
  expect_equal(lmmnn:::binary_response(factor(c("no", "yes", "no"))), c(0, 1, 0))
  expect_equal(lmmnn:::binary_response(c(TRUE, FALSE)), c(1, 0))
  expect_error(lmmnn:::binary_response(c(0, 2)), "0/1")
})

test_that("control coerces integers for Keras", {
  ctl <- lmmnn_control(hidden_units = c(10, 5), epochs = 3, batch_size = 64)
  expect_type(ctl$hidden_units, "integer")
  expect_type(ctl$epochs, "integer")
  expect_type(ctl$batch_size, "integer")
  expect_null(lmmnn_control(patience = NULL)$patience)
  expect_equal(lmmnn_control(hidden_units = integer(0))$hidden_units, integer(0))
})

test_that("count responses", {
  expect_equal(lmmnn:::count_response(c(0L, 3L, 1L)), c(0, 3, 1))
  expect_error(lmmnn:::count_response(c(0, 1.5)), "non-negative whole-number")
  expect_error(lmmnn:::count_response(c(0, -1)), "non-negative whole-number")
  expect_error(lmmnn:::count_response(factor(c("a", "b"))), "numeric count")
  expect_error(lmmnn:::count_response(c(0, 1.5), "nbinom2"), "nbinom2\\(\\) needs non-negative")
  expect_error(lmmnn_fit(matrix(1:4), c(0, 1.5, 2, 1), groups = c(1, 1, 2, 2), family = poisson()),
               "whole-number")
})

test_that("control: validation strategy, restored weights, variance tolerance", {
  ctl <- lmmnn_control()
  expect_equal(ctl$validation_strategy, "within_groups")
  expect_true(ctl$restore_best_weights)
  expect_equal(ctl$variance_tol, 0.2)
  expect_equal(lmmnn_control(validation_strategy = "whole")$validation_strategy, "whole_groups")
  expect_error(lmmnn_control(validation_strategy = "last_rows"), "should be one of")
  expect_false(lmmnn_control(restore_best_weights = FALSE)$restore_best_weights)
  expect_error(lmmnn_control(variance_tol = 0))
  # control objects from before these settings existed still give the defaults
  expect_equal(lmmnn:::control_value(list(), "validation_strategy", "within_groups"), "within_groups")
})

test_that("lmmnn_available() does not start Python by default", {
  withr::local_envvar(LMMNN_TEST_PYTHON = "false")
  if (!reticulate::py_available(initialize = FALSE)) {
    expect_false(lmmnn_available())
    expect_false(reticulate::py_available(initialize = FALSE))
  } else {
    expect_type(lmmnn_available(), "logical")
  }
})

test_that("a grouping factor with a single level is an error (as in lme4)", {
  d <- data.frame(y = rep(0:1, 10), x = seq_len(20), g = rep(1:2, 10), one = "k")
  expect_error(lmmnn(y ~ x + (1 | g) + (1 | one), d, family = binomial()),
               "one must have more than one level")
  expect_error(lmmnn(y ~ x + (1 | one), d), "one must have more than one level")
  expect_error(lmmnn_fit(matrix(d$x), d$y, groups = d$one), "more than one level")
})

test_that("matrix newdata columns are matched to the training columns by name", {
  X <- cbind(b = c(1, 2), a = c(10, 20))
  out <- match_feature_columns(X, c("a", "b"), named = TRUE)
  expect_equal(colnames(out), c("a", "b"))
  expect_equal(out[, "a"], c(10, 20))
  # unnamed newdata (given default names) is used by position
  U <- as_feature_matrix(matrix(1:4, 2))
  expect_identical(match_feature_columns(U, c("a", "b"), named = FALSE), U)
  # training without names: any names are used by position
  expect_identical(match_feature_columns(X, c("x1", "x2"), named = TRUE), X)
  expect_error(match_feature_columns(cbind(a = 1, c = 2), c("a", "b"), named = TRUE),
               "lacks column\\(s\\) b")
  expect_error(match_feature_columns(X, c("a", "b", "c"), named = TRUE), "gives 2 fixed-effect columns")
})

test_that("slope_degree must be a whole number >= 1 in lmmnn_fit()", {
  x <- matrix(rnorm(20)); y <- rnorm(20); g <- rep(1:4, 5); t <- rep(1:5, 4)
  for (sd in list(0, -1, 1.5, NA, c(1, 2), "a")) {
    expect_error(lmmnn_fit(x, y, groups = g, time = t, slope_degree = sd), "whole number >= 1")
  }
})

test_that("gaussian models need fewer levels than observations (as in lme4)", {
  d <- data.frame(y = rnorm(20), x = rnorm(20), id = 1:20, g = rep(1:2, 10))
  expect_error(lmmnn(y ~ x + (1 | id), d), "id must have fewer levels than observations")
  expect_error(lmmnn(y ~ x + (1 | g) + (1 | id), d), "id must have fewer levels")
  expect_error(lmmnn_fit(matrix(d$x), d$y, groups = d$id), "fewer levels than observations")
})

test_that("glmm estimation note describes the Laplace fit and the refit", {
  obj <- list(mode = "glmm", control = list(refit_variances = TRUE),
              varcomp = list(sigma2_b = c(g = 1)))
  expect_equal(estimation_note(obj), paste0("Laplace approximation; random effects are ",
    "conditional modes; variance re-estimated on the full training data with f(X) fixed"))
  obj$varcomp$sigma2_b <- c(a = 1, b = 1)
  expect_match(estimation_note(obj), "; variances re-estimated")
  obj$control$refit_variances <- FALSE
  expect_equal(estimation_note(obj), "Laplace approximation; random effects are conditional modes")
  expect_null(estimation_note(list(mode = "intercepts")))
  obj <- list(mode = "intercepts", control = list(refit_variances = TRUE),
              varcomp = list(sigma2_b = c(g = 1), sigma2_e = 1, sigma2_e_minibatch = 1.2))
  expect_match(estimation_note(obj), "re-estimated by maximum likelihood")
  obj$control$refit_variances <- FALSE
  expect_null(estimation_note(obj))
  expect_match(estimation_note(list(mode = "slopes")), "minibatch \\(SGD\\) estimates")
  expect_match(estimation_note(list(mode = "spatial")), "no full-data refit")
})

test_that("minibatch variances are shown only when they differ from the reported ones", {
  vc <- list(sigma2_b = c(g = 1), sigma2_e = 1, sigma2_b_minibatch = c(g = 1.4),
             sigma2_e_minibatch = 1.1)
  expect_equal(lmmnn:::minibatch_variances(list(varcomp = vc)), c(g = 1.4, Residual = 1.1))
  vc$sigma2_b_minibatch <- c(g = 1); vc$sigma2_e_minibatch <- 1
  expect_null(lmmnn:::minibatch_variances(list(varcomp = vc)))
  # glmm: no residual
  expect_equal(lmmnn:::minibatch_variances(list(varcomp = list(sigma2_b = c(g = 1),
                                                                sigma2_b_minibatch = c(g = 2)))),
               c(g = 2))
})

test_that("VarCorr print lays out three or more correlations", {
  tab <- data.frame(grp = c("s", "s", "s", "s", "s", "s", "Residual"),
                    var1 = c("(Intercept)", "t", "I(t^2)", "(Intercept)", "(Intercept)", "t", NA),
                    var2 = c(NA, NA, NA, "t", "I(t^2)", "I(t^2)", NA),
                    vcov = c(1, 0.5, 0.3, 0.1, 0.1, -0.1, 0.25),
                    sdcor = c(1, sqrt(0.5), sqrt(0.3), 0.08, 0.10, -0.17, 0.5))
  corr <- matrix(c(1, 0.08, 0.10, 0.08, 1, -0.17, 0.10, -0.17, 1), 3)
  attr(corr, "fixed_zero") <- matrix(FALSE, 3, 3)
  x <- structure(list(table = tab, corr = corr, mode = "slopes"), class = "VarCorr.lmmnn")
  out <- capture.output(print(x))
  expect_match(out[1], "Corr\\s*$")
  expect_false(any(grepl("c\\(", out)))
  expect_match(out[4], "0.10\\s+-0.17")
})

test_that("convergence problems are listed by name; none recorded is not a problem", {
  conv <- function(x) lmmnn:::convergence_problems(list(diagnostics = list(converged = x)))
  expect_identical(conv(NULL), character())
  expect_identical(conv(c(refit = TRUE, random_effects = TRUE)), character())
  expect_identical(conv(c(refit = FALSE, random_effects = TRUE)), "refit")
  expect_identical(lmmnn:::convergence_problems(list()), character())
})

test_that("nbinom2 family: variance and deviance residuals as MASS::negative.binomial", {
  fam <- lmmnn:::nbinom2_family(2.5)
  mu <- c(0.5, 2, 7); y <- c(0, 3, 4)
  expect_equal(fam$variance(mu), mu + mu^2 / 2.5)
  expect_equal(fam$linkinv(fam$linkfun(mu)), mu)
  skip_if_not_installed("MASS")
  mf <- MASS::negative.binomial(2.5)
  expect_equal(fam$dev.resids(y, mu, rep(1, 3)), mf$dev.resids(y, mu, rep(1, 3)))
})

test_that("population means for unseen groups match numerical integration", {
  eta <- c(-1.5, 0.2, 2); v <- c(0.3, 1.7, 4)
  integ <- function(g) mapply(function(e, s) {
    stats::integrate(function(u) g(e + u) * dnorm(u, sd = sqrt(s)), -30, 30, rel.tol = 1e-10)$value
  }, eta, v)
  expect_equal(lmmnn:::glmm_marginal_mean(eta, v, binomial()), integ(plogis), tolerance = 1e-6)
  expect_equal(lmmnn:::glmm_marginal_mean(eta, v, binomial("probit")), integ(pnorm), tolerance = 1e-8)
  expect_equal(lmmnn:::glmm_marginal_mean(eta, v, poisson()), integ(exp), tolerance = 1e-8)
  expect_equal(lmmnn:::glmm_marginal_mean(eta, v, lmmnn:::nbinom2_family(3)), exp(eta + v / 2))
  # no unseen factor: the inverse link
  expect_equal(lmmnn:::glmm_marginal_mean(eta, c(0, 0, 0), binomial()), plogis(eta))
  gh <- lmmnn:::gauss_hermite(30)
  expect_equal(sum(gh$w), sqrt(pi))
  expect_equal(sum(gh$w * gh$x^2), sqrt(pi) / 2)
})

test_that("Wald intervals: log scale for variances, logit-scale delta method for ICCs", {
  V <- matrix(c(0.004, 0.001, 0.001, 0.08), 2, dimnames = list(c("Residual", "g"), c("Residual", "g")))
  obj <- list(family = gaussian(), mode = "intercepts",
              varcomp = list(sigma2_e = 1, sigma2_b = c(g = 0.5), log_vcov = V))
  tab <- lmmnn:::variance_ci_table(obj, 0.95)
  z <- qnorm(0.975)
  expect_equal(rownames(tab), c("Residual", "g", "ICC:g"))
  expect_equal(tab["g", "std_error"], 0.5 * sqrt(0.08))
  expect_equal(tab["g", "upper"], 0.5 * exp(z * sqrt(0.08)))
  icc <- 0.5 / 1.5
  grad <- c(-1 / 1, 1)  # d logit(ICC) / d(log s2e, log s2b): -s2e / s2e, 1
  se <- sqrt(drop(grad %*% V %*% grad))
  expect_equal(tab["ICC:g", "estimate"], icc)
  expect_equal(tab["ICC:g", "lower"], plogis(qlogis(icc) - z * se))
  expect_equal(tab["ICC:g", "std_error"], icc * (1 - icc) * se)
  ci <- confint(structure(obj, class = "lmmnn"), "g", level = 0.9)
  expect_equal(dimnames(ci), list("g", c("5 %", "95 %")))
  # binomial: latent residual variance pi^2 / 3; count families: no ICC
  obj <- list(family = binomial(), mode = "glmm",
              varcomp = list(sigma2_b = c(g = 2), log_vcov = matrix(0.05, 1, 1, dimnames = list("g", "g"))))
  expect_equal(lmmnn:::variance_ci_table(obj)["ICC:g", "estimate"], 2 / (2 + pi^2 / 3))
  obj$family <- binomial("probit")
  expect_equal(lmmnn:::variance_ci_table(obj)["ICC:g", "estimate"], 2 / 3)
  obj$family <- poisson()
  expect_equal(rownames(lmmnn:::variance_ci_table(obj)), "g")
  # a variance at its bound: NaN covariance, no interval
  obj$varcomp$log_vcov[] <- NaN
  expect_true(is.na(lmmnn:::variance_ci_table(obj)["g", "upper"]))
  # no covariance: informative errors
  expect_error(confint(structure(list(mode = "slopes", varcomp = list()), class = "lmmnn")),
               "random-slope and spatial")
  expect_error(confint(structure(list(mode = "glmm", control = list(refit_variances = FALSE),
                                      varcomp = list()), class = "lmmnn")),
               "refit_variances = TRUE")
})

test_that("family label shows non-canonical links", {
  expect_equal(lmmnn:::family_label(binomial()), "binomial")
  expect_equal(lmmnn:::family_label(binomial("probit")), "binomial (probit link)")
  expect_equal(lmmnn:::family_label(nbinom2()), "nbinom2")
})
