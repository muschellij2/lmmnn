# Wald intervals for variance components (pylmmnn #20), posterior variances
# and population means for new groups (#21), probit and negative binomial
# GLMMs (#22). R computes these from values stored at fit time; the tests
# check them against the Python estimator.

inf_control <- function(...) lmmnn_control(hidden_units = 8L, epochs = 20L, patience = 3L, ...)

sim_glmm <- function(n = 1500, q = 30, h = 8, seed = 1) {
  set.seed(seed)
  d <- data.frame(x1 = runif(n, -1, 1), x2 = runif(n, -1, 1),
                  g = factor(sample(sprintf("g%02d", seq_len(q)), n, TRUE)),
                  h = factor(sample(sprintf("h%d", seq_len(h)), n, TRUE)))
  b <- rnorm(q, sd = 0.6); bh <- rnorm(h, sd = 0.4)
  eta <- 0.3 + d$x1 - d$x2^2 + b[d$g] + bh[d$h]
  d$y_gauss <- eta + rnorm(n)
  d$y_bin <- rbinom(n, 1, pnorm(eta))
  d$y_nb <- rnbinom(n, mu = exp(eta), size = 2)
  d
}

# rows with: both levels seen; g unseen; h unseen; both unseen
new_rows <- function(d) {
  nd <- d[1:4, c("x1", "x2", "g", "h")]
  nd$g <- as.character(nd$g); nd$h <- as.character(nd$h)
  nd$g[c(2, 4)] <- "g_new"; nd$h[3:4] <- "h_new"
  nd
}

# Python's predict() on the same rows (response scale, and SD of Zb)
py_predict <- function(fit, nd, new_groups = "marginal") {
  X <- lmmnn:::apply_scaling(as.matrix(nd[fit$x_colnames]), fit$scaling)
  out <- reticulate::py_to_r(fit$py$predict(
    lmmnn:::keras_features(X), groups = reticulate::r_to_py(nd[c("g", "h")]),
    new_groups = new_groups, return_std = TRUE))
  list(fit = as.numeric(out[[1]]) + fit$y_center, sd = as.numeric(out[[2]]))
}

# Python's variance_summary() with R's row names
py_variance_summary <- function(fit, level) {
  vs <- reticulate::py_to_r(fit$py$variance_summary(level = level))
  nms <- rownames(vs)
  nms[nms == "residual"] <- "Residual"
  rownames(vs) <- sub("^icc:", "ICC:", nms)
  vs
}

fit_family <- function(y, family) {
  cached(paste0("inf_", y, "_", lmmnn:::family_label(family)), {
    d <- sim_glmm()
    lmmnn(stats::reformulate(c("x1", "x2", "(1 | g)", "(1 | h)"), y), d,
          family = family, seed = 1, control = inf_control())
  })
}

test_that("gaussian: Wald intervals, posterior variances and se.fit match Python", {
  skip_if_no_lmmnn()
  d <- sim_glmm()
  fit <- fit_family("y_gauss", gaussian())

  tab <- summary(fit, level = 0.9)$variance_ci
  expect_equal(rownames(tab), c("Residual", "g", "h", "ICC:g", "ICC:h"))
  expect_equal(as.matrix(tab), as.matrix(py_variance_summary(fit, 0.9)[rownames(tab), ]),
               tolerance = 1e-10, ignore_attr = TRUE)
  ci <- confint(fit)
  expect_equal(colnames(ci), c("2.5 %", "97.5 %"))
  expect_true(all(ci[, 1] < tab$estimate & tab$estimate < ci[, 2]))
  expect_output(print(summary(fit)), "Approximate 95% Wald intervals \\(f\\(X\\) treated as known\\)")
  expect_output(print(summary(fit)), "ICC:g")

  # posterior variances: Python's, in level order, attached as lme4's postVar
  re <- ranef(fit, condVar = TRUE)
  pv <- reticulate::py_to_r(fit$py$random_effects_var_)
  expect_equal(as.numeric(attr(re$g, "postVar")), as.numeric(pv$g[rownames(re$g)]))
  expect_equal(dim(attr(re$h, "postVar")), c(1L, 1L, 8L))
  df <- as.data.frame(re)
  expect_named(df, c("grpvar", "term", "grp", "condval", "condsd"))
  expect_equal(nrow(df), 38)
  expect_null(attr(ranef(fit)$g, "postVar"))

  nd <- new_rows(d)
  py <- py_predict(fit, nd)
  expect_equal(predict(fit, nd), py$fit, tolerance = 1e-6)
  se <- predict(fit, nd, type = "link", se.fit = TRUE)
  expect_equal(se$se.fit, py$sd, tolerance = 1e-10)
  # an unseen level adds its prior variance
  vc <- fit$varcomp$sigma2_b
  rv <- fit$ranef_var
  expect_equal(se$se.fit[4]^2, vc[["g"]] + vc[["h"]])
  expect_equal(se$se.fit[2]^2, vc[["g"]] + rv$h[[nd$h[2]]])
  # gaussian: new.groups changes nothing
  expect_equal(predict(fit, nd, new.groups = "zero"), predict(fit, nd))
  # training rows
  tr <- predict(fit, type = "link", se.fit = TRUE)
  expect_equal(tr$fit, fit$linear.predictors)
  expect_equal(tr$se.fit^2, unname(rv$g[as.character(d$g)] + rv$h[as.character(d$h)]))

  expect_error(predict(fit, nd, se.fit = TRUE), "use type = \"link\"")
  expect_error(predict(fit, nd, type = "link", re.form = NA, se.fit = TRUE), "needs the random effects")
})

test_that("gaussian, one factor: posterior variance is 1 / (n_j / s2e + 1 / s2b)", {
  skip_if_no_lmmnn()
  d <- sim_glmm()
  fit <- cached("inf_gauss_one", lmmnn(y_gauss ~ x1 + x2 + (1 | g), d, seed = 1,
                                       control = inf_control()))
  nj <- table(d$g)[rownames(fit$ranef$g)]
  s2e <- fit$varcomp$sigma2_e; s2b <- fit$varcomp$sigma2_b[["g"]]
  expect_equal(fit$ranef_var$g, unname(1 / (as.numeric(nj) / s2e + 1 / s2b)),
               tolerance = 1e-8, ignore_attr = TRUE)
})

test_that("logistic GLMM: population means for new groups match Python", {
  skip_if_no_lmmnn()
  d <- sim_glmm()
  fit <- fit_family("y_bin", binomial())
  nd <- new_rows(d)
  for (ng in c("marginal", "zero")) {
    expect_equal(predict(fit, nd, new.groups = ng), py_predict(fit, nd, ng)$fit, tolerance = 1e-6)
  }
  zero <- predict(fit, nd, new.groups = "zero")
  marg <- predict(fit, nd)
  expect_equal(marg[1], zero[1])  # all levels seen
  # unseen levels pull the population mean toward 0.5
  expect_true(all(abs(marg[2:4] - 0.5) < abs(zero[2:4] - 0.5)))
  expect_equal(predict(fit, nd, type = "link"), qlogis(zero), tolerance = 1e-6)
  tab <- summary(fit)$variance_ci
  expect_equal(as.matrix(tab), as.matrix(py_variance_summary(fit, 0.95)[rownames(tab), ]),
               tolerance = 1e-10, ignore_attr = TRUE)
  expect_equal(tab["ICC:g", "estimate"],
               fit$varcomp$sigma2_b[["g"]] / (sum(fit$varcomp$sigma2_b) + pi^2 / 3))
})

test_that("probit GLMM: fit, latent-scale ICC, predictions", {
  skip_if_no_lmmnn()
  d <- sim_glmm()
  fit <- fit_family("y_bin", binomial("probit"))
  expect_equal(fit$family$link, "probit")
  expect_equal(reticulate::py_to_r(fit$py$family), "binomial_probit")
  expect_output(print(fit), "family: binomial \\(probit link\\)")
  expect_equal(fitted(fit), pnorm(fit$linear.predictors))
  nd <- new_rows(d)
  expect_equal(predict(fit, nd), py_predict(fit, nd)$fit, tolerance = 1e-6)
  eta <- predict(fit, nd, type = "link")
  expect_equal(predict(fit, nd)[4], pnorm(eta[4] / sqrt(1 + sum(fit$varcomp$sigma2_b))))
  tab <- summary(fit)$variance_ci
  expect_equal(as.matrix(tab), as.matrix(py_variance_summary(fit, 0.95)[rownames(tab), ]),
               tolerance = 1e-10, ignore_attr = TRUE)
  expect_equal(tab["ICC:h", "estimate"],
               fit$varcomp$sigma2_b[["h"]] / (sum(fit$varcomp$sigma2_b) + 1))
  r <- residuals(fit, type = "deviance")
  expect_equal(sum(r^2), sum(binomial("probit")$dev.resids(fit$y, fitted(fit), 1)))
})

test_that("negative binomial GLMM: theta, intervals, residuals, predictions, saving", {
  skip_if_no_lmmnn()
  d <- sim_glmm()
  fit <- fit_family("y_nb", nbinom2())
  th <- fit$varcomp$theta
  expect_true(is.numeric(th) && th > 0)
  expect_equal(family(fit)$theta, th)
  expect_equal(reticulate::py_to_r(fit$py$theta_), th)
  expect_equal(fit$varcomp$theta_minibatch, reticulate::py_to_r(fit$py$theta_minibatch_))
  expect_output(print(fit), "Dispersion \\(theta\\):")
  expect_output(print(fit), "variances and theta re-estimated")
  expect_true("theta" %in% names(lmmnn_diagnostics(fit)$variance_gap))
  expect_true("theta" %in% names(lmmnn_diagnostics(fit)$variance_history))
  expect_true("theta" %in% names(summary(fit)$sigma2_b_minibatch))

  tab <- summary(fit)$variance_ci
  expect_equal(rownames(tab), c("g", "h", "theta"))  # no ICC for counts
  expect_equal(as.matrix(tab), as.matrix(py_variance_summary(fit, 0.95)[rownames(tab), ]),
               tolerance = 1e-10, ignore_attr = TRUE)

  mu <- fitted(fit)
  expect_equal(residuals(fit, type = "pearson"), (fit$y - mu) / sqrt(mu + mu^2 / th))
  skip_if_not_installed("MASS")
  expect_equal(residuals(fit, type = "deviance")^2,
               MASS::negative.binomial(th)$dev.resids(fit$y, mu, 1))

  nd <- new_rows(d)
  py <- py_predict(fit, nd)
  expect_equal(predict(fit, nd), py$fit, tolerance = 1e-6)
  eta <- predict(fit, nd, type = "link")
  expect_equal(predict(fit, nd)[4], exp(eta[4] + sum(fit$varcomp$sigma2_b) / 2))
  expect_equal(predict(fit, nd, new.groups = "zero"), exp(eta))
  expect_equal(predict(fit, nd, type = "link", se.fit = TRUE)$se.fit, py$sd, tolerance = 1e-10)

  # everything new lives in R: a saved and re-loaded fit gives the same answers
  f <- tempfile(fileext = ".rds")
  on.exit(unlink(f), add = TRUE)
  saveRDS(fit, f)
  fit2 <- readRDS(f)
  expect_equal(predict(fit2, nd), predict(fit, nd), tolerance = 1e-6)
  expect_equal(predict(fit2, nd, type = "link", se.fit = TRUE)$se.fit,
               predict(fit, nd, type = "link", se.fit = TRUE)$se.fit)
  expect_equal(confint(fit2), confint(fit))
  expect_equal(family(fit2)$variance(2), 2 + 4 / th)
})

test_that("negative binomial through the matrix interface", {
  skip_if_no_lmmnn()
  d <- sim_glmm()
  fit <- lmmnn_fit(as.matrix(d[c("x1", "x2")]), d$y_nb, groups = d$g, family = nbinom2(),
                   seed = 1, control = inf_control())
  expect_equal(fit$mode, "glmm")
  expect_true(fit$varcomp$theta > 0)
  expect_equal(predict(fit, as.matrix(d[1:3, c("x1", "x2")]), groups = d$g[1:3]),
               fitted(fit)[1:3], tolerance = 1e-6)
  expect_error(lmmnn_fit(as.matrix(d["x1"]), d$y_nb + 0.5, groups = d$g, family = nbinom2()),
               "nbinom2\\(\\) needs non-negative whole-number counts")
})

test_that("fits without the new values (older library) fail informatively", {
  skip_if_no_lmmnn()
  d <- sim_glmm()
  fit <- fit_family("y_bin", binomial())
  fit$ranef_var <- NULL; fit$re_sd_train <- NULL
  fit$varcomp$log_vcov <- NULL
  expect_error(ranef(fit, condVar = TRUE), "not available for this fit")
  expect_error(predict(fit, d[1:2, ], type = "link", se.fit = TRUE), "not available for this fit")
  expect_error(confint(fit), "older Python lmmnn library")
  expect_null(summary(fit)$variance_ci)
  expect_output(print(summary(fit)), "Random effects")
})

test_that("no refit, slopes and spatial: no intervals or posterior variances", {
  skip_if_no_lmmnn()
  d <- sim_glmm()
  fit <- cached("inf_bin_norefit", suppressWarnings(
    lmmnn(y_bin ~ x1 + x2 + (1 | g), d, family = binomial(), seed = 1,
          control = inf_control(refit_variances = FALSE))))
  expect_null(fit$varcomp$log_vcov)
  expect_error(confint(fit), "refit_variances = TRUE")
  # the posterior variances do not need the refit
  expect_length(fit$ranef_var$g, 30)

  set.seed(2)
  ds <- data.frame(x1 = runif(600), s = factor(rep(1:30, each = 20)), t = rep(0:19, 30) / 19)
  ds$y <- ds$x1 + rnorm(30)[ds$s] + rnorm(30, sd = 0.5)[ds$s] * ds$t + rnorm(600)
  fs <- lmmnn(y ~ x1 + (1 + t | s), ds, seed = 1, control = inf_control())
  expect_null(fs$ranef_var)
  expect_error(confint(fs), "random-slope and spatial")
  expect_error(ranef(fs, condVar = TRUE), "random-intercept models only")
  expect_error(predict(fs, ds[1:2, ], type = "link", se.fit = TRUE), "random-intercept models only")
})
