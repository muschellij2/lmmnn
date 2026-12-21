# Training/solver diagnostics, validation strategies, Poisson GLMMs and the
# Python library's warnings (pylmmnn >= 44c7ccf)

small_control <- function(...) lmmnn_control(hidden_units = 8L, epochs = 15L, patience = 3L, ...)

test_that("diagnostics of a gaussian intercepts fit convert to R types", {
  skip_if_no_lmmnn()
  s <- sim_intercepts(n = 1500, q = 30, seed = 11)
  fit <- lmmnn(y ~ x1 + x2 + x3 + (1 | school), s$data, seed = 1, control = small_control())
  dg <- lmmnn_diagnostics(fit)
  expect_s3_class(dg, "lmmnn_diagnostics")
  expect_type(dg$best_epoch, "integer")
  expect_true(dg$best_epoch >= 1 && dg$best_epoch <= fit$n_epochs)

  # 1-based positions, 10% of rows, every school keeps training rows
  vi <- dg$validation_index
  expect_type(vi, "integer")
  expect_false(is.unsorted(vi))
  expect_true(all(vi >= 1 & vi <= nobs(fit)))
  expect_equal(length(vi), round(0.1 * nobs(fit)), tolerance = 0.05)
  expect_setequal(unique(s$data$school[-vi]), unique(s$data$school))
  # Python's 0-based index array round-trips
  expect_equal(vi, as.integer(reticulate::py_to_r(fit$py$validation_index_)) + 1L)

  vh <- dg$variance_history
  expect_s3_class(vh, "data.frame")
  expect_equal(names(vh), c("epoch", "Residual", "school"))
  expect_equal(vh$epoch, seq_len(fit$n_epochs))
  expect_true(all(vh$school > 0))

  # the refit is reported; SGD values kept; the gap is computed from them
  expect_named(dg$variance_gap, c("Residual", "school"), ignore.order = TRUE)
  vc <- fit$varcomp
  expect_equal(unname(dg$variance_gap["school"]),
               abs(vc$sigma2_b_minibatch[["school"]] - vc$sigma2_b[["school"]]) / vc$sigma2_b[["school"]],
               tolerance = 1e-6)
  expect_equal(unname(dg$variance_gap["Residual"]),
               abs(vc$sigma2_e_minibatch - vc$sigma2_e) / vc$sigma2_e, tolerance = 1e-6)
  # with restored weights the SGD values are those of the best epoch
  expect_equal(vc$sigma2_b_minibatch[["school"]], vh$school[dg$best_epoch], tolerance = 1e-6)

  # one gaussian factor: closed-form BLUP, recorded as converged
  expect_true(dg$converged[["refit"]])
  expect_true(all(dg$converged))
  expect_identical(dg$converged[["random_effects"]], TRUE)
  expect_equal(dg$solver_info$random_effects_method, "closed_form")
  expect_null(dg$laplace_max_step)
  expect_type(dg$solver_info, "list")

  expect_output(print(dg), "weights from epoch")
  expect_output(print(fit), "Estimation: variances re-estimated by maximum likelihood")
  expect_output(print(summary(fit)), "Variances from training alone: school .*Residual")
  expect_output(print(summary(fit)), "Converged: refit yes")
})

test_that("crossed gaussian fit records the BLUP solve's status", {
  skip_if_no_lmmnn()
  set.seed(19)
  n <- 1200
  d <- data.frame(x1 = runif(n), a = sample(15, n, TRUE), b = sample(10, n, TRUE))
  d$y <- d$x1 + rnorm(15)[d$a] + rnorm(10)[d$b] + rnorm(n)
  fit <- lmmnn(y ~ x1 + (1 | a) + (1 | b), d, seed = 1, control = small_control())
  conv <- lmmnn_diagnostics(fit)$converged
  expect_true(all(c("refit", "random_effects") %in% names(conv)))
  expect_named(lmmnn_diagnostics(fit)$variance_gap, c("Residual", "a", "b"), ignore.order = TRUE)
  expect_true(all(c("a", "b", "Residual") %in% names(lmmnn_diagnostics(fit)$variance_history)))
})

test_that("restore_best_weights = FALSE keeps the last epoch", {
  skip_if_no_lmmnn()
  s <- sim_intercepts(n = 1000, q = 20, seed = 12)
  fit <- lmmnn(y ~ x1 + (1 | school), s$data, seed = 1,
               control = small_control(restore_best_weights = FALSE))
  expect_equal(lmmnn_diagnostics(fit)$best_epoch, fit$n_epochs)
})

test_that("validation_strategy = 'whole_groups' holds out complete groups", {
  skip_if_no_lmmnn()
  s <- sim_intercepts(n = 1500, q = 30, seed = 13)
  fit <- lmmnn(y ~ x1 + x2 + x3 + (1 | school), s$data, seed = 1,
               control = small_control(validation_strategy = "whole_groups"))
  vi <- lmmnn_diagnostics(fit)$validation_index
  expect_gt(length(vi), 0)
  held <- unique(s$data$school[vi])
  expect_length(intersect(held, unique(s$data$school[-vi])), 0)
  # held-out groups still get random effects: the BLUP uses all rows
  expect_true(all(ranef(fit)$school[as.character(held), 1] != 0))
})

test_that("no validation split: empty validation index", {
  skip_if_no_lmmnn()
  s <- sim_intercepts(n = 800, q = 20, seed = 14)
  fit <- lmmnn(y ~ x1 + (1 | school), s$data, seed = 1,
               control = small_control(validation_split = 0))
  expect_identical(lmmnn_diagnostics(fit)$validation_index, integer())
})

test_that("a validation split that leaves no rows warns in R (pylmmnn >= a5b6fae)", {
  skip_if_no_lmmnn()
  # every group a singleton: 'within_groups' keeps each group's only row for training
  set.seed(15)
  d <- data.frame(x1 = runif(300), id = sprintf("i%03d", 1:300))
  d$y <- rbinom(300, 1, plogis(d$x1 - 0.5))
  expect_warning(
    fit <- lmmnn(y ~ x1 + (1 | id), d, family = binomial(), seed = 1,
                 control = small_control(validation_split = 0.1)),
    "left no validation rows"
  )
  expect_identical(lmmnn_diagnostics(fit)$validation_index, integer())
})

test_that("refit_variances = FALSE warns, in R, when SGD variances are far from the refit", {
  skip_if_no_lmmnn()
  s <- sim_intercepts(n = 1000, q = 20, seed = 15)
  expect_warning(
    fit <- lmmnn(y ~ x1 + (1 | school), s$data, seed = 1,
                 control = lmmnn_control(hidden_units = 4L, epochs = 2L, patience = NULL,
                                         refit_variances = FALSE, variance_tol = 1e-8)),
    "had not converged when training stopped")
  expect_equal(fit$varcomp$sigma2_b, fit$varcomp$sigma2_b_minibatch)
  expect_equal(fit$varcomp$sigma2_e, fit$varcomp$sigma2_e_minibatch)
  expect_null(summary(fit)$sigma2_b_minibatch)
})

test_that("lmmnn warnings are matched by class; others are not re-raised", {
  skip_if_no_lmmnn()
  reticulate::py_run_string(paste(
    "import warnings, lmmnn",
    "def _lmmnn_warn_test():",
    "    warnings.warn('from lmmnn', lmmnn.LMMNNWarning)",
    "    warnings.warn('from numpy-like code', RuntimeWarning)",
    sep = "\n"))
  main <- reticulate::import_main(convert = FALSE)
  w <- character()
  withCallingHandlers(lmmnn:::with_python_warnings(main$`_lmmnn_warn_test`()),
                      warning = function(x) { w <<- c(w, conditionMessage(x)); invokeRestart("muffleWarning") })
  expect_identical(w, "from lmmnn")
})

test_that("Python's single-level ValueError surfaces if the R check is bypassed", {
  skip_if_no_lmmnn()
  est <- lmmnn:::.lmmnn_py$LMMNN(epochs = 1L)
  np <- reticulate::import("numpy", convert = FALSE)
  expect_error(est$fit(np$zeros(c(10L, 1L)), np$zeros(10L), groups = rep("a", 10)),
               "a random effect needs at least 2")
})

test_that("Poisson GLMM: counts, log link, conditional modes, diagnostics", {
  skip_if_no_lmmnn()
  set.seed(16)
  n <- 3000; q <- 40
  d <- data.frame(x1 = runif(n, -1, 1), x2 = runif(n, -1, 1), g = factor(sample(q, n, TRUE)))
  b <- rnorm(q, sd = 0.5)
  d$y <- rpois(n, exp(0.5 + 0.5 * d$x1 - 0.3 * d$x2 + b[d$g]))
  fit <- lmmnn(y ~ x1 + x2 + (1 | g), d, family = poisson(), seed = 1,
               control = lmmnn_control(hidden_units = integer(0), epochs = 60L,
                                       learning_rate = 0.01, patience = 10L))
  expect_equal(fit$mode, "glmm")
  expect_equal(family(fit)$family, "poisson")
  vc <- as.data.frame(VarCorr(fit))
  expect_false("Residual" %in% vc$grp)
  expect_equal(vc$vcov, 0.25, tolerance = 0.6)
  expect_gt(cor(ranef(fit)$g[[1]], b), 0.9)
  p <- predict(fit, d[1:20, ])
  expect_true(all(p > 0))
  expect_equal(log(p), predict(fit, d[1:20, ], type = "link"), tolerance = 1e-6)
  # R-side prediction equals the Python estimator's (mean counts, exp link)
  parts <- lmmnn:::new_data_parts(fit, d[1:20, ])
  np <- reticulate::import("numpy", convert = FALSE)
  py <- reticulate::py_to_r(fit$py$predict(
    np$asarray(unname(parts$X), dtype = "float32"),
    groups = reticulate::r_to_py(data.frame(g = as.character(d$g[1:20])))))
  expect_equal(p, as.numeric(py), tolerance = 1e-5)

  mu <- fitted(fit)
  expect_equal(residuals(fit, type = "pearson"), (d$y - mu) / sqrt(mu))
  expect_equal(sum(residuals(fit, type = "deviance")^2),
               sum(poisson()$dev.resids(d$y, mu, rep(1, n))))
  expect_output(print(fit), "Laplace approximation")

  dg <- lmmnn_diagnostics(fit)
  expect_type(dg$laplace_max_step, "double")
  expect_true(all(c("laplace_loss", "refit", "random_effects") %in% names(dg$converged)))
  expect_named(dg$variance_gap, "g")

  if (requireNamespace("lme4", quietly = TRUE)) {
    ref <- lme4::glmer(y ~ x1 + x2 + (1 | g), d, family = poisson())
    expect_equal(vc$vcov, as.data.frame(lme4::VarCorr(ref))$vcov, tolerance = 0.2)
    expect_gt(cor(ranef(fit)$g[[1]], lme4::ranef(ref)$g[[1]]), 0.99)
  }
})

test_that("Poisson GLMM through the matrix interface", {
  skip_if_no_lmmnn()
  set.seed(17)
  n <- 1500
  x <- matrix(runif(n, -1, 1))
  g <- sample(letters[1:15], n, TRUE)
  y <- rpois(n, exp(x[, 1] + rnorm(15, sd = 0.5)[match(g, letters)]))
  fit <- lmmnn_fit(x, y, groups = g, family = poisson(), seed = 1,
                   control = lmmnn_control(hidden_units = 4L, epochs = 10L, patience = NULL))
  expect_equal(fit$mode, "glmm")
  expect_true(all(predict(fit, x[1:5, , drop = FALSE], groups = g[1:5]) > 0))
  expect_error(lmmnn_fit(x, y, groups = g, time = x[, 1], family = poisson()),
               "not supported with family = poisson")
})

test_that("slope and spatial fits say their variances are minibatch estimates", {
  skip_if_no_lmmnn()
  set.seed(18)
  n <- 800
  d <- data.frame(x1 = runif(n), s = sample(20, n, TRUE), t = runif(n),
                  lon = runif(n), lat = runif(n))
  d$y <- d$x1 + rnorm(20)[d$s] + rnorm(n)
  ctl <- lmmnn_control(hidden_units = 4L, epochs = 3L, patience = NULL)
  fs <- lmmnn(y ~ x1 + (1 + t | s), d, seed = 1, control = ctl)
  expect_output(print(fs), "minibatch \\(SGD\\) estimates")
  dg <- lmmnn_diagnostics(fs)
  expect_null(dg$variance_gap)
  expect_true(all(c("(Intercept)", "t", "rho_01", "Residual") %in% names(dg$variance_history)))
  expect_null(summary(fs)$sigma2_b_minibatch)
  d$lon <- round(d$lon, 1); d$lat <- round(d$lat, 1)
  fp <- lmmnn(y ~ x1 + gp(lon, lat), d, seed = 1, control = ctl)
  expect_output(print(fp), "no full-data refit")
  expect_identical(lmmnn_diagnostics(fs)$converged, c(random_effects = TRUE))
  expect_identical(lmmnn_diagnostics(fp)$converged, c(random_effects = TRUE))
  expect_true(all(c("sigma2", "lengthscale2") %in% names(lmmnn_diagnostics(fp)$variance_history)))
})
