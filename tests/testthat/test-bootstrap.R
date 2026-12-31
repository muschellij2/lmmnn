# Retraining-bootstrap wrappers (pylmmnn >= 136fddf). B is tiny: these check
# structure, not coverage.

boot_control <- function(...) lmmnn_control(hidden_units = 8L, epochs = 10L, patience = 3L, ...)

boot_data <- function(n = 300, q = 15, seed = 3) {
  set.seed(seed)
  d <- data.frame(x1 = runif(n, -1, 1), x2 = runif(n, -1, 1),
                  g = factor(sample(sprintf("g%02d", seq_len(q)), n, TRUE)))
  b <- rnorm(q, sd = 0.8)
  d$y <- d$x1 + d$x2^2 + b[d$g] + rnorm(n)
  d$yb <- rbinom(n, 1, plogis(d$x1 + b[d$g]))
  d
}

boot_fit <- function() {
  cached("boot_gauss", lmmnn(y ~ x1 + x2 + (1 | g), boot_data(), seed = 1, control = boot_control()))
}

test_that("bootstrap_variances returns the Python table with sane intervals", {
  skip_if_no_lmmnn()
  fit <- boot_fit()
  bt <- bootstrap_variances(fit, B = 5, seed = 1)
  expect_s3_class(bt, "lmmnn_bootstrap")
  expect_identical(rownames(bt), c("Residual", "g", "ICC:g"))
  expect_true(all(c("estimate", "lower", "upper", "n_boot", "n_at_bound", "boundary",
                    "basic_lower", "normal_lower", "percentile_lower",
                    "normal_fb_lower", "normal_fb_upper") %in% names(bt)))
  expect_equal(bt$lower, bt$normal_fb_lower)
  expect_equal(bt$upper, bt$normal_fb_upper)
  ok <- !is.na(bt$lower) & !is.na(bt$upper)
  expect_true(any(ok))
  expect_true(all(bt$lower[ok] <= bt$estimate[ok] & bt$estimate[ok] <= bt$upper[ok]))
  expect_equal(bt$estimate, summary(fit)$variance_ci$estimate)
  expect_equal(nrow(attr(bt, "draws")), 5)
  expect_equal(attr(bt, "info")$B, 5)
  expect_true(inherits(attr(bt, "py_result"), "python.builtin.object"))
  expect_output(print(bt), "retrained B times")

  # same seed, same result
  bt2 <- bootstrap_variances(fit, B = 5, seed = 1)
  expect_identical(as.data.frame(bt), as.data.frame(bt2))
  expect_identical(attr(bt, "draws"), attr(bt2, "draws"))
})

test_that("confint(method = 'boot') returns the bootstrap lower/upper", {
  skip_if_no_lmmnn()
  fit <- boot_fit()
  ci <- confint(fit, method = "boot", B = 3, seed = 2, level = 0.9)
  bt <- bootstrap_variances(fit, B = 3, seed = 2, level = 0.9)
  expect_identical(rownames(ci), rownames(confint(fit)))
  expect_identical(colnames(ci), c("5 %", "95 %"))
  expect_equal(unname(ci[, 1]), bt$lower)
  expect_equal(unname(ci[, 2]), bt$upper)
  expect_s3_class(attr(ci, "bootstrap"), "lmmnn_bootstrap")
  expect_equal(confint(fit), confint(fit, method = "wald"))
})

test_that("a GLMM can be bootstrapped", {
  skip_if_no_lmmnn()
  fit <- cached("boot_bin", lmmnn(yb ~ x1 + x2 + (1 | g), boot_data(), family = binomial(),
                                  seed = 1, control = boot_control()))
  bt <- bootstrap_variances(fit, B = 3, seed = 1)
  expect_identical(rownames(bt), c("g", "ICC:g"))
})

test_that("test_random_effect: p-value in (0, 1], reproducible", {
  skip_if_no_lmmnn()
  fit <- boot_fit()
  tr <- test_random_effect(fit, B = 5, seed = 1)
  expect_s3_class(tr, "lmmnn_re_test")
  expect_true(all(c("statistic", "p_value", "p_value_chibar", "n_boot", "B", "factor") %in% names(tr)))
  expect_gt(tr$p_value, 0)
  expect_lte(tr$p_value, 1)
  expect_equal(tr$p_value, (1 + sum(attr(tr, "null_draws") >= tr$statistic)) / (tr$n_boot + 1))
  expect_identical(tr$B, 5L)
  expect_identical(tr$factor, "g")
  expect_output(print(tr), "p-value")
  tr2 <- test_random_effect(fit, factor = "g", B = 5, seed = 1)
  expect_identical(unclass(tr)[names(tr)], unclass(tr2)[names(tr)])
  expect_error(test_random_effect(fit, factor = "nope", B = 2), "must be one of")
})

test_that("residual_variance_crossfit: structure, reproducibility, gaussian only", {
  skip_if_no_lmmnn()
  fit <- boot_fit()
  cf <- residual_variance_crossfit(fit, K = 2, B = 3, seed = 1)
  expect_s3_class(cf, "lmmnn_crossfit")
  expect_true(all(c("estimate", "lower", "upper", "std_error", "crossfit", "K_hat",
                    "n_boot", "B", "K") %in% names(cf)))
  expect_identical(cf$K, 2L)
  expect_identical(cf$B, 3L)
  if (!is.na(cf$lower) && !is.na(cf$upper)) {
    expect_lte(cf$lower, cf$estimate)
    expect_gte(cf$upper, cf$estimate)
  }
  expect_equal(cf$estimate, cf$crossfit - cf$K_hat)
  expect_equal(nrow(attr(cf, "draws")), 3)
  expect_output(print(cf), "bootstrap_variances")
  cf2 <- residual_variance_crossfit(fit, K = 2, B = 3, seed = 1)
  expect_identical(unclass(cf)[names(cf)], unclass(cf2)[names(cf2)])

  glmm <- cached("boot_bin", lmmnn(yb ~ x1 + x2 + (1 | g), boot_data(), family = binomial(),
                                   seed = 1, control = boot_control()))
  expect_error(residual_variance_crossfit(glmm, B = 2), "gaussian random-intercept")
})

test_that("slopes, spatial and refit-less models error clearly", {
  skip_if_no_lmmnn()
  set.seed(5)
  n <- 150
  d <- data.frame(x1 = runif(n), t = runif(n), s = factor(sample(1:10, n, TRUE)),
                  lon = runif(n), lat = runif(n))
  d$y <- d$x1 + rnorm(n)
  ctl <- boot_control()
  slope <- suppressWarnings(lmmnn(y ~ x1 + (1 + t | s), d, seed = 1, control = ctl))
  expect_error(bootstrap_variances(slope, B = 2), "random-slope")
  expect_error(test_random_effect(slope, B = 2), "random-slope")
  expect_error(residual_variance_crossfit(slope, B = 2), "random-slope")
  expect_error(confint(slope, method = "boot", B = 2), "random-slope")
  sp <- suppressWarnings(lmmnn(y ~ x1 + gp(lon, lat), d, seed = 1, control = ctl))
  expect_error(bootstrap_variances(sp, B = 2), "spatial")
  expect_error(test_random_effect(sp, B = 2), "spatial")
  expect_error(residual_variance_crossfit(sp, B = 2), "spatial")

  norefit <- suppressWarnings(lmmnn(y ~ x1 + (1 | s), d, seed = 1,
                                  control = boot_control(refit_variances = FALSE)))
  expect_error(bootstrap_variances(norefit, B = 2), "refit_variances")
})

test_that("a re-loaded model errors clearly", {
  skip_if_no_lmmnn()
  f <- tempfile(fileext = ".rds")
  on.exit(unlink(f))
  save_lmmnn(boot_fit(), f)
  re <- load_lmmnn(f)
  re$py <- NULL
  expect_error(bootstrap_variances(re, B = 2), "Refit the model")
})
