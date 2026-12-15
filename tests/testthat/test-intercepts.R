intercepts_fit <- function() cached("intercepts", {
  s <- sim_intercepts()
  tr <- seq_len(4000)
  fit <- lmmnn(y ~ x1 + x2 + x3 + (1 | school), s$data[tr, ], seed = 1,
               control = fast_control())
  list(fit = fit, s = s, tr = tr)
})

test_that("variance components and random effects are recovered", {
  skip_if_no_lmmnn()
  o <- intercepts_fit()
  vc <- as.data.frame(VarCorr(o$fit))
  expect_equal(vc$grp, c("school", "Residual"))
  expect_equal(vc$vcov[vc$grp == "Residual"], 1, tolerance = 0.3)
  s2b <- vc$vcov[vc$grp == "school"]
  expect_gt(s2b, 0.8)
  expect_lt(s2b, 4)
  re <- ranef(o$fit)$school
  expect_s3_class(re, "data.frame")
  expect_equal(names(re), "(Intercept)")
  expect_equal(rownames(re), levels(o$s$data$school))     # factor level order
  expect_gt(cor(re[[1]], o$s$b[rownames(re)]), 0.95)
})

test_that("prediction beats the fixed part alone; re.form = NA equals f(X)", {
  skip_if_no_lmmnn()
  o <- intercepts_fit()
  test <- o$s$data[-o$tr, ]
  p <- predict(o$fit, test)
  p0 <- predict(o$fit, test, re.form = NA)
  expect_equal(predict(o$fit, test, re.form = ~0), p0)
  mse <- mean((p - test$y)^2); mse0 <- mean((p0 - test$y)^2)
  expect_lt(mse, 1.3)
  expect_lt(mse, 0.6 * mse0)
  # the fixed part is f(X): its deviation from the truth is small up to a constant
  expect_gt(cor(p0, test$fx), 0.9)
  # p - p0 is exactly the BLUP of each row's school
  re <- ranef(o$fit)$school
  expect_equal(p - p0, re[as.character(test$school), 1], tolerance = 1e-6)
})

test_that("R-side prediction matches the Python estimator's predict()", {
  skip_if_no_lmmnn()
  o <- intercepts_fit()
  test <- o$s$data[-o$tr, ][1:200, ]
  parts <- lmmnn:::new_data_parts(o$fit, test)
  np <- reticulate::import("numpy", convert = FALSE)
  py <- reticulate::py_to_r(o$fit$py$predict(
    np$asarray(unname(parts$X), dtype = "float32"),
    groups = reticulate::r_to_py(data.frame(school = as.character(test$school)))))
  expect_equal(predict(o$fit, test), as.numeric(py) + o$fit$y_center, tolerance = 1e-6)
})

test_that("unseen levels get a zero random effect (or an error if asked)", {
  skip_if_no_lmmnn()
  o <- intercepts_fit()
  new <- o$s$data[1:5, ]
  new$school <- "never-seen"
  expect_equal(predict(o$fit, new), predict(o$fit, new, re.form = NA))
  expect_error(predict(o$fit, new, allow.new.levels = FALSE), "New levels")
})

test_that("fitted, residuals, predict(NULL), nobs, methods", {
  skip_if_no_lmmnn()
  o <- intercepts_fit()
  expect_equal(nobs(o$fit), 4000)
  expect_equal(fitted(o$fit), predict(o$fit))
  expect_equal(unname(residuals(o$fit)), o$s$data$y[o$tr] - unname(fitted(o$fit)))
  expect_equal(predict(o$fit, re.form = NA), o$fit$f_train)
  expect_equal(predict(o$fit, o$s$data[o$tr, ]), unname(fitted(o$fit)), tolerance = 1e-6)
  expect_output(print(o$fit), "Residual")
  expect_output(print(summary(o$fit)), "Scaled residuals")
  expect_s3_class(o$fit$ranef, "ranef.lmmnn")
  pdf(NULL); on.exit(dev.off())
  expect_invisible(plot(o$fit))
})

test_that("saveRDS/readRDS and save_lmmnn/load_lmmnn round trips", {
  skip_if_no_lmmnn()
  o <- intercepts_fit()
  test <- o$s$data[-o$tr, ]
  p <- predict(o$fit, test)
  f <- withr::local_tempfile(fileext = ".rds")
  saveRDS(o$fit, f)
  fit2 <- readRDS(f)
  expect_false(lmmnn:::has_live_network(fit2))
  expect_output(print(fit2), "rebuilt from the stored weights")
  expect_equal(predict(fit2, test), p, tolerance = 1e-6)
  expect_true(lmmnn:::has_live_network(fit2))   # rebuilt and cached

  f2 <- withr::local_tempfile(fileext = ".rds")
  save_lmmnn(o$fit, f2)
  fit3 <- load_lmmnn(f2, restore = TRUE)
  expect_true(lmmnn:::has_live_network(fit3))
  expect_equal(predict(fit3, test), p, tolerance = 1e-6)
  expect_equal(VarCorr(fit3), VarCorr(o$fit))
})

test_that("keep_weights = FALSE: save_lmmnn still works while Python is live", {
  skip_if_no_lmmnn()
  s <- sim_intercepts(n = 600, q = 10, seed = 3)
  fit <- lmmnn(y ~ x1 + (1 | school), s$data, seed = 1, keep_weights = FALSE,
               control = lmmnn_control(hidden_units = 4L, epochs = 2L, patience = NULL))
  expect_null(fit$weights_raw)
  f <- withr::local_tempfile(fileext = ".rds")
  saveRDS(fit, f)
  expect_warning(expect_output(print(readRDS(f))), "no weights were stored")
  expect_error(predict(readRDS(f), s$data), "not available")
  save_lmmnn(fit, f)
  expect_equal(predict(load_lmmnn(f), s$data), predict(fit, s$data), tolerance = 1e-6)
})

test_that("crossed factors, re.form subsets, NA handling, no covariates", {
  skip_if_no_lmmnn()
  set.seed(2)
  n <- 4000
  d <- data.frame(x1 = runif(n, -1, 1), x2 = runif(n, -1, 1), x3 = runif(n, -1, 1),
                  a = sample(sprintf("a%02d", 1:50), n, TRUE), b = sample(1:30, n, TRUE))
  ba <- rnorm(50); bb <- rnorm(30, sd = sqrt(0.5))
  d$y <- f_true(d$x1, d$x2, d$x3) + ba[match(d$a, sprintf("a%02d", 1:50))] + bb[d$b] +
    rnorm(n, sd = 0.5)
  d$x1[1:3] <- NA
  fit <- lmmnn(y ~ x1 + x2 + x3 + (1 | a) + (1 | b), d, seed = 1, control = fast_control(),
               na.action = na.exclude)
  expect_equal(names(ranef(fit)), c("a", "b"))
  expect_equal(rownames(ranef(fit)$b), as.character(1:30))   # numeric order
  expect_gt(cor(ranef(fit)$a[[1]], ba), 0.9)
  expect_gt(cor(ranef(fit)$b[[1]], bb), 0.9)
  expect_equal(as.data.frame(VarCorr(fit))$vcov[3], 0.25, tolerance = 0.1 / 0.25)
  expect_equal(nobs(fit), n - 3)
  expect_length(fitted(fit), n)           # na.exclude pads with NA
  expect_true(all(is.na(fitted(fit)[1:3])))
  pa <- predict(fit, d[4:10, ], re.form = ~ (1 | a))
  p0 <- predict(fit, d[4:10, ], re.form = NA)
  expect_equal(pa - p0, ranef(fit)$a[d$a[4:10], 1], tolerance = 1e-6)
  expect_true(is.na(predict(fit, d[1, ])))

  fit0 <- lmmnn(y ~ (1 | a), d, seed = 1,
                control = lmmnn_control(hidden_units = 4L, epochs = 5L, patience = NULL))
  expect_length(fit0$x_colnames, 0)
  expect_length(predict(fit0, d[1:4, ]), 4)
})
