test_that("random slopes with correlation", {
  skip_if_no_lmmnn()
  set.seed(3)
  n <- 4000; q <- 80
  d <- data.frame(x1 = runif(n, -1, 1), x2 = runif(n, -1, 1), x3 = runif(n, -1, 1),
                  subject = sample(q, n, TRUE), t = runif(n))
  S <- matrix(c(1, 0.3, 0.3, 0.5), 2)
  B <- matrix(rnorm(2 * q), q) %*% chol(S)
  d$y <- f_true(d$x1, d$x2, d$x3) + B[d$subject, 1] + B[d$subject, 2] * d$t + rnorm(n, sd = 0.5)
  fit <- lmmnn(y ~ x1 + x2 + x3 + (1 + t | subject), d, seed = 1, control = fast_control())
  re <- ranef(fit)$subject
  expect_equal(names(re), c("(Intercept)", "t"))
  expect_equal(rownames(re), as.character(1:q))
  expect_gt(cor(re[[1]], B[, 1]), 0.95)
  expect_gt(cor(re[[2]], B[, 2]), 0.85)
  vc <- as.data.frame(VarCorr(fit))
  expect_equal(vc$vcov[vc$grp == "Residual"], 0.25, tolerance = 0.4)
  r <- vc$sdcor[!is.na(vc$var2)]
  expect_length(r, 1)
  expect_true(r >= -1 && r <= 1)
  expect_output(print(VarCorr(fit)), "Corr")
  nd <- d[1:10, ]
  expect_equal(predict(fit, nd) - predict(fit, nd, re.form = NA),
               re[as.character(nd$subject), 1] + re[as.character(nd$subject), 2] * nd$t,
               tolerance = 1e-6)

  # || : no correlation estimated
  fit2 <- lmmnn(y ~ x1 + (1 + poly(t, 2) || subject), d, seed = 1,
                control = lmmnn_control(hidden_units = 8L, epochs = 3L, patience = NULL))
  expect_equal(names(ranef(fit2)$subject), c("(Intercept)", "t", "I(t^2)"))
  expect_null(fit2$varcomp$rho)
})

test_that("spatial: kriging at training locations equals ranef", {
  skip_if_no_lmmnn()
  set.seed(4)
  q <- 60
  locs <- matrix(runif(2 * q, -5, 5), q)
  D <- as.matrix(dist(locs))^2
  bs <- as.numeric(t(chol(1.5 * exp(-D / 4) + diag(1e-8, q))) %*% rnorm(q))
  n <- 4000
  li <- sample(q, n, TRUE)
  d <- data.frame(x1 = runif(n, -1, 1), x2 = runif(n, -1, 1), x3 = runif(n, -1, 1),
                  lon = locs[li, 1], lat = locs[li, 2])
  d$y <- f_true(d$x1, d$x2, d$x3) + bs[li] + rnorm(n, sd = 0.5)
  fit <- lmmnn(y ~ x1 + x2 + x3 + gp(lon, lat), d, seed = 1, control = fast_control())
  vc <- as.data.frame(VarCorr(fit))
  expect_equal(vc$vcov[vc$grp == "Residual"], 0.25, tolerance = 0.4)
  expect_true(all(c("sigma2", "lengthscale") %in% vc$var1))
  expect_output(print(VarCorr(fit)), "Length-scale")
  expect_output(print(fit), "gp\\(lon, lat\\)")
  re <- ranef(fit)$gp
  expect_equal(names(re), c("lon", "lat", "b"))
  krig <- lmmnn:::re_contribution(fit, coords = as.matrix(re[c("lon", "lat")]))
  expect_equal(krig, re$b, tolerance = 1e-6)
  nd <- data.frame(x1 = 0, x2 = 0, x3 = 0, lon = re$lon, lat = re$lat)
  expect_equal(predict(fit, nd) - predict(fit, nd, re.form = NA), re$b, tolerance = 1e-6)
  truth <- bs[match(paste(re$lon, re$lat), paste(locs[, 1], locs[, 2]))]
  expect_gt(cor(re$b, truth), 0.95)
  # new location next to a training location: nearly its effect
  near <- nd[1, ]; near$lon <- near$lon + 1e-3
  expect_lt(abs(predict(fit, near) - predict(fit, nd[1, ])), 0.01)   # absolute, as in Python
  # matches Python's kriging
  np <- reticulate::import("numpy", convert = FALSE)
  py <- reticulate::py_to_r(fit$py$predict_random_effects(coords = np$asarray(locs)))
  expect_equal(lmmnn:::re_contribution(fit, coords = locs), as.numeric(py), tolerance = 1e-6)
})

test_that("glmm returns probabilities and improves on the fixed part", {
  skip_if_no_lmmnn()
  set.seed(5)
  n <- 5000; q <- 100
  d <- data.frame(x1 = runif(n, -1, 1), x2 = runif(n, -1, 1), x3 = runif(n, -1, 1),
                  cluster = sample(q, n, TRUE))
  b <- rnorm(q)
  d$y <- factor(rbinom(n, 1, plogis(f_true(d$x1, d$x2, d$x3) - 1 + b[d$cluster])),
                labels = c("no", "yes"))
  tr <- 1:4000
  fit <- lmmnn(y ~ x1 + x2 + x3 + (1 | cluster), d[tr, ], family = binomial(), seed = 1,
               control = fast_control())
  expect_equal(fit$mode, "glmm")
  vc <- as.data.frame(VarCorr(fit))
  expect_false("Residual" %in% vc$grp)
  expect_gt(vc$vcov, 0.3); expect_lt(vc$vcov, 3)
  p <- predict(fit, d[-tr, ])
  expect_true(all(p > 0 & p < 1))
  expect_equal(qlogis(p), predict(fit, d[-tr, ], type = "link"), tolerance = 1e-6)
  p0 <- predict(fit, d[-tr, ], re.form = NA)
  auc <- function(p, y) {
    r <- rank(p); n1 <- sum(y); (sum(r[y == 1]) - n1 * (n1 + 1) / 2) / (n1 * (length(y) - n1))
  }
  y01 <- as.numeric(d$y[-tr] == "yes")
  expect_gt(auc(p, y01), auc(p0, y01) + 0.03)
  expect_true(all(fitted(fit) > 0 & fitted(fit) < 1))
  expect_true(all(is.finite(residuals(fit, type = "pearson"))))
})

test_that("crossed glmm: refit, reporting, residuals and saveRDS", {
  skip_if_no_lmmnn()
  set.seed(9)
  n <- 3000
  d <- data.frame(x1 = runif(n, -1, 1), x2 = runif(n, -1, 1), x3 = runif(n, -1, 1),
                  a = factor(sample(30, n, TRUE)), b = factor(sample(20, n, TRUE)))
  d$y <- rbinom(n, 1, plogis(f_true(d$x1, d$x2, d$x3) - 1 + rnorm(30)[d$a] +
                               rnorm(20, sd = sqrt(0.5))[d$b]))
  fo <- y ~ x1 + x2 + x3 + (1 | a) + (1 | b)
  fit <- lmmnn(fo, d, family = binomial(), seed = 1, control = fast_control())
  # without the refit, pylmmnn warns that the SGD variances are far from the full-data ones
  expect_warning(fit0 <- lmmnn(fo, d, family = binomial(), seed = 1,
                               control = fast_control(refit_variances = FALSE)),
                 "had not converged when training stopped")
  # same seed, so training is identical: refit_variances only changes the variances
  expect_equal(fit0$varcomp$sigma2_b, fit0$varcomp$sigma2_b_minibatch)
  expect_equal(fit$varcomp$sigma2_b_minibatch, fit0$varcomp$sigma2_b, tolerance = 1e-6)
  expect_false(isTRUE(all.equal(fit$varcomp$sigma2_b, fit$varcomp$sigma2_b_minibatch)))
  expect_true(all(fit$varcomp$sigma2_b > 0.1 & fit$varcomp$sigma2_b < 3))

  expect_output(print(fit), "Laplace approximation.*re-estimated")
  expect_output(print(summary(fit)), "Variances from training alone")
  expect_output(print(fit0), "Laplace approximation; random effects are conditional modes \n")
  expect_false(any(grepl("training alone", capture.output(print(summary(fit0))))))

  mu <- fitted(fit)
  rd <- residuals(fit, type = "deviance")
  expect_equal(sum(rd^2), -2 * sum(d$y * log(mu) + (1 - d$y) * log(1 - mu)))
  expect_equal(sign(rd), sign(residuals(fit)))

  f <- tempfile(fileext = ".rds")
  saveRDS(fit, f)
  fit2 <- readRDS(f)
  expect_equal(predict(fit2, d[1:50, ]), predict(fit, d[1:50, ]))
  expect_equal(ranef(fit2), ranef(fit))
})

test_that("single-group glmm is described as Laplace with a refit; gaussian deviance residuals are response residuals", {
  skip_if_no_lmmnn()
  s <- sim_intercepts(n = 1500, q = 30)
  fit <- lmmnn(y ~ x1 + x2 + x3 + (1 | school), s$data, seed = 1,
               control = lmmnn_control(hidden_units = 8L, epochs = 10L, patience = NULL))
  expect_equal(residuals(fit, type = "deviance"), residuals(fit))
  # gaussian random intercepts: variances re-estimated by ML since pylmmnn 8cd654e
  expect_output(print(fit), "Estimation: variances re-estimated by maximum likelihood")
  d <- s$data
  d$yb <- as.numeric(d$y > median(d$y))
  fb <- lmmnn(yb ~ x1 + x2 + x3 + (1 | school), d, family = binomial(), seed = 1,
              control = lmmnn_control(hidden_units = 8L, epochs = 10L, patience = NULL))
  expect_output(print(fb), "Laplace approximation; random effects are conditional modes; variance re-estimated")
  expect_named(fb$varcomp$sigma2_b_minibatch, "school")
  expect_warning(
    fb0 <- lmmnn(yb ~ x1 + x2 + x3 + (1 | school), d, family = binomial(), seed = 1,
                 control = lmmnn_control(hidden_units = 8L, epochs = 10L, patience = NULL,
                                         refit_variances = FALSE)),
    "had not converged when training stopped")
  expect_equal(fb0$varcomp$sigma2_b, fb0$varcomp$sigma2_b_minibatch)
  expect_equal(fb$varcomp$sigma2_b_minibatch, fb0$varcomp$sigma2_b, tolerance = 1e-6)
  expect_null(summary(fb0)$sigma2_b_minibatch)
})

test_that("single-factor glmm with large clusters recovers the random effects", {
  skip_if_no_lmmnn()
  # pylmmnn before 0a2c684 returned exactly 0 for every effect here
  set.seed(3)
  b <- c(-1.2, -0.4, 0.5, 1.3)
  d <- data.frame(x1 = runif(12000, -1, 1), g = factor(rep(1:4, each = 3000)))
  d$y <- rbinom(12000, 1, plogis(d$x1 + b[d$g]))
  fit <- lmmnn(y ~ x1 + (1 | g), d, family = binomial(), seed = 1,
               control = lmmnn_control(hidden_units = integer(0), epochs = 10L, patience = NULL))
  bh <- ranef(fit)$g[[1]]
  expect_false(any(bh == 0))
  # the intercept is absorbed by f, so compare centred effects
  expect_lt(max(abs((bh - mean(bh)) - (b - mean(b)))), 0.25)
})
