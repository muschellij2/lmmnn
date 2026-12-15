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
