test_that("with a linear f(X), LMMNN approximately agrees with lme4::lmer", {
  skip_if_no_lmmnn()
  skip_if_not_installed("lme4")
  set.seed(6)
  n <- 4000; q <- 100
  d <- data.frame(x1 = rnorm(n), x2 = rnorm(n), x3 = rnorm(n),
                  g = factor(sample(q, n, TRUE)))
  b <- rnorm(q, sd = sqrt(2))
  d$y <- 2 + d$x1 - 0.5 * d$x2 + 0.25 * d$x3 + b[d$g] + rnorm(n)
  ref <- lme4::lmer(y ~ x1 + x2 + x3 + (1 | g), d, REML = FALSE)
  fit <- lmmnn(y ~ x1 + x2 + x3 + (1 | g), d, seed = 1,
               control = lmmnn_control(hidden_units = integer(0), epochs = 200L,
                                       learning_rate = 0.01, patience = 20L))
  vl <- as.data.frame(lme4::VarCorr(ref))
  vn <- as.data.frame(VarCorr(fit))
  expect_equal(vn$vcov[vn$grp == "Residual"], vl$vcov[vl$grp == "Residual"], tolerance = 0.1)
  expect_equal(vn$vcov[vn$grp == "g"], vl$vcov[vl$grp == "g"], tolerance = 0.3)
  rl <- lme4::ranef(ref)$g
  rn <- ranef(fit)$g
  expect_equal(rownames(rn), rownames(rl))
  expect_gt(cor(rn[[1]], rl[[1]]), 0.99)
  expect_gt(cor(predict(fit, d), predict(ref, d)), 0.99)
})
