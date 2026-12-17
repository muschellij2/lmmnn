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

test_that("single-factor logistic GLMM with a linear f(X) approximately agrees with lme4::glmer", {
  skip_if_no_lmmnn()
  skip_if_not_installed("lme4")
  set.seed(8)
  n <- 4000; q <- 100
  d <- data.frame(x1 = rnorm(n), x2 = rnorm(n), g = factor(sample(q, n, TRUE)))
  b <- rnorm(q)
  d$y <- rbinom(n, 1, plogis(-0.5 + d$x1 - 0.5 * d$x2 + b[d$g]))
  ref <- lme4::glmer(y ~ x1 + x2 + (1 | g), d, family = binomial())
  fit <- lmmnn(y ~ x1 + x2 + (1 | g), d, family = binomial(), seed = 1,
               control = lmmnn_control(hidden_units = integer(0), epochs = 200L,
                                       learning_rate = 0.01, patience = 20L))
  vl <- as.data.frame(lme4::VarCorr(ref))
  vn <- as.data.frame(VarCorr(fit))
  expect_equal(vn$vcov[vn$grp == "g"], vl$vcov[vl$grp == "g"], tolerance = 0.2)
  rl <- lme4::ranef(ref)$g
  rn <- ranef(fit)$g
  expect_equal(rownames(rn), rownames(rl))
  expect_gt(cor(rn[[1]], rl[[1]]), 0.99)
  expect_gt(cor(qlogis(predict(fit, d)), predict(ref, d, type = "link")), 0.99)
})

test_that("crossed logistic GLMM with a linear f(X) approximately agrees with lme4::glmer", {
  skip_if_no_lmmnn()
  skip_if_not_installed("lme4")
  set.seed(7)
  n <- 6000; qa <- 60; qb <- 40
  d <- data.frame(x1 = rnorm(n), x2 = rnorm(n),
                  a = factor(sample(qa, n, TRUE)), b = factor(sample(qb, n, TRUE)))
  ba <- rnorm(qa, sd = 1); bb <- rnorm(qb, sd = sqrt(0.5))
  d$y <- rbinom(n, 1, plogis(-0.5 + d$x1 - 0.5 * d$x2 + ba[d$a] + bb[d$b]))
  ref <- lme4::glmer(y ~ x1 + x2 + (1 | a) + (1 | b), d, family = binomial())
  fit <- lmmnn(y ~ x1 + x2 + (1 | a) + (1 | b), d, family = binomial(), seed = 1,
               control = lmmnn_control(hidden_units = integer(0), epochs = 200L,
                                       learning_rate = 0.01, patience = 20L))
  expect_equal(fit$mode, "glmm")
  vl <- as.data.frame(lme4::VarCorr(ref))
  vn <- as.data.frame(VarCorr(fit))
  expect_setequal(vn$grp, c("a", "b"))
  for (g in c("a", "b")) {
    expect_equal(vn$vcov[vn$grp == g], vl$vcov[vl$grp == g], tolerance = 0.3)
    rl <- lme4::ranef(ref)[[g]]
    rn <- ranef(fit)[[g]]
    expect_equal(rownames(rn), rownames(rl))
    expect_gt(cor(rn[[1]], rl[[1]]), 0.98)
  }
  expect_named(fit$varcomp$sigma2_b_minibatch, c("a", "b"))
  p <- predict(fit, d)
  expect_true(all(p > 0 & p < 1))
  expect_gt(cor(qlogis(p), predict(ref, d, type = "link")), 0.98)
  # an unseen level of one factor keeps the other factor's effect
  nd <- d[1, ]; nd$a <- factor("new")
  expect_equal(predict(fit, nd, type = "link"),
               predict(fit, d[1, ], type = "link", re.form = ~ (1 | b)))
})
