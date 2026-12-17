test_that("matrix interface: intercepts and spatial", {
  skip_if_no_lmmnn()
  set.seed(7)
  n <- 1500
  x <- matrix(runif(3 * n, -1, 1), n)
  g <- sample(c(10, 2, 33), n, TRUE)
  b <- c(`2` = -1, `10` = 0.5, `33` = 1.5)
  y <- x[, 1] + b[as.character(g)] + rnorm(n, sd = 0.3)
  fit <- lmmnn_fit(x, y, groups = g, seed = 1,
                   control = lmmnn_control(hidden_units = 8L, epochs = 20L, patience = NULL))
  expect_equal(fit$mode, "intercepts")
  expect_equal(rownames(ranef(fit)$group), c("2", "10", "33"))
  p <- predict(fit, x[1:5, ], groups = g[1:5])
  expect_length(p, 5)
  expect_equal(p - predict(fit, x[1:5, ], re.form = NA),
               ranef(fit)$group[as.character(g[1:5]), 1], tolerance = 1e-6)
  expect_error(predict(fit, x[1:5, ]), "Supply `groups`")
  expect_error(lmmnn_fit(x, y, groups = g, coords = cbind(x[, 1], x[, 2])), "cannot be combined")
})

test_that("matrix interface: crossed logistic GLMM", {
  skip_if_no_lmmnn()
  set.seed(8)
  n <- 2000
  x <- matrix(runif(2 * n, -1, 1), n)
  g <- data.frame(a = sample(20, n, TRUE), b = sample(letters[1:10], n, TRUE))
  y <- rbinom(n, 1, plogis(x[, 1] + rnorm(20)[g$a] + rnorm(10)[match(g$b, letters)]))
  fit <- lmmnn_fit(x, y, groups = g, family = binomial(), seed = 1,
                   control = lmmnn_control(hidden_units = 8L, epochs = 20L, patience = NULL))
  expect_equal(fit$mode, "glmm")
  expect_named(ranef(fit), c("a", "b"))
  expect_equal(rownames(ranef(fit)$b), letters[1:10])
  p <- predict(fit, x[1:5, ], groups = g[1:5, ])
  expect_true(all(p > 0 & p < 1))
  expect_error(lmmnn_fit(x, y, groups = g, time = x[, 1]), "single grouping variable")
})

test_that("matrix interface: predictions match columns by name, not position", {
  skip_if_no_lmmnn()
  set.seed(10)
  n <- 1000
  x <- cbind(age = runif(n, 20, 80), dose = runif(n, 0, 0.1))
  g <- sample(10, n, TRUE)
  y <- 0.05 * x[, "age"] - 30 * x[, "dose"] + rnorm(10)[g] + rnorm(n, sd = 0.3)
  fit <- lmmnn_fit(x, y, groups = g, seed = 1,
                   control = lmmnn_control(hidden_units = 8L, epochs = 10L, patience = NULL))
  p <- predict(fit, x[1:20, ], groups = g[1:20])
  expect_equal(predict(fit, x[1:20, c("dose", "age")], groups = g[1:20]), p)
  expect_equal(predict(fit, as.data.frame(x[1:20, c("dose", "age")]), groups = g[1:20]), p)
  expect_error(predict(fit, cbind(age = x[1:5, 1], weight = 1), groups = g[1:5]), "lacks column\\(s\\) dose")
  expect_equal(predict(fit, unname(x[1:20, ]), groups = g[1:20]), p)   # unnamed: by position
})
