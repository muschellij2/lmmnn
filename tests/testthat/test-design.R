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
