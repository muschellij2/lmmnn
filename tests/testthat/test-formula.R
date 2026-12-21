# Formula parsing: no Python needed

test_that("random intercepts, crossed and nested", {
  p <- parse_lmmnn_formula(y ~ x1 + x2 + (1 | school) + (1 | teacher))
  expect_equal(p$mode, "intercepts")
  expect_equal(vapply(p$groups, `[[`, "", "name"), c("school", "teacher"))
  expect_equal(deparse(p$fixed), "y ~ x1 + x2")

  p <- parse_lmmnn_formula(y ~ x + (1 | a/b))
  expect_setequal(vapply(p$groups, `[[`, "", "name"), c("a", "b:a"))

  p <- parse_lmmnn_formula(y ~ (1 | g))
  expect_equal(deparse(p$fixed), "y ~ 1")
})

test_that("random slopes: degree and correlations", {
  p <- parse_lmmnn_formula(y ~ x + (1 + time | subject))
  expect_equal(p$mode, "slopes")
  expect_equal(p$time, "time")
  expect_equal(p$slope_degree, 1L)
  expect_equal(p$estimate_cors, "01")
  expect_equal(p$re_names, c("(Intercept)", "time"))

  p <- parse_lmmnn_formula(y ~ x + (1 + poly(time, 2) | subject))
  expect_equal(p$slope_degree, 2L)
  expect_equal(p$estimate_cors, c("01", "02", "12"))
  expect_equal(p$re_names, c("(Intercept)", "time", "I(time^2)"))

  p <- parse_lmmnn_formula(y ~ x + (1 + t + I(t^2) + I(t^3) || s))
  expect_equal(p$slope_degree, 3L)
  expect_equal(p$estimate_cors, character())

  p <- parse_lmmnn_formula(y ~ x + (t | s))   # implicit intercept, as in lme4
  expect_equal(p$slope_degree, 1L)
})

test_that("spatial gp() term", {
  p <- parse_lmmnn_formula(y ~ x1 + x2 + gp(lon, lat))
  expect_equal(p$mode, "spatial")
  expect_equal(p$coords, c("lon", "lat"))
  expect_equal(deparse(p$fixed), "y ~ x1 + x2")
  expect_error(gp(1, 2), "only meaningful")
})

test_that("binomial family gives glmm", {
  expect_equal(parse_lmmnn_formula(y ~ x + (1 | g), binomial())$mode, "glmm")
  expect_equal(parse_lmmnn_formula(y ~ x + (1 | g), "binomial")$mode, "glmm")
  pf <- parse_lmmnn_formula(y ~ x + (1 | g) + (1 | h), binomial())
  expect_equal(pf$mode, "glmm")
  expect_equal(vapply(pf$groups, `[[`, "", "name"), c("g", "h"))
  expect_equal(parse_lmmnn_formula(y ~ x + (1 | a/b), binomial())$mode, "glmm")
})

test_that("poisson family gives glmm", {
  expect_equal(parse_lmmnn_formula(y ~ x + (1 | g), poisson())$mode, "glmm")
  expect_equal(parse_lmmnn_formula(y ~ x + (1 | g) + (1 | h), "poisson")$mode, "glmm")
})

test_that("probit binomial and negative binomial families give glmm", {
  pf <- parse_lmmnn_formula(y ~ x + (1 | g), binomial("probit"))
  expect_equal(pf$mode, "glmm")
  expect_equal(lmmnn:::py_family(pf$family), "binomial_probit")
  pf <- parse_lmmnn_formula(y ~ x + (1 | g) + (1 | h), nbinom2())
  expect_equal(pf$mode, "glmm")
  expect_equal(lmmnn:::py_family(pf$family), "negbin")
  expect_equal(lmmnn:::py_family(binomial()), "binomial")
  expect_equal(lmmnn:::py_family(poisson()), "poisson")
  expect_equal(parse_lmmnn_formula(y ~ x + (1 | g), "nbinom2")$mode, "glmm")
  # a family object of the same name from another package (glmmTMB::nbinom2())
  other <- structure(list(family = "nbinom2", link = "log", variance = function(mu) mu),
                     class = "family")
  fam <- lmmnn:::check_family(other)
  expect_null(fam$theta)
  expect_error(fam$variance(1), "estimated when the model is fitted")
  expect_error(nbinom2("sqrt"), "log link only")
  skip_if_not_installed("MASS")
  expect_error(lmmnn:::check_family(MASS::negative.binomial(2)), "use family = nbinom2\\(\\)")
})

test_that("unsupported combinations error clearly", {
  expect_error(parse_lmmnn_formula(y ~ x + (1 | g) + gp(a, b)), "spatial gp\\(\\) term with grouping")
  expect_error(parse_lmmnn_formula(y ~ x + (1 + t | s), binomial()), "not supported with family = binomial")
  expect_error(parse_lmmnn_formula(y ~ x + gp(a, b), binomial()), "not supported with family = binomial")
  expect_error(parse_lmmnn_formula(y ~ x + (1 + t | s) + (1 | g)), "single grouping factor")
  expect_error(parse_lmmnn_formula(y ~ x + (0 + t | s)), "must include an intercept")
  expect_error(parse_lmmnn_formula(y ~ x + (1 + t + z | s)), "consecutive powers")
  expect_error(parse_lmmnn_formula(y ~ x + (1 | g) + (1 | g)), "more than one")
  expect_error(parse_lmmnn_formula(y ~ x), "no random effects")
  expect_error(parse_lmmnn_formula(~ x + (1 | g)), "response")
  expect_error(parse_lmmnn_formula(y ~ x + (1 | g), poisson("identity")), "Only gaussian")
  expect_error(parse_lmmnn_formula(y ~ x + (1 | g), Gamma()), "Only gaussian")
  expect_error(parse_lmmnn_formula(y ~ x + (1 + t | s), poisson()), "not supported with family = poisson")
  expect_error(parse_lmmnn_formula(y ~ x + gp(a, b), poisson()), "not supported with family = poisson")
  expect_error(parse_lmmnn_formula(y ~ x + (1 | g), binomial("cloglog")), "Only gaussian")
  expect_error(parse_lmmnn_formula(y ~ x + (1 + t | s), nbinom2()), "not supported with family = nbinom2")
  expect_error(parse_lmmnn_formula(y ~ x + gp(a, b), binomial("probit")), "not supported with family = binomial")
  expect_error(parse_lmmnn_formula(y ~ x + gp(a)), "two or more")
})
