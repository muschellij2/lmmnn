skip_if_no_lmmnn <- function() {
  skip_on_cran()
  skip_if_not(lmmnn_available(), "Python 'lmmnn' not available (set LMMNN_TEST_PYTHON=true)")
}

f_true <- function(x1, x2, x3) cos(2 * x1) + x2^2 + x1 * x3

fast_control <- function(...) lmmnn_control(hidden_units = c(32L, 16L), epochs = 60L,
                                            patience = 10L, ...)

# simulate as in the Python tests: f(X) = cos(2 x1) + x2^2 + x1 x3
sim_intercepts <- function(n = 5000, q = 100, sig2b = 2, sig2e = 1, seed = 0) {
  set.seed(seed)
  labels <- sprintf("s%03d", seq_len(q))
  d <- data.frame(x1 = runif(n, -1, 1), x2 = runif(n, -1, 1), x3 = runif(n, -1, 1),
                  school = factor(sample(labels, n, TRUE), levels = labels))
  b <- stats::setNames(rnorm(q, sd = sqrt(sig2b)), labels)
  d$fx <- f_true(d$x1, d$x2, d$x3)
  d$y <- d$fx + b[as.character(d$school)] + rnorm(n, sd = sqrt(sig2e))
  list(data = d, b = b)
}

# fits are expensive: cache them for the whole test run
.fit_cache <- new.env()
cached <- function(key, expr) {
  if (!exists(key, envir = .fit_cache)) assign(key, force(expr), envir = .fit_cache)
  get(key, envir = .fit_cache)
}
