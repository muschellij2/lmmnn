# GLMM simulation study (run from the package root; needs Python, lme4, ~45 min):
#   LMMNN_TEST_PYTHON=true Rscript tools/sim-glmm.R
# Scenarios: single random intercept; two crossed factors; crossed with one
# small variance. f(X) nonlinear. Compares lmmnn (refit on/off) with glmer
# (linear fixed effects = misspecified f) and glmer with the true f as an
# offset (oracle for the variance components).
devtools::load_all(".", quiet = TRUE)
suppressPackageStartupMessages(library(lme4))
f_true <- function(x1, x2, x3) cos(2 * x1) + x2^2 + x1 * x3
auc <- function(p, y) { if (anyNA(p)) return(NA_real_); r <- rank(p); n1 <- sum(y); (sum(r[y == 1]) - n1 * (n1 + 1) / 2) / (n1 * (length(y) - n1)) }
logloss <- function(p, y) { p <- pmin(pmax(p, 1e-12), 1 - 1e-12); -mean(y * log(p) + (1 - y) * log(1 - p)) }

scenarios <- list(
  single  = list(q = c(a = 100), s2 = c(a = 1)),
  crossed = list(q = c(a = 60, b = 40), s2 = c(a = 1, b = 0.5)),
  small_b = list(q = c(a = 60, b = 40), s2 = c(a = 1, b = 0.1))
)
ctl <- function(refit) lmmnn_control(hidden_units = c(32L, 16L), epochs = 100L, patience = 10L,
                                     refit_variances = refit)
rows <- list()
for (sc in names(scenarios)) for (seed in 1:3) {
  S <- scenarios[[sc]]
  set.seed(100 * seed + match(sc, names(scenarios)))
  n <- 5000
  d <- data.frame(x1 = runif(n, -1, 1), x2 = runif(n, -1, 1), x3 = runif(n, -1, 1))
  eta <- f_true(d$x1, d$x2, d$x3) - 1
  b_true <- list()
  for (g in names(S$q)) {
    d[[g]] <- factor(sample(S$q[[g]], n, TRUE), levels = seq_len(S$q[[g]]))
    b_true[[g]] <- rnorm(S$q[[g]], sd = sqrt(S$s2[[g]]))
    eta <- eta + b_true[[g]][d[[g]]]
  }
  d$y <- rbinom(n, 1, plogis(eta))
  d$off <- f_true(d$x1, d$x2, d$x3)
  tr <- 1:4000; te <- 4001:n
  re <- paste0("(1 | ", names(S$q), ")", collapse = " + ")
  fo <- as.formula(paste("y ~ x1 + x2 + x3 +", re))
  y_te <- d$y[te]

  add <- function(method, vc, p, rn, secs) {
    for (g in names(S$q)) rows[[length(rows) + 1]] <<- data.frame(
      scenario = sc, seed = seed, method = method, group = g, true = S$s2[[g]],
      est = unname(vc[g]), cor_b = cor(rn[[g]], b_true[[g]]),
      auc = auc(p, y_te), logloss = logloss(p, y_te), secs = secs)
  }
  refits <- if (length(S$q) > 1) c(TRUE, FALSE) else TRUE
  for (refit in refits) {
    t0 <- Sys.time()
    fit <- lmmnn(fo, d[tr, ], family = binomial(), seed = seed, control = ctl(refit))
    secs <- as.numeric(difftime(Sys.time(), t0, units = "secs"))
    rn <- setNames(lapply(names(S$q), function(g) { r <- ranef(fit)[[g]]; r[[1]][match(as.character(seq_len(S$q[[g]])), rownames(r))] }), names(S$q))
    add(if (refit) "lmmnn" else "lmmnn_norefit", fit$varcomp$sigma2_b, predict(fit, d[te, ]), rn, secs)
    if (refit && length(S$q) > 1)   # variances only: no predictions of its own
      add("lmmnn_minibatch", fit$varcomp$sigma2_b_minibatch, rep(NA_real_, length(te)), rn, NA)
  }
  for (oracle in c(FALSE, TRUE)) {
    fg <- if (oracle) update(fo, . ~ . - x1 - x2 - x3 + offset(off)) else fo
    t0 <- Sys.time()
    m <- glmer(fg, d[tr, ], family = binomial())
    secs <- as.numeric(difftime(Sys.time(), t0, units = "secs"))
    vc <- sapply(VarCorr(m), function(v) v[1])
    rn <- setNames(lapply(names(S$q), function(g) { r <- ranef(m)[[g]]; r[[1]][match(as.character(seq_len(S$q[[g]])), rownames(r))] }), names(S$q))
    add(if (oracle) "glmer_true_f" else "glmer_linear", vc, predict(m, d[te, ], type = "response"), rn, secs)
  }
  cat(sc, seed, "done\n")
}
res <- do.call(rbind, rows)
saveRDS(res, file.path(tempdir(), "sim-glmm.rds"))
agg <- aggregate(cbind(est, cor_b, auc, logloss, secs) ~ scenario + method + group + true, res,
                 function(v) round(mean(v), 3), na.action = na.pass)
print(agg[order(agg$scenario, agg$group, agg$method), ], row.names = FALSE)
