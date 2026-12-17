# Replicated simulation study of lmmnn's logistic GLMMs against lme4::glmer.
# Run from the package root (needs Python lmmnn and lme4):
#   LMMNN_TEST_PYTHON=true Rscript tools/sim-glmm.R [reps] [results.rds]
# Defaults: 10 replicates per scenario, results in sim-glmm-results.rds.
#
# Each replicate simulates n = 5000 rows (4000 train, 1000 test; the large-
# cluster scenario uses 12000 / 2000) with a non-linear
# f(X) = cos(2 x1) + x2^2 + x1 x3 - 1 and random intercepts, and fits
#   lmmnn           lmmnn, refit_variances = TRUE (default)
#   lmmnn_minibatch the same fit's variances before the refit (variance only:
#                   no random effects or predictions of its own)
#   glmer_linear    glmer with linear fixed effects (a misspecified f)
#   glmer_true_f    glmer with the true f as an offset: the full-data Laplace
#                   estimate the refit aims at (a reference, not the truth)
# Metrics: variance estimate (vs the true and the realised variance of the
# simulated effects), correlation and mean absolute error of the predicted
# random effects, number of predicted effects that are exactly 0, test AUC.
# The summary gives means with Monte Carlo standard errors (sd / sqrt(reps)).
devtools::load_all(".", quiet = TRUE)
suppressPackageStartupMessages(library(lme4))

args <- commandArgs(trailingOnly = TRUE)
reps <- if (length(args) >= 1) as.integer(args[1]) else 10L
out_file <- if (length(args) >= 2) args[2] else "sim-glmm-results.rds"

f_true <- function(x1, x2, x3) cos(2 * x1) + x2^2 + x1 * x3
auc <- function(p, y) {
  if (anyNA(p)) return(NA_real_)
  r <- rank(p); n1 <- sum(y)
  (sum(r[y == 1]) - n1 * (n1 + 1) / 2) / (n1 * (length(y) - n1))
}

scenarios <- list(
  single  = list(q = c(a = 100), s2 = c(a = 1), n = 5000, n_test = 1000),
  crossed = list(q = c(a = 60, b = 40), s2 = c(a = 1, b = 0.5), n = 5000, n_test = 1000),
  small_b = list(q = c(a = 60, b = 40), s2 = c(a = 1, b = 0.1), n = 5000, n_test = 1000),
  large_clusters = list(q = c(a = 4), s2 = c(a = 1), n = 14000, n_test = 2000)
)
ctl <- lmmnn_control(hidden_units = c(32L, 16L), epochs = 100L, patience = 10L)

level_values <- function(re, q) re[[1]][match(as.character(seq_len(q)), rownames(re))]

rows <- list()
for (sc in names(scenarios)) for (rep_i in seq_len(reps)) {
  S <- scenarios[[sc]]
  set.seed(1000 * match(sc, names(scenarios)) + rep_i)
  n <- S$n
  d <- data.frame(x1 = runif(n, -1, 1), x2 = runif(n, -1, 1), x3 = runif(n, -1, 1))
  d$off <- f_true(d$x1, d$x2, d$x3) - 1
  eta <- d$off
  b_true <- list()
  for (g in names(S$q)) {
    d[[g]] <- factor(sample(S$q[[g]], n, TRUE), levels = seq_len(S$q[[g]]))
    b_true[[g]] <- rnorm(S$q[[g]], sd = sqrt(S$s2[[g]]))
    eta <- eta + b_true[[g]][d[[g]]]
  }
  d$y <- rbinom(n, 1, plogis(eta))
  te <- seq.int(n - S$n_test + 1, n); tr <- seq_len(n - S$n_test)
  fo <- as.formula(paste("y ~ x1 + x2 + x3 +", paste0("(1 | ", names(S$q), ")", collapse = " + ")))
  y_te <- d$y[te]

  add <- function(method, vc, rn, p, note = "") {
    for (g in names(S$q)) {
      b_hat <- if (is.null(rn)) NULL else rn[[g]]
      rows[[length(rows) + 1]] <<- data.frame(
        scenario = sc, rep = rep_i, method = method, group = g,
        true = S$s2[[g]], realised = mean(b_true[[g]]^2), est = unname(vc[[g]]),
        cor_b = if (is.null(b_hat) || length(b_hat) < 3) NA_real_ else cor(b_hat, b_true[[g]]),
        mae_b = if (is.null(b_hat)) NA_real_ else mean(abs(b_hat - b_true[[g]])),
        zero_b = if (is.null(b_hat)) NA_integer_ else sum(b_hat == 0),
        auc = if (is.null(p)) NA_real_ else auc(p, y_te), note = note)
    }
  }

  warn <- character()
  fit <- withCallingHandlers(
    lmmnn(fo, d[tr, ], family = binomial(), seed = rep_i, control = ctl),
    warning = function(w) { warn <<- c(warn, conditionMessage(w)); invokeRestart("muffleWarning") })
  rn <- setNames(lapply(names(S$q), function(g) level_values(ranef(fit)[[g]], S$q[[g]])), names(S$q))
  add("lmmnn", fit$varcomp$sigma2_b, rn, predict(fit, d[te, ]),
      if (length(warn)) "zero-effect warning" else "")
  if (length(S$q) > 1) add("lmmnn_minibatch", fit$varcomp$sigma2_b_minibatch, NULL, NULL)

  for (oracle in c(FALSE, TRUE)) {
    fg <- if (oracle) update(fo, . ~ . - x1 - x2 - x3 + offset(off)) else fo
    msgs <- character()
    m <- withCallingHandlers(glmer(fg, d[tr, ], family = binomial()),
                             warning = function(w) { msgs <<- c(msgs, conditionMessage(w)); invokeRestart("muffleWarning") },
                             message = function(w) { msgs <<- c(msgs, conditionMessage(w)); invokeRestart("muffleMessage") })
    if (isSingular(m)) msgs <- c(msgs, "singular")
    vc <- sapply(VarCorr(m), function(v) v[1])
    rn <- setNames(lapply(names(S$q), function(g) level_values(ranef(m)[[g]], S$q[[g]])), names(S$q))
    add(if (oracle) "glmer_true_f" else "glmer_linear", vc, rn,
        predict(m, d[te, ], type = "response"), paste(unique(trimws(msgs)), collapse = "; "))
  }
  cat(sc, rep_i, "done\n")
}
res <- do.call(rbind, rows)
saveRDS(res, out_file)
cat("Raw results:", normalizePath(out_file), "\n\n")

# --- summary: mean (Monte Carlo SE) over replicates
oracle <- res[res$method == "glmer_true_f", c("scenario", "rep", "group", "est")]
names(oracle)[4] <- "oracle"
res <- merge(res, oracle, by = c("scenario", "rep", "group"))
res$err_true <- res$est - res$true
res$err_oracle <- res$est - res$oracle
ms <- function(v) {
  v <- v[!is.na(v)]
  if (!length(v)) return("")
  if (length(v) == 1) return(sprintf("%.3f", v))
  sprintf("%.3f (%.3f)", mean(v), stats::sd(v) / sqrt(length(v)))
}
keys <- unique(res[, c("scenario", "group", "method")])
keys <- keys[order(match(keys$scenario, names(scenarios)), keys$group,
                   match(keys$method, c("lmmnn", "lmmnn_minibatch", "glmer_true_f", "glmer_linear"))), ]
summ <- do.call(rbind, lapply(seq_len(nrow(keys)), function(i) {
  k <- keys[i, ]
  r <- res[res$scenario == k$scenario & res$group == k$group & res$method == k$method, ]
  data.frame(scenario = k$scenario, group = k$group, true = r$true[1], method = k$method,
             reps = nrow(r), est = ms(r$est), est_minus_true = ms(r$err_true),
             est_minus_glmer_true_f = if (k$method == "glmer_true_f") "" else ms(r$err_oracle),
             cor_b = ms(r$cor_b), mae_b = ms(r$mae_b),
             zero_b = if (all(is.na(r$zero_b))) "" else as.character(sum(r$zero_b)),
             auc = ms(r$auc), notes = sum(nzchar(r$note)))
}))
print(summ, row.names = FALSE, right = FALSE)
