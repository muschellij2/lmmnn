#!/usr/bin/env Rscript
# Check that the R package's pinned Python lmmnn commit is in sync with
#   * the fork's tracked branch (muschellij2/pylmmnn: `fix/clip-constraint`, PR #6,
#     until it is merged into `feat/estimator`, PR #4),
#   * upstream gsimchoni/lmmnn `main` (new upstream commits not yet merged in),
#   * optionally a local clone (default ../pylmmnn): its copy of the tracked
#     branch vs the fork (unpushed / un-pulled commits); checkout shown as info.
# Exits with status 1 if anything is out of sync. Needs `git`; uses `gh` for
# the GitHub compare API when available.
#
#   Rscript tools/check-python-sync.R [path/to/local/clone]

args <- commandArgs(trailingOnly = TRUE)
local_clone <- if (length(args)) args[1] else file.path("..", "pylmmnn")

src <- readLines(file.path("R", "python.R"))
pinned <- sub('.*"([0-9a-f]{40})".*', "\\1", grep("^\\.lmmnn_python_ref <-", src, value = TRUE))
fork <- "muschellij2/pylmmnn"; upstream <- "gsimchoni/lmmnn"
branch <- Sys.getenv("LMMNN_PY_BRANCH", "fix/clip-constraint")  # feat/estimator once PR #6 is merged   # branch the pin should track

remote_head <- function(repo, ref) {
  out <- system2("git", c("ls-remote", sprintf("https://github.com/%s", repo), ref), stdout = TRUE)
  sub("\t.*", "", out[1])
}
gh_compare <- function(base_repo, base, head) {
  if (!nzchar(Sys.which("gh"))) return(NULL)
  owner <- sub("/.*", "", head$repo)
  out <- suppressWarnings(system2("gh", c("api", sprintf("repos/%s/compare/%s...%s:%s", base_repo, base,
                                                       owner, head$ref),
                                        "--jq", shQuote("[.ahead_by, .behind_by] | @tsv")),
                                  stdout = TRUE, stderr = FALSE))
  if (!length(out)) return(NULL)
  as.integer(strsplit(out, "\t")[[1]])
}

problems <- character()
report <- function(ok, msg) {
  cat(if (ok) "  ok    " else "  DRIFT ", msg, "\n", sep = "")
  if (!ok) problems <<- c(problems, msg)
}

cat("Pinned in R/python.R:", pinned, "\n")
fork_head <- remote_head(fork, paste0("refs/heads/", branch))
report(identical(fork_head, pinned),
       sprintf("%s@%s head is %s", fork, branch, substr(fork_head, 1, 7)))

cmp <- gh_compare(upstream, "main", list(repo = fork, ref = "main"))
if (!is.null(cmp)) {
  report(cmp[2] == 0, sprintf("%s main is %d ahead / %d behind %s main", fork, cmp[1], cmp[2], upstream))
}
cmp <- gh_compare(upstream, "main", list(repo = fork, ref = branch))
if (!is.null(cmp)) {
  report(cmp[2] == 0, sprintf("%s has %d upstream main commit(s) not merged into %s",
                              upstream, cmp[2], branch))
}

if (dir.exists(file.path(local_clone, ".git"))) {
  git <- function(...) system2("git", c("-C", local_clone, ...), stdout = TRUE)
  local_ref <- suppressWarnings(git("rev-parse", "--verify", "--quiet", branch))
  if (length(local_ref)) {
    report(identical(local_ref, fork_head),
           sprintf("local %s in %s is %s (fork: %s)", branch, local_clone,
                   substr(local_ref, 1, 7), substr(fork_head, 1, 7)))
  } else {
    cat("  (local clone has no branch ", branch, ")\n", sep = "")
  }
  dirty <- git("status", "--porcelain")
  cat(sprintf("  info  local clone is on %s at %s, %d uncommitted path(s)\n",
              git("rev-parse", "--abbrev-ref", "HEAD"), substr(git("rev-parse", "HEAD"), 1, 7),
              length(dirty)))
} else {
  cat("  (no local clone at", local_clone, ")\n")
}

if (length(problems)) {
  cat("\nOut of sync. If the Python branch moved, re-run the tests against it and update",
      "`.lmmnn_python_ref` in R/python.R (and NEWS.md).\n")
  quit(status = 1)
}
cat("\nAll in sync.\n")
