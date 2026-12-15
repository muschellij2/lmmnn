# Re-knit the vignette source (needs Python + the lmmnn Python module).
# Run from the package root:  Rscript tools/precompute-vignette.R
# R CMD build then uses the precomputed vignettes/lmmnn.Rmd, so neither
# building nor checking the package needs Python.
stopifnot(file.exists("DESCRIPTION"))
devtools::load_all(".", quiet = TRUE)
if (!lmmnn_available(initialize = TRUE)) stop("Python lmmnn is not available")
old <- setwd("vignettes")
on.exit(setwd(old))
knitr::knit("lmmnn.Rmd.orig", output = "lmmnn.Rmd")
