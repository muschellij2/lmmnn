# Python-side management -------------------------------------------------------

# The Python library is pinned to a commit of the `main` branch of
# https://github.com/muschellij2/pylmmnn, the fork's integration branch: it merges the
# stacked PRs (Keras 3 / NumPy 2 fixes, packaging, the LMMNN estimator, the clip
# constraint and crossed-effects GLMM) and contains upstream main. Keep this in sync with that
# branch; `tools/check-python-sync.R` and the `python-sync` workflow compare it
# against the fork and against upstream (gsimchoni/lmmnn).
.lmmnn_python_repo <- "https://github.com/muschellij2/pylmmnn"
.lmmnn_python_ref <- "136fddf90ff18e63885bf5fdbcfb015a7b775c2d"
.lmmnn_python_version <- ">=3.10,<3.13"
.lmmnn_tensorflow <- "tensorflow>=2.16"
# NumPy 2.6.0 (Dec 2026) breaks `import tensorflow` ("'builtin_function_or_method' object
# has no attribute '_tf_api_names'") on Python 3.12; keep below it until TensorFlow supports it.
.lmmnn_numpy_pin <- "numpy<2.6"
# Intel macOS only has TensorFlow 2.16 (numpy < 2); Keras >= 3.16 calls
# np.array(copy=None), which needs numpy >= 2, so model saving breaks there.
.lmmnn_keras_pin <- "keras<3.16; platform_system == 'Darwin' and platform_machine == 'x86_64'"

# populated in .onLoad (lazy: nothing is imported until first use)
.lmmnn_py <- NULL
.keras_py <- NULL

lmmnn_requirement <- function(ref = .lmmnn_python_ref) {
  override <- Sys.getenv("LMMNN_PY_REQUIREMENT", "")
  if (nzchar(override)) return(override)
  sprintf("lmmnn @ git+%s@%s", .lmmnn_python_repo, ref)
}

#' Declare the Python requirements of lmmnn
#'
#' Declares, with [reticulate::py_require()], the Python packages `lmmnn`
#' needs: the `lmmnn` library from GitHub (pinned to the commit this version
#' of the R package was tested against; needs `git`) and TensorFlow (>= 2.16).
#' On Intel macOS, where TensorFlow 2.16 (and so `numpy` < 2) is the latest
#' available, Keras is kept below 3.16, which needs `numpy` 2 to save models.
#' This is called when the package is loaded; nothing is installed until
#' Python is first initialised, and the requirements are ignored if you have
#' selected your own Python environment.
#'
#' @param python_version The Python version (or version constraint) for
#'   reticulate's environment. Defaults to the `LMMNN_PYTHON_VERSION`
#'   environment variable, or `">=3.10,<3.13"` if it is not set (TensorFlow
#'   2.16, the only version on Intel macOS, supports Python up to 3.12).
#' @param ... Further arguments to [reticulate::py_require()].
#' @return The result of [reticulate::py_require()], invisibly.
#' @export
#' @examples
#' \dontrun{
#' py_require_lmmnn(python_version = "3.11")
#' }
py_require_lmmnn <- function(python_version = Sys.getenv("LMMNN_PYTHON_VERSION",
                                                          .lmmnn_python_version),
                             ...) {
  if (!nzchar(python_version)) python_version <- .lmmnn_python_version
  invisible(reticulate::py_require(
    c(lmmnn_requirement(), .lmmnn_tensorflow, .lmmnn_numpy_pin, .lmmnn_keras_pin),
    python_version = python_version,
    ...
  ))
}

.onLoad <- function(libname, pkgname) {
  # Declares requirements for reticulate's ephemeral (uv-managed) environment.
  # Nothing is installed here: provisioning happens only when Python is first
  # initialised, and only if the user has not selected their own environment.
  py_require_lmmnn()
  utils::assignInMyNamespace(".lmmnn_py", reticulate::import("lmmnn", delay_load = TRUE, convert = FALSE))
  utils::assignInMyNamespace(".keras_py", reticulate::import("keras", delay_load = TRUE, convert = FALSE))
  invisible()
}

#' Is the Python lmmnn library available?
#'
#' Checks whether the Python `lmmnn` module (and hence TensorFlow) can be
#' imported. By default this does **not** start Python: initialising Python
#' through reticulate's ephemeral environment can download TensorFlow
#' (hundreds of MB), which must not happen as a side effect of, e.g., running
#' package checks. Python is initialised only if it is already running, if
#' `initialize = TRUE`, or if the environment variable `LMMNN_TEST_PYTHON` is
#' `"true"` (used by the test suite and continuous integration).
#'
#' @param initialize Logical; allow initialising Python (and provisioning the
#'   environment declared with [reticulate::py_require()]) to answer.
#' @return `TRUE` or `FALSE`.
#' @export
#' @examples
#' lmmnn_available()
lmmnn_available <- function(initialize = FALSE) {
  allowed <- isTRUE(initialize) ||
    reticulate::py_available(initialize = FALSE) ||
    isTRUE(as.logical(Sys.getenv("LMMNN_TEST_PYTHON", "false")))
  if (!allowed) return(FALSE)
  tryCatch(reticulate::py_module_available("lmmnn"), error = function(e) FALSE)
}

#' Install the Python lmmnn library into an environment of your own
#'
#' Most users do not need this: with reticulate (>= 1.41) the package declares
#' its Python requirements with [reticulate::py_require()] and an ephemeral
#' environment is provisioned on first use. Use `install_lmmnn()` if you manage
#' your own virtualenv or conda environment; then select it with
#' [reticulate::use_virtualenv()] / [reticulate::use_condaenv()] (or the
#' `RETICULATE_PYTHON` environment variable) *before* Python is initialised.
#'
#' @param envname Name of (or path to) the environment to install into.
#' @param method Installation method, passed to [reticulate::py_install()].
#' @param ref Git reference (commit, branch or tag) of the Python package to
#'   install. Defaults to the commit this version of the R package was tested
#'   against.
#' @param tensorflow Requirement string for TensorFlow.
#' @param ... Further arguments to [reticulate::py_install()].
#' @return Invisibly, the result of [reticulate::py_install()].
#' @export
#' @examples
#' \dontrun{
#' install_lmmnn(envname = "r-lmmnn")
#' reticulate::use_virtualenv("r-lmmnn")
#' }
install_lmmnn <- function(envname = "r-lmmnn", method = "auto",
                          ref = .lmmnn_python_ref,
                          tensorflow = .lmmnn_tensorflow, ...) {
  invisible(reticulate::py_install(
    c(lmmnn_requirement(ref), tensorflow, .lmmnn_numpy_pin, .lmmnn_keras_pin),
    envname = envname, method = method, pip = TRUE, ...
  ))
}

check_python <- function() {
  if (!reticulate::py_module_available("lmmnn")) {
    stop("The Python module 'lmmnn' is not available. With reticulate >= 1.41 it ",
         "is provisioned automatically; if you selected your own Python ",
         "environment, run install_lmmnn() into it.", call. = FALSE)
  }
  invisible(TRUE)
}

py_is_live <- function(x) {
  !is.null(x) && inherits(x, "python.builtin.object") && !reticulate::py_is_null_xptr(x)
}

# explicit conversion of convert = FALSE objects
pyr <- function(x) reticulate::py_to_r(x)
py_none_or <- function(x, f = identity) {
  v <- pyr(x)
  if (is.null(v)) NULL else f(v)
}
