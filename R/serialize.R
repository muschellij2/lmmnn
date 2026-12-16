# Serialization ---------------------------------------------------------------
#
# Everything estimated is copied into R at fit time. The only thing that needs
# Python afterwards is evaluating the network f(X); its trained weights are
# kept as the bytes of a `.keras` archive (`weights_raw`), so a fitted object
# survives saveRDS()/readRDS() and the Keras model is rebuilt on first use.

keras_to_raw <- function(model) {
  tmp <- tempfile(fileext = ".keras")
  on.exit(unlink(tmp), add = TRUE)
  model$save(tmp)
  readBin(tmp, "raw", file.size(tmp))
}

keras_from_raw <- function(bytes) {
  tmp <- tempfile(fileext = ".keras")
  on.exit(unlink(tmp), add = TRUE)
  writeBin(bytes, tmp)
  .keras_py$models$load_model(tmp, compile = FALSE)
}

has_live_network <- function(object) {
  !is.null(object$cache) && is.environment(object$cache) &&
    py_is_live(object$cache$fixed_model)
}

# The Keras model for f(X), restored from the stored weights if necessary.
get_fixed_model <- function(object) {
  if (has_live_network(object)) return(object$cache$fixed_model)
  if (is.null(object$weights_raw)) {
    stop("The Python network of this lmmnn model is not available (it was fitted ",
         "with keep_weights = FALSE and then saved/re-loaded, or Python was ",
         "restarted). Refit the model.", call. = FALSE)
  }
  check_python()
  model <- keras_from_raw(object$weights_raw)
  if (is.null(object$cache) || !is.environment(object$cache)) {
    # cannot persist in the caller's object; still usable for this call
    return(model)
  }
  object$cache$fixed_model <- model
  model
}

# Feature matrix as sent to Keras. With no covariates, one all-zero column:
# TensorFlow's oneDNN kernels (Linux/Windows x86) cannot build a dense layer
# with zero inputs and abort the process; a zero column leaves f(X) = bias.
# Missing values are replaced by 0 (oneDNN's ReLU does not propagate NaN);
# the caller sets those rows to NA.
keras_features <- function(X) {
  if (!ncol(X)) X <- matrix(0, nrow(X), 1)
  X[is.na(X)] <- 0
  np <- reticulate::import("numpy", convert = FALSE)
  np$asarray(unname(X), dtype = "float32")
}

# f(X) for an already-scaled feature matrix, on the link scale.
predict_f_scaled <- function(object, X) {
  n <- nrow(X)
  if (!n) return(numeric())
  model <- get_fixed_model(object)
  bs <- max(object$control$batch_size, 1024L)
  out <- model$predict(keras_features(X), batch_size = as.integer(bs), verbose = 0L)
  out <- as.numeric(pyr(out)) + object$y_center
  out[rowSums(is.na(X)) > 0] <- NA
  out
}

#' Save and load fitted lmmnn models
#'
#' A fitted `"lmmnn"` object holds a reference to a Python object, which does
#' not survive [saveRDS()]. The object therefore also keeps all estimates in
#' R plus the trained network weights (unless fitted with
#' `keep_weights = FALSE`), so plain `saveRDS()`/`readRDS()` already work;
#' after re-loading, the network is rebuilt in Python on first use.
#' `save_lmmnn()` additionally makes sure weights are stored (taking them from
#' the live Python model if needed), and `load_lmmnn()` can rebuild the
#' network immediately.
#'
#' Predictions from a re-loaded model are identical to those of the original
#' (up to floating point), provided the Python `lmmnn`/Keras versions can read
#' the saved `.keras` archive.
#'
#' @param object A fitted `"lmmnn"` object.
#' @param file Path of the `.rds` file.
#' @param restore Logical; rebuild the Python network now (requires Python)
#'   rather than on first prediction.
#' @param ... Passed to [saveRDS()].
#' @return `save_lmmnn()` returns `file` invisibly; `load_lmmnn()` returns the
#'   `"lmmnn"` object.
#' @export
#' @examples
#' \dontrun{
#' f <- tempfile(fileext = ".rds")
#' save_lmmnn(fit, f)
#' fit2 <- load_lmmnn(f)
#' all.equal(predict(fit, d), predict(fit2, d))
#' }
save_lmmnn <- function(object, file, ...) {
  stopifnot(inherits(object, "lmmnn"))
  if (is.null(object$weights_raw)) {
    if (!has_live_network(object)) {
      stop("This model has no stored weights and no live Python network; ",
           "it cannot be saved in a usable form.", call. = FALSE)
    }
    object$weights_raw <- keras_to_raw(object$cache$fixed_model)
  }
  saveRDS(object, file, ...)
  invisible(file)
}

#' @rdname save_lmmnn
#' @export
load_lmmnn <- function(file, restore = FALSE) {
  object <- readRDS(file)
  if (!inherits(object, "lmmnn")) stop("`file` does not contain an lmmnn model.", call. = FALSE)
  object$cache <- new.env(parent = emptyenv())
  if (restore) get_fixed_model(object)
  object
}
