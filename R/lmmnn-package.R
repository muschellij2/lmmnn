#' lmmnn: Random Effects in Deep Neural Networks
#'
#' R interface to the Python `lmmnn` library (Simchoni and Rosset, 2023),
#' which fits a dense neural network f(X) jointly with the variance
#' components of a mixed model by minimising the mixed-model negative
#' log-likelihood, then predicts the random effects (by BLUP for Gaussian
#' models; by conditional modes for binomial, Poisson and negative binomial
#' ones).
#'
#' Main entry points: [lmmnn()] (formula interface), [lmmnn_fit()] (matrix
#' interface), [lmmnn_control()]; methods [VarCorr()][VarCorr.lmmnn],
#' [ranef()][ranef.lmmnn], [predict()][predict.lmmnn],
#' [summary()][summary.lmmnn], [confint()][confint.lmmnn], [plot()][plot.lmmnn],
#' [lmmnn_diagnostics()]; Python helpers
#' [lmmnn_available()], [install_lmmnn()]; persistence [save_lmmnn()].
#'
#' @references Simchoni, G. and Rosset, S. (2023). Integrating Random Effects
#'   in Deep Neural Networks. *Journal of Machine Learning Research*,
#'   24(156), 1--57. <https://jmlr.org/papers/v24/22-0501.html>
#' @keywords internal
#' @importFrom stats confint family fitted formula nobs predict residuals
#' @importFrom graphics plot
"_PACKAGE"
