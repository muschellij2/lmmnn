# GLMM simulation results

Output of `LMMNN_TEST_PYTHON=true Rscript tools/sim-glmm.R 10` (10 replicates
per scenario; design in the script's header) with the code of commit `535b099`,
pylmmnn `5236fa7`, on Intel macOS (Python 3.12,
TensorFlow 2.16.2, Keras 3.15.1). Entries are means over replicates with Monte
Carlo standard errors in parentheses. `glmer_true_f` is glmer with the true
f(X) as an offset: the full-data Laplace estimate that `refit_variances`
targets, used as a reference (it is itself an estimate). `glmer` reported no
convergence problems or singular fits.

```
 scenario       group true method          reps est           est_minus_true
 single         a     1.0  lmmnn           10   0.870 (0.022) -0.130 (0.022)
 single         a     1.0  glmer_true_f    10   1.015 (0.058) 0.015 (0.058) 
 single         a     1.0  glmer_linear    10   0.875 (0.049) -0.125 (0.049)
 crossed        a     1.0  lmmnn           10   1.053 (0.066) 0.053 (0.066) 
 crossed        a     1.0  lmmnn_minibatch 10   1.005 (0.042) 0.005 (0.042) 
 crossed        a     1.0  glmer_true_f    10   1.037 (0.067) 0.037 (0.067) 
 crossed        a     1.0  glmer_linear    10   0.894 (0.057) -0.106 (0.057)
 crossed        b     0.5  lmmnn           10   0.509 (0.032) 0.009 (0.032) 
 crossed        b     0.5  lmmnn_minibatch 10   0.477 (0.040) -0.023 (0.040)
 crossed        b     0.5  glmer_true_f    10   0.503 (0.032) 0.003 (0.032) 
 crossed        b     0.5  glmer_linear    10   0.438 (0.026) -0.062 (0.026)
 small_b        a     1.0  lmmnn           10   1.074 (0.063) 0.074 (0.063) 
 small_b        a     1.0  lmmnn_minibatch 10   1.067 (0.049) 0.067 (0.049) 
 small_b        a     1.0  glmer_true_f    10   1.050 (0.062) 0.050 (0.062) 
 small_b        a     1.0  glmer_linear    10   0.904 (0.053) -0.096 (0.053)
 small_b        b     0.1  lmmnn           10   0.110 (0.013) 0.010 (0.013) 
 small_b        b     0.1  lmmnn_minibatch 10   0.177 (0.068) 0.077 (0.068) 
 small_b        b     0.1  glmer_true_f    10   0.109 (0.013) 0.009 (0.013) 
 small_b        b     0.1  glmer_linear    10   0.093 (0.012) -0.007 (0.012)
 large_clusters a     1.0  lmmnn           10   0.890 (0.146) -0.110 (0.146)
 large_clusters a     1.0  glmer_true_f    10   0.844 (0.200) -0.156 (0.200)
 large_clusters a     1.0  glmer_linear    10   0.737 (0.175) -0.263 (0.175)
 est_minus_glmer_true_f cor_b         mae_b         zero_b auc           notes
 -0.145 (0.052)         0.915 (0.004) 0.350 (0.012) 0      0.747 (0.008)  0   
                        0.935 (0.003) 0.293 (0.008) 0      0.755 (0.008)  0   
 -0.140 (0.010)         0.932 (0.004) 0.305 (0.009) 0      0.714 (0.006)  0   
 0.015 (0.007)          0.957 (0.004) 0.246 (0.012) 0      0.798 (0.005)  0   
 -0.032 (0.030)                                                           0   
                        0.957 (0.004) 0.243 (0.011) 0      0.800 (0.005)  0   
 -0.143 (0.012)         0.955 (0.004) 0.259 (0.011) 0      0.762 (0.006)  0   
 0.006 (0.003)          0.945 (0.004) 0.213 (0.014) 0      0.798 (0.005)  0   
 -0.026 (0.025)                                                           0   
                        0.946 (0.004) 0.213 (0.013) 0      0.800 (0.005)  0   
 -0.064 (0.008)         0.942 (0.003) 0.222 (0.013) 0      0.762 (0.006)  0   
 0.025 (0.005)          0.965 (0.002) 0.218 (0.007) 0      0.771 (0.004)  0   
 0.018 (0.042)                                                            0   
                        0.964 (0.002) 0.217 (0.006) 0      0.774 (0.004)  0   
 -0.146 (0.010)         0.960 (0.002) 0.239 (0.007) 0      0.729 (0.005)  0   
 0.001 (0.001)          0.796 (0.023) 0.150 (0.007) 0      0.771 (0.004)  0   
 0.068 (0.062)                                                            0   
                        0.798 (0.023) 0.148 (0.007) 0      0.774 (0.004)  0   
 -0.016 (0.002)         0.789 (0.025) 0.149 (0.008) 0      0.729 (0.005)  0   
 0.047 (0.190)          0.990         0.785 (0.106) 39     0.648 (0.013) 10   
                        0.999 (0.000) 0.478 (0.099) 0      0.749 (0.016)  0   
 -0.107 (0.027)         0.999 (0.000) 0.481 (0.098) 0      0.683 (0.021)  0   
```

What these 10 replicates support (differences of about 2 SE or more), and what
they do not:

- **Crossed factors, variances.** lmmnn with the refit is within 0.001 to
  0.025 of `glmer_true_f` on average, with replicate-to-replicate SDs of 0.003
  to 0.02. Its error against the true variance is not distinguishable from 0
  (largest 0.074, SE 0.063), but with SEs of 0.01 to 0.07 only biases larger
  than roughly 0.13 (2 SE) could have been detected.
- **Training-only ("minibatch") variances.** Their mean errors against the
  truth and against `glmer_true_f` are also not distinguishable from 0. They
  are much noisier: the SD of their difference from `glmer_true_f` across
  replicates is 0.08 to 0.20, against 0.003 to 0.02 after the refit. These
  replicates therefore show that the refit removes noise, not that the
  training-only estimates are biased.
- **Crossed factors, prediction.** Random-effect correlations, mean absolute
  errors and test AUC match `glmer_true_f`; AUC is higher than `glmer` with a
  linear f (0.798 vs 0.762, 0.771 vs 0.729), as expected when f is non-linear.
- **Single factor (about 40 rows per cluster).** lmmnn's variance is lower than
  `glmer_true_f`'s by 0.145 (SE 0.052), its random effects correlate less with
  the truth (0.915 vs 0.935, SEs 0.004 and 0.003) and have a larger mean
  absolute error (0.350 vs 0.293) than `glmer_true_f`, and than even `glmer`
  with a misspecified linear f (0.932 and 0.305).
- **Single factor, large clusters (4 clusters of 3000 rows).** 39 of the 40
  predicted random effects were exactly 0 and lmmnn warned in all 10
  replicates; mean absolute error 0.785 vs 0.478 for `glmer_true_f`, and test
  AUC 0.648, below `glmer` with a linear f (0.683). With 4 clusters the
  variance estimates are too noisy to compare.

Both single-factor problems come from pylmmnn's 5-point Gauss-Hermite
prediction of the random effects (see NEWS, "Known issue").
