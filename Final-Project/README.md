# Final Project

## RNG Seed:

268567702 - drawn 2026-12-09, do not change

## Total Run Time:

Part 1: 14.076 seconds # done 2026-12-09
Part 2: 05.288 seconds # done 2026-12-09

## Functions:

### > `log_likelihood_ratio(x, mu0, S0, mu1, S1) -> np.ndarray`
- Returns a weighted value indicating which statistical model best explains the given data, x.
________

### > `linear_discriminant(x, mu0, mu1, S) -> np.ndarray`
- Computes the linear discriminant score for classifying a point x between class 0 (mean $\mu _{0}$) and class 1 (mean $\mu _{1}$) when both classes share the same covariance matrix S.
________

### > `roc_curve_from_scores(s0, s1) -> tuple[np.ndarray, np.ndarray, float]`
- Computes the Receiver Operating Characteristic (ROC) curve and its Area Under the Curve (AUC) directly from two 1D score arrays, along with false alarm and detection probabilities.
________

### > `q_function(x) -> np.ndarray`
- Returns the Gaussian tail probability
________

### > `empirical_error_rate(decisions, truth) -> float`
- Finds the percentage of times that a decision was false.
________

## What each member did:
Alejandra A.
- Part 2
  - Track B: Implement a Paper chosen
  - Paper chosen: R. A. Fisher (1936), The Use of Multiple Measurements in Taxonomic Problems. 

Helena M.
- Part 1:
  - Step 2
  - Step 3

Marie J.
- Part 1:
  - Step 4
  - Bonus D

Nathan Z.
- Functions
- Part 1:
  - Step 1
  - Step 5
  - Bonus A
