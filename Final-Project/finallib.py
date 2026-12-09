import numpy as np

def log_likelihood_ratio(x, mu0, S0, mu1, S1) -> np.ndarray: # works for S0 != S1
    return

def linear_discriminant(x, mu0, mu1, S) -> np.ndarray: # the equal-covariance case
    return (x - 0.5 * (mu1 + mu0)) @ np.linalg.solve(S, mu1 - mu0)

def roc_curve_from_scores(s0, s1) -> tuple[np.ndarray, np.ndarray, float]: # (pfa, pd, auc)
    return

def q_function(x) -> np.ndarray: # from erfc, carried from MP2
    return

def empirical_error_rate(decisions, truth) -> float:
    return