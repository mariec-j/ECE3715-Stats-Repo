import numpy as np
from scipy import special

def log_likelihood_ratio(x, mu0, S0, mu1, S1) -> np.ndarray: # works for S0 != S1
    return 0.5 * (np.linalg.slogdet(S0)[1] - np.linalg.slogdet(S1)[1] +
                  np.sum((x - mu0) * np.linalg.solve(S0, (x - mu0).T).T - (x - mu1) * np.linalg.solve(S1, (x - mu1).T).T, axis = -1))

def linear_discriminant(x, mu0, mu1, S) -> np.ndarray: # the equal-covariance case
    return (x - 0.5 * (mu1 + mu0)) @ np.linalg.solve(S, mu1 - mu0)

def roc_curve_from_scores(s0, s1) -> tuple[np.ndarray, np.ndarray, float]: # (pfa, pd, auc)
    return

def q_function(x) -> np.ndarray: # from erfc, carried from MP2
    return 0.5 * special.erfc(x / np.sqrt(2.0))

def empirical_error_rate(decisions, truth) -> float:
    return float(np.mean(decisions != truth))