import numpy as np

def log_likelihood_ratio(x, mu0, S0, mu1, S1) -> ndarray: # works for S0 != S1
    return

def linear_discriminant(x, mu0, mu1, S) -> ndarray: # the equal-covariance case
    return

def roc_curve_from_scores(s0, s1) -> (pfa, pd, auc):
    return

def q_function(x) -> ndarray: # from erfc, carried from MP2
    return

def empirical_error_rate(decisions, truth) -> float:
    return