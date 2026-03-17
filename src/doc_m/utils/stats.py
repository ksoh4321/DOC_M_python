import numpy as np
from scipy.stats import gamma, beta

def est_gamma_params(mu, var):
    """
    Estimate gamma parameters alpha and beta based on mean (mu) and variance (var).
    Refactored from estGammaParams in R.
    """
    scale = var / mu
    shape = mu / scale
    return {'shape': shape, 'scale': scale}

def est_beta_params(mu, var):
    """
    Estimate beta parameters alpha and beta based on mean (mu) and variance (var).
    Refactored from estBetaParams in R.
    """
    alpha = ((1 - mu) / var - 1 / mu) * mu ** 2
    beta_param = alpha * (1 / mu - 1)
    return {'a': alpha, 'b': beta_param}

def draw_gamma(n_sim, mu, se):
    """
    Draw n_sim samples from a gamma distribution with given mean and standard error.
    """
    params = est_gamma_params(mu, se**2)
    # scipy.stats.gamma uses shape and scale
    return gamma.rvs(a=params['shape'], scale=params['scale'], size=n_sim)

def draw_beta(n_sim, mu, se):
    """
    Draw n_sim samples from a beta distribution with given mean and standard error.
    """
    params = est_beta_params(mu, se**2)
    # scipy.stats.beta uses a and b
    return beta.rvs(a=params['a'], b=params['b'], size=n_sim)

def multi_yr_risk_to_annual_prob(time, risk):
    """
    Convert multi-year risk to annual probability.
    Refactored from Multi_yr_Risk_to_annual_prob in R.
    """
    # Protect against log(0) or risk >= 1
    risk = np.clip(risk, 1e-10, 1 - 1e-10)
    annual_rate = -(1.0 / time) * np.log(1.0 - risk)
    annual_prob = 1.0 - np.exp(-annual_rate)
    return annual_prob
