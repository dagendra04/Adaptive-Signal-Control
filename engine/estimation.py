"""Statistical engine: MLE, MAP, Mahalanobis, moments, AIC/BIC (PRML Modules 1-5)."""
import numpy as np
import pandas as pd
from scipy import stats
from .decision import PRIOR_A, PRIOR_B

LANES = ["N", "S", "E", "W"]


def window_counts(arr, w=5):
    """Sum per-second arrivals into w-second windows -> (windows, 4)."""
    n = (len(arr) // w) * w
    return arr[:n].reshape(-1, w, arr.shape[1]).sum(axis=1)


def mle_map(arr):
    """MLE = sample mean; MAP = Gamma prior posterior mean (per lane, veh/s)."""
    arr = np.asarray(arr, float)
    mle = arr.mean(axis=0)
    map_ = (PRIOR_A + arr.sum(axis=0)) / (PRIOR_B + len(arr))
    return pd.DataFrame({"MLE λ̂": mle, "MAP λ̂": map_}, index=LANES)


def mahalanobis(X):
    """Mean, covariance and squared Mahalanobis distance of each window."""
    X = np.asarray(X, float)
    mu = X.mean(axis=0)
    S = np.cov(X, rowvar=False) + 1e-6 * np.eye(X.shape[1])
    Si = np.linalg.pinv(S)
    d = X - mu
    d2 = np.einsum("ij,jk,ik->i", d, Si, d)
    return mu, S, d2


def moments(arr):
    arr = np.asarray(arr, float)
    return pd.DataFrame(
        {"Skewness": stats.skew(arr, axis=0), "Excess kurtosis": stats.kurtosis(arr, axis=0)},
        index=LANES,
    )


def model_comparison(arr):
    """Poisson (k=4), Negative binomial (k=8), Gaussian (k=8), one set per lane."""
    arr = np.asarray(arr, float)
    n = arr.size
    m = arr.mean(axis=0)
    v = arr.var(axis=0, ddof=1)

    ll_p = stats.poisson.logpmf(arr, m).sum()

    vv = np.maximum(v, m * 1.001 + 1e-6)     # NB needs overdispersion
    p = m / vv
    r = m * p / (1 - p)
    ll_nb = stats.nbinom.logpmf(arr, r, p).sum()

    sd = arr.std(axis=0, ddof=0) + 1e-9
    ll_g = stats.norm.logpdf(arr, m, sd).sum()

    rows = [("Poisson", 4, ll_p), ("Negative binomial", 8, ll_nb), ("Gaussian", 8, ll_g)]
    return pd.DataFrame(
        [{"Model": name, "k": k, "lnL": ll, "AIC": 2 * k - 2 * ll,
          "BIC": k * np.log(n) - 2 * ll} for name, k, ll in rows]
    )
