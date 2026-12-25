"""Bayesian extend-vs-switch decision (PRML Module 6).

Arrival counts per green/waiting axis get a Gamma(a, b) posterior on the rate.
Over the horizon H the posterior predictive is Negative Binomial, so the
expected loss is computed exactly (no Monte Carlo).
"""
import numpy as np
from scipy.stats import nbinom

PRIOR_A, PRIOR_B = 1.0, 3.0    # Gamma prior on lambda (veh/s per axis)
H = 15                         # forecast horizon (s)
CLEAR = 3                      # amber clearing on a switch (s)
EXTEND = 5                     # extension step (s)
SAT_AXIS = 1.0                 # discharge of a green axis (2 lanes x 0.5 veh/s)
LOW, HIGH = 3, 8               # waiting-side pressure thresholds (vehicles)
SW_PENALTY = 0.5               # lost-time cost: vehicles stopped during clearing, tuned on 36 runs
_K = np.arange(120)            # support for expectations


def predictive(hist):
    """Posterior predictive of axis arrivals over H seconds."""
    h = np.asarray(hist, float)
    a = PRIOR_A + h.sum()
    b = PRIOR_B + len(h)
    return nbinom(a, b / (b + H))   # mean = a * H / b


def excess(q, s, dist):
    """E[max(0, q + K - s)] where K ~ predictive distribution."""
    return float(np.sum(dist.pmf(_K) * np.maximum(0.0, q + _K - s)))


def decide(qax, hist, green, waited, force=False):
    """Return expected losses and the chosen action.

    qax    : queue per axis, {"NS": int, "EW": int}
    hist   : last arrivals per axis, {"NS": [...], "EW": [...]}
    green  : axis that is green now
    waited : seconds since each axis was last green
    force  : True when max green is reached (switch is mandatory)
    """
    wait_ax = "EW" if green == "NS" else "NS"
    qg, qw = qax[green], qax[wait_ax]
    dg, dw = predictive(hist[green]), predictive(hist[wait_ax])
    ww = 1 + waited[wait_ax] / 20          # fairness: long-waiting axis weighs more

    loss_ext = excess(qg, SAT_AXIS * EXTEND, dg) + ww * excess(qw, 0, dw)
    loss_sw = excess(qg, 0, dg) + ww * excess(qw, SAT_AXIS * (H - CLEAR), dw)
    loss_sw += SW_PENALTY * CLEAR * (qg + qw)   # every switch stops both axes

    p_high = float(dw.sf(HIGH - qw))       # P(qw + K > HIGH)
    p_low = float(dw.cdf(LOW - qw))        # P(qw + K <= LOW)
    p_med = max(0.0, 1 - p_high - p_low)

    decision = "switch" if force else ("extend" if loss_ext <= loss_sw else "switch")
    return {
        "loss_ext": loss_ext,
        "loss_sw": loss_sw,
        "p_low": p_low,
        "p_med": p_med,
        "p_high": p_high,
        "forecast_wait": qw + dw.mean(),
        "green_left": max(0.0, qg + dg.mean() - SAT_AXIS * EXTEND),
        "decision": decision,
    }
