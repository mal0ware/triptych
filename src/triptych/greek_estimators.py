"""Delta and vega by three Monte Carlo estimators, with measured variance.

Added 2026-12-16 as a robustness check. Each function returns one sample per
simulated path, so the variance per payoff is the sample variance of the
returned array. All three use the same standard normal draws ``z`` and no
antithetic paths, so the comparison is between estimators alone.

With D = exp(-rT), w = +1 for a call and -1 for a put, I the indicator that the
option finishes in the money, and S_T = S_0 exp((r - sigma^2/2) T + sigma sqrt(T) Z):

Finite difference (bump and revalue with common random numbers, central):

    delta = D (f(S_T(S_0 + h)) - f(S_T(S_0 - h))) / (2h)
    vega  = D (f(S_T(sigma + k)) - f(S_T(sigma - k))) / (2k)

Pathwise (Broadie and Glasserman, 1996, the same formulas as greeks.py):

    delta = D w I S_T / S_0
    vega  = D w I S_T (sqrt(T) Z - sigma T)

Likelihood ratio (Broadie and Glasserman, 1996): the payoff times the score of
the density of S_T in the parameter,

    delta = D f(S_T) Z / (S_0 sigma sqrt(T))
    vega  = D f(S_T) ((Z^2 - 1) / sigma - sqrt(T) Z)

The pathwise and likelihood-ratio estimators are unbiased. The finite
difference is biased by O(h^2). Because the payoff is continuous, with common
random numbers its per-path samples converge to the pathwise ones as h shrinks,
and so does its variance. (A discontinuous payoff, such as a digital, would
make the variance grow like 1/h instead.)
"""

from __future__ import annotations

import math

import numpy as np

from triptych.monte_carlo import terminal_prices
from triptych.option import FloatArray, Option

METHODS = ("finite_difference", "pathwise", "likelihood_ratio")


def delta_samples(option: Option, z: FloatArray, method: str, rel_bump: float = 0.01) -> FloatArray:
    """Per-path delta samples."""
    disc = math.exp(-option.rate * option.maturity)
    root_t = math.sqrt(option.maturity)
    if method == "finite_difference":
        h = option.spot * rel_bump
        up = option.payoff(terminal_prices(option.with_(spot=option.spot + h), z))
        dn = option.payoff(terminal_prices(option.with_(spot=option.spot - h), z))
        out: FloatArray = disc * (up - dn) / (2.0 * h)
        return out
    s_t = terminal_prices(option, z)
    payoff = option.payoff(s_t)
    if method == "pathwise":
        out = disc * option.sign * np.where(payoff > 0.0, s_t, 0.0) / option.spot
        return out
    if method == "likelihood_ratio":
        out = disc * payoff * z / (option.spot * option.vol * root_t)
        return out
    raise ValueError(f"unknown method {method!r}")


def vega_samples(option: Option, z: FloatArray, method: str, rel_bump: float = 0.01) -> FloatArray:
    """Per-path vega samples."""
    disc = math.exp(-option.rate * option.maturity)
    root_t = math.sqrt(option.maturity)
    if method == "finite_difference":
        k = option.vol * rel_bump
        up = option.payoff(terminal_prices(option.with_(vol=option.vol + k), z))
        dn = option.payoff(terminal_prices(option.with_(vol=option.vol - k), z))
        out: FloatArray = disc * (up - dn) / (2.0 * k)
        return out
    s_t = terminal_prices(option, z)
    payoff = option.payoff(s_t)
    if method == "pathwise":
        slope = option.sign * np.where(payoff > 0.0, s_t, 0.0)
        out = disc * slope * (root_t * z - option.vol * option.maturity)
        return out
    if method == "likelihood_ratio":
        out = disc * payoff * ((z * z - 1.0) / option.vol - root_t * z)
        return out
    raise ValueError(f"unknown method {method!r}")
