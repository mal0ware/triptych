"""Delta and vega by finite difference, pathwise and likelihood ratio."""

from __future__ import annotations

import math

import numpy as np
import pytest

from triptych import black_scholes
from triptych.greek_estimators import METHODS, delta_samples, vega_samples
from triptych.option import Option

PUT = Option(spot=40.0, strike=40.0, rate=0.06, vol=0.2, maturity=1.0, kind="put")
CALL = PUT.with_(kind="call", spot=44.0)
N = 400_000


@pytest.mark.parametrize("option", [PUT, CALL])
@pytest.mark.parametrize("method", METHODS)
def test_each_estimator_matches_the_formula(option: Option, method: str) -> None:
    z = np.random.default_rng(3).standard_normal(N)
    exact = black_scholes.greeks(option)
    for samples, true in ((delta_samples, exact.delta), (vega_samples, exact.vega)):
        x = samples(option, z, method)
        se = x.std(ddof=1) / math.sqrt(N)
        # Four standard errors, plus the O(h^2) bias of a 1% bump for the finite difference.
        assert abs(x.mean() - true) < 4 * se + 1e-3 * abs(true)


def test_likelihood_ratio_has_the_largest_variance() -> None:
    z = np.random.default_rng(5).standard_normal(N)
    for samples in (delta_samples, vega_samples):
        var = {m: samples(PUT, z, m).var() for m in METHODS}
        assert var["likelihood_ratio"] > 3.0 * var["pathwise"]
        assert var["likelihood_ratio"] > 3.0 * var["finite_difference"]


def test_finite_difference_variance_tends_to_the_pathwise_variance() -> None:
    # The payoff is continuous, so with common random numbers the central difference
    # of each path tends to the pathwise derivative as the bump shrinks.
    z = np.random.default_rng(7).standard_normal(N)
    pathwise = delta_samples(PUT, z, "pathwise").var()
    gaps = [
        abs(delta_samples(PUT, z, "finite_difference", rel_bump=b).var() - pathwise)
        for b in (0.01, 0.001, 0.0001)
    ]
    assert gaps[0] > gaps[1] > gaps[2]
    assert gaps[2] < 1e-3 * pathwise


def test_finite_difference_matches_pathwise_on_every_path_away_from_the_strike() -> None:
    # For a path that ends in the money under both bumps the payoff is linear in S_0,
    # so the central difference equals the pathwise derivative exactly.
    z = np.random.default_rng(9).standard_normal(1000)
    fd = delta_samples(PUT, z, "finite_difference", rel_bump=1e-4)
    pw = delta_samples(PUT, z, "pathwise")
    far = np.abs(np.log(40.0) - np.log(PUT.spot) - (0.06 - 0.02) - 0.2 * z) > 0.01
    np.testing.assert_allclose(fd[far], pw[far], rtol=1e-6, atol=1e-12)


def test_unknown_method_is_rejected() -> None:
    with pytest.raises(ValueError):
        delta_samples(PUT, np.zeros(2), "other")
    with pytest.raises(ValueError):
        vega_samples(PUT, np.zeros(2), "other")
