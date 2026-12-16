"""Delta and vega by finite difference, pathwise and likelihood ratio, with variance.

    uv run python scripts/greek_estimators.py [--fast]

Writes ``results/greek_estimators.csv`` and ``results/greek_estimators.md`` (or
``results-fast/`` with ``--fast``). Seeded; no data files and no network.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import numpy as np

from triptych import black_scholes
from triptych.experiments import BASE
from triptych.greek_estimators import METHODS, delta_samples, vega_samples

ROOT = Path(__file__).resolve().parents[1]
SPOTS = (36.0, 40.0, 44.0)
BUMPS = (0.01, 0.001)
SEED = 20261216


def rows(n_payoffs: int, reps: int, rep_size: int) -> list[dict[str, object]]:
    """One row per spot, greek, method and bump."""
    out: list[dict[str, object]] = []
    for spot in SPOTS:
        option = BASE.with_(spot=spot)
        exact = black_scholes.greeks(option)
        for greek, fn, true in (
            ("delta", delta_samples, exact.delta),
            ("vega", vega_samples, exact.vega),
        ):
            for method in METHODS:
                for bump in BUMPS if method == "finite_difference" else (None,):
                    kw = {} if bump is None else {"rel_bump": bump}
                    rng = np.random.default_rng([SEED, int(spot)])
                    x = fn(option, rng.standard_normal(n_payoffs), method, **kw)
                    var = float(x.var(ddof=1))
                    se = math.sqrt(var / n_payoffs)
                    # Independent repeats at a small size: the spread of the estimate itself.
                    rep_rng = np.random.default_rng([SEED, int(spot), 1])
                    est = np.array(
                        [
                            fn(option, rep_rng.standard_normal(rep_size), method, **kw).mean()
                            for _ in range(reps)
                        ]
                    )
                    out.append(
                        {
                            "spot": spot,
                            "greek": greek,
                            "method": method,
                            "rel_bump": bump if bump is not None else float("nan"),
                            "exact": true,
                            "estimate": float(x.mean()),
                            "std_error": se,
                            "error_in_se": (float(x.mean()) - true) / se,
                            "variance_per_payoff": var,
                            "repeat_rmse": float(np.sqrt(np.mean((est - true) ** 2))),
                            "repeat_variance_times_n": float(est.var(ddof=1) * rep_size),
                            "payoffs": n_payoffs,
                        }
                    )
    return out


def markdown(table: list[dict[str, object]], n_payoffs: int, reps: int, rep_size: int) -> str:
    """Format the table as markdown."""
    lines = [
        "# Delta and vega by three Monte Carlo estimators",
        "",
        f"European put, strike 40, rate 6%, volatility 20%, one year. {n_payoffs:,} payoffs per",
        "estimate, no antithetic paths, common random numbers across bumps. Variance is per",
        f"payoff. Repeat RMSE is over {reps} independent estimates of {rep_size:,} payoffs each,",
        "against the Black-Scholes value.",
        "",
        "| Spot | Greek | Method | Bump | Exact | Estimate | Error, in SE | Variance per payoff "
        "| Repeat RMSE |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in table:
        rel_bump = r["rel_bump"]
        assert isinstance(rel_bump, float)
        bump = "" if math.isnan(rel_bump) else f"{rel_bump:.1%}"
        method = str(r["method"]).replace("_", " ")
        lines.append(
            f"| {r['spot']:.0f} | {r['greek']} | {method} | {bump} | {r['exact']:.6f} "
            f"| {r['estimate']:.6f} | {r['error_in_se']:+.1f} | {r['variance_per_payoff']:.4g} "
            f"| {r['repeat_rmse']:.4g} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    """Run the comparison and write the CSV and markdown."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--fast", action="store_true")
    args = parser.parse_args()
    n_payoffs, reps, rep_size = (20_000, 20, 2_000) if args.fast else (2_000_000, 400, 10_000)
    out = ROOT / ("results-fast" if args.fast else "results")
    out.mkdir(parents=True, exist_ok=True)
    table = rows(n_payoffs, reps, rep_size)
    with (out / "greek_estimators.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(table[0]), lineterminator="\n")
        writer.writeheader()
        for row in table:
            writer.writerow({k: f"{v:.6g}" if isinstance(v, float) else v for k, v in row.items()})
    text = markdown(table, n_payoffs, reps, rep_size)
    (out / "greek_estimators.md").write_text(text, encoding="utf-8", newline="\n")
    print(text)


if __name__ == "__main__":
    main()
