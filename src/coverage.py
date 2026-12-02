"""Plan-v2 extension E3: how often the median's two intervals cover it.

Treats the observed change scores as a known population and asks how the
two interval methods used for median(d), the percentile bootstrap and the
sign-test (order-statistic) interval, behave on samples drawn from it.
Specified in ANALYSIS_PLAN.md, plan-v2, E3:

* P0 is the 3,787 observed change scores. They sit on an integer lattice
  with many ties at the median, which can inflate coverage.
* P1 adds U(-0.5, 0.5) noise to each score once, which removes the ties.
* 1,000 samples of 3,787 with replacement; in each, both 95% intervals
  (the bootstrap with B = 2,000). Both populations use the same sample
  indices and the same inner resamples, so differences between them come
  from the populations, not from different draws.

This is slow (minutes), so it runs as its own command and writes its
results to ``data/extensions/processed/``; the extensions page reads those
files and never reruns it::

    uv run python -m src.coverage
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import AnalysisConfig, ExtensionConfig
from src.resample import (
    FloatArray,
    order_statistic_interval,
    percentile_interval,
    task_rng,
)

METHODS = ("percentile bootstrap", "sign test")
SIGN_CHECK_STREAM = "coverage sign check"
"""Random stream for the post-results sign-test check (logged addition)."""
POPULATIONS = ("P0: observed scores", "P1: scores + U(-0.5, 0.5)")


def jittered(values: FloatArray, seed: int) -> FloatArray:
    """Return ``values`` plus U(-0.5, 0.5) noise from stream "coverage population"."""
    rng = task_rng(seed, "coverage population")
    return np.asarray(values, dtype=np.float64) + rng.uniform(-0.5, 0.5, len(values))


def simulate_intervals(
    populations: dict[str, FloatArray],
    *,
    n_samples: int,
    n_bootstrap: int,
    level: float,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Draw samples from each population and compute both intervals in each.

    All populations must have the same size n. Each sample draws n row
    indices with replacement, used for every population; the bootstrap
    inside it draws ``n_bootstrap`` resamples of those rows, also shared.

    Returns
    -------
    pandas.DataFrame
        One row per (sample, population, method) with ``lower``, ``upper``.
    """
    sizes = {len(values) for values in populations.values()}
    if len(sizes) != 1:
        raise ValueError("populations must have the same size")
    n = sizes.pop()
    records = []
    for sample in range(n_samples):
        rows = rng.integers(0, n, size=n)
        inner = rng.integers(0, n, size=(n_bootstrap, n))
        for name, population in populations.items():
            values = np.asarray(population, dtype=np.float64)[rows]
            medians = np.median(values[inner], axis=1)
            for method, (lower, upper) in (
                (METHODS[0], percentile_interval(medians, level)),
                (METHODS[1], order_statistic_interval(values, level)),
            ):
                records.append(
                    {
                        "sample": sample,
                        "population": name,
                        "method": method,
                        "lower": lower,
                        "upper": upper,
                    }
                )
    return pd.DataFrame.from_records(records)


def binomial_cdf(k: int, n: int, p: float) -> float:
    """P(Binomial(n, p) <= k), summed in log space."""
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 0.0
    log_p, log_q = math.log(p), math.log1p(-p)
    terms = [
        math.lgamma(n + 1)
        - math.lgamma(i + 1)
        - math.lgamma(n - i + 1)
        + i * log_p
        + (n - i) * log_q
        for i in range(k + 1)
    ]
    top = max(terms)
    return min(1.0, math.exp(top) * sum(math.exp(t - top) for t in terms))


def clopper_pearson(k: int, n: int, level: float) -> tuple[float, float]:
    """Exact (Clopper-Pearson) interval for a binomial proportion k / n.

    Solved by bisection on ``binomial_cdf`` instead of beta quantiles, so
    the project needs no statistics library for it.
    """
    if not 0 <= k <= n or n == 0:
        raise ValueError(f"need 0 <= k <= n and n > 0, got k={k}, n={n}")
    tail = (1 - level) / 2

    def solve(f: Callable[[float], float], target: float) -> float:
        low, high = 0.0, 1.0
        for _ in range(100):
            mid = (low + high) / 2
            if f(mid) > target:
                low = mid
            else:
                high = mid
        return (low + high) / 2

    # Lower: P(X >= k | p) = tail, increasing in p, so solve
    # 1 - P(X >= k) = P(X <= k - 1), decreasing in p, equal to 1 - tail.
    lower = 0.0 if k == 0 else solve(lambda p: binomial_cdf(k - 1, n, p), 1 - tail)
    # Upper: P(X <= k | p) = tail, decreasing in p.
    upper = 1.0 if k == n else solve(lambda p: binomial_cdf(k, n, p), tail)
    return lower, upper


def sign_test_exact_misses(population: FloatArray, level: float) -> tuple[float, float]:
    """Exact miss probabilities of the sign-test interval on a finite population.

    Samples of size n are drawn with replacement from ``population`` (size
    n), and the interval is [x_(k), x_(n-k+1)] with k chosen as in
    ``order_statistic_interval``. It misses below the population median m
    when x_(n-k+1) < m, that is when fewer than k sample values are >= m,
    and misses above when fewer than k are <= m. Both counts are binomial,
    so no simulation is needed.

    An addition after E3's results (logged in ANALYSIS_PLAN.md): it shows
    what the simulation's sign-test coverage estimates.

    Returns
    -------
    miss_below, miss_above
    """
    values = np.asarray(population, dtype=np.float64)
    n = len(values)
    median = float(np.median(values))
    # order_statistic_interval on 0, 1, ..., n-1 returns (k - 1, n - k).
    k = int(order_statistic_interval(np.arange(n, dtype=np.float64), level)[0]) + 1
    miss_below = binomial_cdf(k - 1, n, float(np.mean(values >= median)))
    miss_above = binomial_cdf(k - 1, n, float(np.mean(values <= median)))
    return miss_below, miss_above


def sign_test_simulated_misses(
    population: FloatArray,
    *,
    n_samples: int,
    level: float,
    rng: np.random.Generator,
    batch_size: int = 500,
) -> tuple[int, int]:
    """Count sign-test misses below and above the median in fresh samples.

    A check on ``sign_test_exact_misses`` added after E3's results (logged
    in ANALYSIS_PLAN.md). It skips the bootstrap, so many samples are
    cheap. Each sample is sorted and the interval read off at the same
    order statistics ``order_statistic_interval`` uses.

    Returns
    -------
    misses_below, misses_above
    """
    values = np.asarray(population, dtype=np.float64)
    n = len(values)
    median = float(np.median(values))
    k = int(order_statistic_interval(np.arange(n, dtype=np.float64), level)[0]) + 1
    below = above = 0
    remaining = n_samples
    while remaining > 0:
        size = min(batch_size, remaining)
        ordered = np.sort(values[rng.integers(0, n, size=(size, n))], axis=1)
        below += int((ordered[:, n - k] < median).sum())
        above += int((ordered[:, k - 1] > median).sum())
        remaining -= size
    return below, above


def summarize_coverage(
    intervals: pd.DataFrame, truths: dict[str, float], level: float
) -> pd.DataFrame:
    """Coverage, one-sided misses, width and endpoint ties per method and population.

    An interval covers when lower <= truth <= upper. "Misses below" means
    the whole interval lies below the truth (upper < truth).
    """
    records = []
    for (population, method), group in intervals.groupby(
        ["population", "method"], sort=False
    ):
        truth = truths[str(population)]
        lower, upper = group["lower"].to_numpy(), group["upper"].to_numpy()
        n = len(group)
        covered = int(((lower <= truth) & (truth <= upper)).sum())
        cp_lower, cp_upper = clopper_pearson(covered, n, level)
        records.append(
            {
                "population": population,
                "method": method,
                "samples": n,
                "coverage (%)": 100 * covered / n,
                "coverage lower (%)": 100 * cp_lower,
                "coverage upper (%)": 100 * cp_upper,
                "misses below": int((upper < truth).sum()),
                "misses above": int((lower > truth).sum()),
                "mean width (min)": float((upper - lower).mean()),
                "endpoint at the median (%)": 100
                * float(((lower == truth) | (upper == truth)).mean()),
            }
        )
    return pd.DataFrame.from_records(records)


def paired_coverage(intervals: pd.DataFrame, truths: dict[str, float]) -> pd.DataFrame:
    """For each population, count samples covered by both, one, or neither method."""
    frame = intervals.assign(
        covered=lambda f: (
            (f["lower"] <= f["population"].map(truths))
            & (f["population"].map(truths) <= f["upper"])
        )
    )
    wide = frame.pivot(  # noqa: PD010 (raises on a duplicate, unlike pivot_table)
        index=["population", "sample"], columns="method", values="covered"
    )
    first, second = wide[METHODS[0]], wide[METHODS[1]]
    counts = pd.DataFrame(
        {
            "both cover": first & second,
            f"only {METHODS[0]}": first & ~second,
            f"only {METHODS[1]}": ~first & second,
            "neither": ~first & ~second,
        }
    )
    return counts.groupby(level="population", sort=False).sum().astype(int)


@dataclass(frozen=True)
class CoverageRun:
    """Everything E3 writes, so the page reads one consistent run."""

    summary: pd.DataFrame
    pairs: pd.DataFrame
    truths: dict[str, float]
    seconds: float

    def write(self, out_dir: Path, settings: dict[str, object]) -> None:
        """Write the two tables and a JSON note of the settings and run time."""
        out_dir.mkdir(parents=True, exist_ok=True)
        self.summary.to_csv(
            out_dir / "coverage_summary.csv", index=False, lineterminator="\n"
        )
        self.pairs.to_csv(out_dir / "coverage_pairs.csv", lineterminator="\n")
        note = {
            **settings,
            "population medians": self.truths,
            "run time (s)": round(self.seconds),
        }
        with (out_dir / "coverage_run.json").open(
            "w", encoding="utf-8", newline="\n"
        ) as f:
            json.dump(note, f, indent=2)
            f.write("\n")


def run_coverage(
    change: FloatArray, config: AnalysisConfig, extension: ExtensionConfig
) -> CoverageRun:
    """Run E3 on the matched set's change scores."""
    start = time.perf_counter()
    change = np.asarray(change, dtype=np.float64)
    populations = {
        POPULATIONS[0]: change,
        POPULATIONS[1]: jittered(change, config.seed),
    }
    truths = {name: float(np.median(values)) for name, values in populations.items()}
    intervals = simulate_intervals(
        populations,
        n_samples=extension.n_coverage_samples,
        n_bootstrap=extension.n_coverage_bootstrap,
        level=config.ci_level,
        rng=task_rng(config.seed, "coverage"),
    )
    return CoverageRun(
        summary=summarize_coverage(intervals, truths, config.ci_level),
        pairs=paired_coverage(intervals, truths),
        truths=truths,
        seconds=time.perf_counter() - start,
    )


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point: ``uv run python -m src.coverage``."""
    parser = argparse.ArgumentParser(description="Run plan-v2 extension E3.")
    parser.add_argument(
        "--samples",
        type=int,
        default=ExtensionConfig().n_coverage_samples,
        help="simulated samples per population (the plan's value by default)",
    )
    parser.add_argument(
        "--sign-check",
        type=int,
        metavar="SAMPLES",
        help=(
            "instead of the plan's simulation, check the exact sign-test coverage "
            "on the jittered population with this many samples (logged addition)"
        ),
    )
    args = parser.parse_args(argv)
    config = AnalysisConfig()
    extension = ExtensionConfig(n_coverage_samples=args.samples)
    table = pd.read_csv(config.processed_dir / "analysis.csv", dtype={"ccn": str})
    if args.sign_check:
        population = jittered(table["change_min"].to_numpy(), config.seed)
        start = time.perf_counter()
        below, above = sign_test_simulated_misses(
            population,
            n_samples=args.sign_check,
            level=config.ci_level,
            rng=task_rng(config.seed, SIGN_CHECK_STREAM),
        )
        exact_below, exact_above = sign_test_exact_misses(population, config.ci_level)
        note = {
            "population": POPULATIONS[1],
            "samples": args.sign_check,
            "stream": SIGN_CHECK_STREAM,
            "misses below": below,
            "misses above": above,
            "exact miss below": exact_below,
            "exact miss above": exact_above,
            "run time (s)": round(time.perf_counter() - start),
        }
        path = extension.processed_dir / "coverage_sign_check.json"
        with path.open("w", encoding="utf-8", newline="\n") as handle:
            json.dump(note, handle, indent=2)
            handle.write("\n")
        print(json.dumps(note, indent=2))
        return
    run = run_coverage(table["change_min"].to_numpy(), config, extension)
    run.write(
        extension.processed_dir,
        {
            "samples per population": extension.n_coverage_samples,
            "inner bootstrap resamples": extension.n_coverage_bootstrap,
            "hospitals per sample": len(table),
            "level": config.ci_level,
            "seed": config.seed,
            "streams": ["coverage population", "coverage"],
        },
    )
    print(run.summary.to_string(index=False))
    print(f"run time: {run.seconds:.0f} s")


if __name__ == "__main__":
    main()
