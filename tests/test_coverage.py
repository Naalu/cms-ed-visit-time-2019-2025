"""Tests for plan-v2 extension E3 (coverage simulation)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src.coverage import (
    METHODS,
    binomial_cdf,
    clopper_pearson,
    jittered,
    paired_coverage,
    sign_test_exact_misses,
    sign_test_simulated_misses,
    simulate_intervals,
    summarize_coverage,
)
from src.resample import task_rng


def test_binomial_cdf_matches_exact_sums() -> None:
    n, p = 12, 0.3
    for k in range(-1, n + 1):
        exact = sum(math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(k + 1))
        assert binomial_cdf(k, n, p) == pytest.approx(exact, abs=1e-12)


def test_clopper_pearson_matches_its_closed_forms() -> None:
    # k = 0: upper = 1 - (alpha/2)^(1/n). k = n: lower = (alpha/2)^(1/n).
    n = 10
    assert clopper_pearson(0, n, 0.95) == pytest.approx((0.0, 1 - 0.025 ** (1 / n)))
    assert clopper_pearson(n, n, 0.95) == pytest.approx((0.025 ** (1 / n), 1.0))
    lower, upper = clopper_pearson(950, 1000, 0.95)
    # Symmetry: the interval for k is the mirror image of the one for n - k.
    mirror = clopper_pearson(50, 1000, 0.95)
    assert (lower, upper) == pytest.approx((1 - mirror[1], 1 - mirror[0]))
    assert lower < 0.95 < upper and upper - lower == pytest.approx(0.027, abs=0.002)
    with pytest.raises(ValueError):
        clopper_pearson(11, 10, 0.95)


def test_jitter_stays_within_half_a_minute_and_is_reproducible() -> None:
    values = np.arange(-20.0, 40.0)
    first, second = jittered(values, 1), jittered(values, 1)
    np.testing.assert_array_equal(first, second)
    assert np.all(np.abs(first - values) <= 0.5)
    assert len(np.unique(first)) == len(values)


def _hand_intervals() -> pd.DataFrame:
    # Truth 10. Percentile: covers, covers (endpoint at 10), misses below.
    # Sign test: covers, misses above, covers.
    rows = [
        (0, "P", METHODS[0], 8.0, 12.0),
        (1, "P", METHODS[0], 10.0, 13.0),
        (2, "P", METHODS[0], 6.0, 9.0),
        (0, "P", METHODS[1], 7.0, 12.0),
        (1, "P", METHODS[1], 11.0, 14.0),
        (2, "P", METHODS[1], 9.0, 11.0),
    ]
    return pd.DataFrame(
        rows, columns=["sample", "population", "method", "lower", "upper"]
    )


def test_summary_counts_by_hand() -> None:
    table = summarize_coverage(_hand_intervals(), {"P": 10.0}, 0.95)
    percentile = table.loc[table["method"].eq(METHODS[0])].iloc[0]
    sign = table.loc[table["method"].eq(METHODS[1])].iloc[0]
    assert percentile["coverage (%)"] == pytest.approx(200 / 3)
    assert (percentile["misses below"], percentile["misses above"]) == (1, 0)
    assert percentile["mean width (min)"] == pytest.approx((4 + 3 + 3) / 3)
    assert percentile["endpoint at the median (%)"] == pytest.approx(100 / 3)
    assert (sign["misses below"], sign["misses above"]) == (0, 1)
    assert percentile["coverage lower (%)"] < 200 / 3 < percentile["coverage upper (%)"]


def test_paired_counts_by_hand() -> None:
    pairs = paired_coverage(_hand_intervals(), {"P": 10.0})
    row = pairs.loc["P"]
    # Sample 0: both; sample 1: only percentile; sample 2: only sign test.
    assert row.to_dict() == {
        "both cover": 1,
        f"only {METHODS[0]}": 1,
        f"only {METHODS[1]}": 1,
        "neither": 0,
    }


def test_simulation_shares_draws_across_populations_and_is_reproducible() -> None:
    base = task_rng(0, "pop").normal(15, 20, size=201).round()
    populations = {"A": base, "B": base + 1000.0}
    kwargs = {"n_samples": 5, "n_bootstrap": 50, "level": 0.95}
    first = simulate_intervals(populations, rng=task_rng(0, "sim"), **kwargs)  # type: ignore[arg-type]
    again = simulate_intervals(populations, rng=task_rng(0, "sim"), **kwargs)  # type: ignore[arg-type]
    pd.testing.assert_frame_equal(first, again)
    assert len(first) == 5 * 2 * 2
    # Same indices and inner resamples: B's intervals are A's shifted by 1000.
    a = first.loc[first["population"].eq("A"), ["lower", "upper"]].to_numpy()
    b = first.loc[first["population"].eq("B"), ["lower", "upper"]].to_numpy()
    np.testing.assert_array_equal(b, a + 1000.0)


def test_sign_test_coverage_is_near_nominal_on_a_continuous_population() -> None:
    population = task_rng(1, "pop").normal(0, 1, size=301)
    intervals = simulate_intervals(
        {"C": population}, n_samples=200, n_bootstrap=20, level=0.95,
        rng=task_rng(1, "sim"),
    )  # fmt: skip
    table = summarize_coverage(intervals, {"C": float(np.median(population))}, 0.95)
    sign = table.loc[table["method"].eq(METHODS[1])].iloc[0]
    # Guaranteed at least 95% for a continuous population; 200 samples.
    assert sign["coverage upper (%)"] >= 95.0
    assert sign["coverage (%)"] >= 90.0


def test_simulation_rejects_populations_of_different_sizes() -> None:
    with pytest.raises(ValueError):
        simulate_intervals(
            {"A": np.arange(10.0), "B": np.arange(11.0)},
            n_samples=1, n_bootstrap=10, level=0.95, rng=task_rng(0, "x"),
        )  # fmt: skip


def test_exact_sign_test_misses_match_a_brute_force_simulation() -> None:
    from src.resample import order_statistic_interval

    population = task_rng(2, "exact").integers(0, 6, size=41).astype(float)  # ties
    below, above = sign_test_exact_misses(population, 0.95)
    rng = task_rng(2, "brute")
    median = float(np.median(population))
    draws = 20_000
    hits_below = hits_above = 0
    for _ in range(draws):
        lower, upper = order_statistic_interval(
            population[rng.integers(0, 41, 41)], 0.95
        )
        hits_below += upper < median
        hits_above += lower > median
    se = 3 * np.sqrt(0.05 / draws)  # generous: about three standard errors
    assert abs(hits_below / draws - below) < se
    assert abs(hits_above / draws - above) < se


def test_exact_sign_test_coverage_is_at_least_nominal_without_ties() -> None:
    population = task_rng(3, "cont").normal(0, 1, size=501)
    below, above = sign_test_exact_misses(population, 0.95)
    assert 1 - below - above >= 0.95
    assert below == pytest.approx(above, rel=1e-9)  # symmetric without ties


def test_simulated_sign_test_misses_agree_with_the_interval_function() -> None:
    from src.resample import order_statistic_interval

    population = task_rng(4, "check").normal(0, 3, size=61).round()
    median = float(np.median(population))
    # Same draws, counted two ways: batched sort vs the interval function.
    batched = sign_test_simulated_misses(
        population, n_samples=300, level=0.95, rng=task_rng(4, "draws"), batch_size=7
    )
    rng = task_rng(4, "draws")
    below = above = 0
    for _ in range(300):
        lower, upper = order_statistic_interval(
            population[rng.integers(0, 61, 61)], 0.95
        )
        below += upper < median
        above += lower > median
    assert batched == (below, above)
