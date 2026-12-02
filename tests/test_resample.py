"""Tests for the resampling methods, against answers known in advance.

Known answers come from exact enumeration, closed-form standard errors,
hand-computed quantiles, and simulated data with a planted effect.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pytest

from src.resample import (
    batch_summary,
    bootstrap,
    bootstrap_difference,
    bootstrap_rows,
    cluster_bootstrap_median,
    mean_of_rows,
    median_of_rows,
    order_statistic_interval,
    percentile_interval,
    permutation_test,
    plugin_se_of_mean,
    result_from_replicates,
    task_rng,
)


def test_task_streams_are_reproducible_and_independent_of_other_tasks() -> None:
    first = task_rng(1, "bootstrap").integers(0, 1_000_000, 5)
    # Creating and using another task's stream must not change this one.
    task_rng(1, "animation").integers(0, 10, 100)
    again = task_rng(1, "bootstrap").integers(0, 1_000_000, 5)
    other = task_rng(1, "permutation").integers(0, 1_000_000, 5)
    assert first.tolist() == again.tolist()
    assert first.tolist() != other.tolist()


def test_percentile_interval_uses_values_that_occurred() -> None:
    replicates = np.arange(1.0, 101.0)
    # inverted_cdf: smallest x with F(x) >= q. F(5) = 0.05, F(95) = 0.95.
    assert percentile_interval(replicates, 0.90) == (5.0, 95.0)
    lattice = np.repeat([10.0, 10.5, 11.0, 11.5], 25)
    lower, upper = percentile_interval(lattice, 0.95)
    assert lower in lattice and upper in lattice


@pytest.mark.parametrize("level", [0.0, 1.0, 1.5])
def test_percentile_interval_rejects_bad_level(level: float) -> None:
    with pytest.raises(ValueError, match="level"):
        percentile_interval(np.arange(10.0), level)


def test_batch_summary_matches_hand_computation() -> None:
    replicates = np.array([1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 8.0])
    # Full run sorted: 1 1 2 2 3 3 4 8. At level 0.5 the 0.25 and 0.75
    # inverted-CDF quantiles are 1 and 3, and the same holds in each batch.
    full = percentile_interval(replicates, 0.5)
    assert full == (1.0, 3.0)
    summary = batch_summary(replicates, n_batches=2, level=0.5, full_interval=full)
    # Batch SDs: sd(1,2,3,4) = sqrt(5/3); sd(1,2,3,8) = sqrt(29/3).
    se_1, se_2 = np.sqrt(5 / 3), np.sqrt(29 / 3)
    assert summary.batch_se == pytest.approx([se_1, se_2])
    # sd of two numbers (ddof 1) is |a - b| / sqrt(2); divide by sqrt(2) again.
    assert summary.se_mcse == pytest.approx(abs(se_1 - se_2) / 2)
    assert (summary.lower_matches, summary.upper_matches) == (2, 2)
    assert summary.n_batches == 2 and summary.batch_size == 4
    # Both batches have the same endpoints, so the endpoint MCSE is zero.
    assert summary.endpoint_mcse == (0.0, 0.0)


def test_endpoint_mcse_is_sd_of_batch_endpoints_over_root_k() -> None:
    # Batches 0..9 and 10..19 shifted: 90% interval endpoints by hand.
    first, second = np.arange(10.0), np.arange(10.0) + 4
    replicates = np.concatenate([first, second])
    full = percentile_interval(replicates, 0.8)
    summary = batch_summary(replicates, n_batches=2, level=0.8, full_interval=full)
    # inverted_cdf at 0.1 and 0.9 of ten values: the 1st and 9th smallest.
    assert summary.batch_lower.tolist() == [0.0, 4.0]
    assert summary.batch_upper.tolist() == [8.0, 12.0]
    # sd of two values 4 apart is 4 / sqrt(2); divided by sqrt(2) gives 2.
    assert summary.endpoint_mcse == pytest.approx((2.0, 2.0))


def test_batch_summary_rejects_uneven_split() -> None:
    with pytest.raises(ValueError, match="batches"):
        batch_summary(np.arange(10.0), n_batches=3, level=0.9, full_interval=(0, 9))


def test_bootstrap_se_of_mean_agrees_with_plug_in_formula() -> None:
    values = task_rng(0, "test-data").normal(140, 35, size=400)
    result = bootstrap(
        values, {"mean": mean_of_rows}, n_bootstrap=10_000, rng=task_rng(0, "test")
    )["mean"]
    # The plan's code check: relative gap below 3% of s / sqrt(n).
    s_over_root_n = values.std(ddof=1) / np.sqrt(len(values))
    gap = abs(result.se - plugin_se_of_mean(values)) / s_over_root_n
    assert gap < 0.03, gap


def test_plug_in_se_formula_matches_population_sd_over_root_n() -> None:
    values = np.array([2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0])
    # Population SD of this classic example is exactly 2; n = 8.
    assert plugin_se_of_mean(values) == pytest.approx(2 / np.sqrt(8))


def test_planted_shift_is_recovered_by_the_median_interval() -> None:
    rng = task_rng(0, "planted")
    # Whole-minute changes centered on +12 with heavy tails, like the data.
    values = np.round(12 + rng.standard_t(df=3, size=600) * 20)
    result = bootstrap(
        values, {"median": median_of_rows}, n_bootstrap=5_000, rng=task_rng(0, "b")
    )["median"]
    lower, upper = result.interval
    assert lower <= 12 <= upper
    assert upper - lower < 8  # an interval this wide or wider would be useless
    # Medians of whole numbers sit on the half-minute lattice.
    assert np.all((result.replicates * 2) == np.round(result.replicates * 2))


def test_statistics_share_the_same_resamples_and_runs_reproduce() -> None:
    values = np.arange(50.0)
    stats = {"first": mean_of_rows, "second": mean_of_rows}
    one = bootstrap(values, stats, n_bootstrap=200, rng=task_rng(3, "x"), n_batches=2)
    two = bootstrap(values, stats, n_bootstrap=200, rng=task_rng(3, "x"), n_batches=2)
    assert np.array_equal(one["first"].replicates, one["second"].replicates)
    assert np.array_equal(one["first"].replicates, two["first"].replicates)
    assert one["first"].estimate == pytest.approx(24.5)


def test_bootstrap_rejects_bad_inputs() -> None:
    with pytest.raises(ValueError, match="multiple"):
        bootstrap(
            np.arange(5.0), {"m": mean_of_rows}, n_bootstrap=15, rng=task_rng(0, "e")
        )
    with pytest.raises(ValueError, match="non-missing"):
        bootstrap(
            np.array([1.0, np.nan]),
            {"m": mean_of_rows},
            n_bootstrap=10,
            rng=task_rng(0, "e"),
        )


def test_bootstrap_difference_se_combines_both_groups_at_their_own_sizes() -> None:
    group_a = task_rng(1, "a2").normal(30, 10, size=400)
    group_b = task_rng(1, "b2").normal(10, 20, size=100)
    result = bootstrap_difference(
        group_a,
        group_b,
        mean_of_rows,
        name="T",
        n_bootstrap=10_000,
        rng=task_rng(1, "d2"),
    )
    # Independent groups: SE of a difference of means is the root sum of squares.
    expected = np.hypot(plugin_se_of_mean(group_a), plugin_se_of_mean(group_b))
    assert result.se == pytest.approx(expected, rel=0.03)
    # Resampling group b at group a's size would shrink its term by half.
    wrong = np.hypot(plugin_se_of_mean(group_a), plugin_se_of_mean(group_b) / 2)
    assert abs(result.se - expected) < abs(result.se - wrong)


def test_bootstrap_difference_resamples_each_group_separately() -> None:
    group_a = task_rng(0, "a").normal(30, 10, size=300)
    group_b = np.full(50, 7.0)  # a constant group contributes no variance
    result = bootstrap_difference(
        group_a,
        group_b,
        mean_of_rows,
        name="T",
        n_bootstrap=10_000,
        rng=task_rng(0, "diff"),
    )
    assert result.estimate == pytest.approx(group_a.mean() - 7.0)
    s_over_root_n = group_a.std(ddof=1) / np.sqrt(len(group_a))
    assert abs(result.se - plugin_se_of_mean(group_a)) / s_over_root_n < 0.03


def _exact_two_sided_p(
    group_a: np.ndarray, group_b: np.ndarray, tolerance: float = 1e-9
) -> float:
    """Enumerate every relabelling that keeps the group sizes (written for the test)."""
    pooled = np.concatenate([group_a, group_b])
    observed = np.median(group_a) - np.median(group_b)
    n_a, count, total = len(group_a), 0, 0
    for chosen in combinations(range(len(pooled)), n_a):
        mask = np.zeros(len(pooled), dtype=bool)
        mask[list(chosen)] = True
        t = np.median(pooled[mask]) - np.median(pooled[~mask])
        count += abs(t) >= abs(observed) - tolerance
        total += 1
    return count / total


def test_permutation_test_matches_exact_enumeration_at_n_8() -> None:
    # Whole minutes with ties, so the tolerance on the lattice matters.
    group_a = np.array([30.0, 25.0, 41.0, 18.0])
    group_b = np.array([12.0, 20.0, 9.0, 18.0])
    exact = _exact_two_sided_p(group_a, group_b)  # over all C(8, 4) = 70 splits
    n_permutations = 20_000
    result = permutation_test(
        group_a,
        group_b,
        median_of_rows,
        n_permutations=n_permutations,
        rng=task_rng(0, "perm"),
    )
    # Medians: a = (25 + 30) / 2 = 27.5; b = (12 + 18) / 2 = 15.
    assert result.observed == pytest.approx(27.5 - 15.0)
    monte_carlo_sd = np.sqrt(exact * (1 - exact) / n_permutations)
    assert abs(result.p_value - exact) < 4 * monte_carlo_sd + 1 / n_permutations
    assert result.p_value == (1 + result.n_extreme) / (n_permutations + 1)


def test_permutation_p_is_never_zero_and_null_is_centered() -> None:
    # Groups that do not overlap: no shuffle is as extreme except the
    # observed split itself (and its mirror), yet p stays above zero.
    group_a = np.arange(100.0, 120.0)
    group_b = np.arange(0.0, 20.0)
    result = permutation_test(
        group_a, group_b, median_of_rows, n_permutations=2_000, rng=task_rng(0, "p0")
    )
    assert result.n_extreme == 0
    assert result.p_value == pytest.approx(1 / 2_001)
    # Under relabelling the two groups are exchangeable, so T* centers on 0.
    assert abs(np.median(result.replicates)) < 5


def test_order_statistic_interval_matches_binomial_table() -> None:
    values = np.arange(1.0, 11.0)
    # n = 10: P(B <= 1) = 11/1024 = 0.0107 <= 0.025 < P(B <= 2) = 0.0547,
    # so k = 2 and the interval is (x_(2), x_(9)), coverage 97.9%.
    assert order_statistic_interval(values, 0.95) == (2.0, 9.0)
    # At 90%: P(B <= 2) = 0.0547 > 0.05, so k is still 2.
    assert order_statistic_interval(values, 0.90) == (2.0, 9.0)
    # Order does not matter.
    assert order_statistic_interval(values[::-1], 0.95) == (2.0, 9.0)


@pytest.mark.parametrize("n", [6, 7, 10, 25, 100, 399, 1000, 3787])
@pytest.mark.parametrize("level", [0.8, 0.9, 0.95, 0.99])
def test_order_statistic_interval_matches_exact_binomial(n: int, level: float) -> None:
    from fractions import Fraction
    from math import comb

    # Independent computation with exact fractions: the largest k with
    # P(Binomial(n, 1/2) <= k - 1) <= (1 - level) / 2.
    alpha_half = (1 - Fraction(level).limit_denominator(1000)) / 2
    k, tail = 0, Fraction(0)
    while k < n:
        tail += Fraction(comb(n, k), 2**n)
        if tail > alpha_half:
            break
        k += 1
    values = np.arange(1.0, n + 1)  # x_(j) = j
    if k == 0:
        with pytest.raises(ValueError, match="too small"):
            order_statistic_interval(values, level)
    else:
        assert order_statistic_interval(values, level) == (float(k), float(n - k + 1))


def test_order_statistic_interval_rejects_nan_and_bad_level() -> None:
    with pytest.raises(ValueError, match="NaN"):
        order_statistic_interval(np.append(np.arange(20.0), np.nan), 0.95)
    with pytest.raises(ValueError, match="level"):
        order_statistic_interval(np.arange(20.0), 1.2)


def test_order_statistic_interval_rejects_tiny_samples() -> None:
    # n = 5: P(B <= 0) = 1/32 = 0.031 > 0.025, so no 95% interval exists.
    with pytest.raises(ValueError, match="too small"):
        order_statistic_interval(np.arange(5.0), 0.95)


def test_cluster_bootstrap_median_matches_expanded_samples() -> None:
    rng_data = task_rng(0, "cluster data")
    values = rng_data.integers(0, 50, 40).astype(float)
    clusters = rng_data.integers(0, 6, 40)
    result = cluster_bootstrap_median(
        values, clusters, name="m", n_bootstrap=20, rng=task_rng(0, "cl"), n_batches=2
    )
    # Reference: redraw the same clusters and take numpy's median of the
    # expanded sample (a cluster drawn twice contributes its values twice).
    reference_rng = task_rng(0, "cl")
    labels = np.unique(clusters)
    expected = []
    for _ in range(2):
        picks = reference_rng.integers(0, len(labels), size=(10, len(labels)))
        for row in picks:
            sample = np.concatenate([values[clusters == labels[k]] for k in row])
            expected.append(np.median(sample))
    assert result.replicates.tolist() == expected
    assert result.estimate == np.median(values)


def test_cluster_bootstrap_with_singleton_clusters_is_the_ordinary_bootstrap() -> None:
    values = task_rng(1, "s").normal(0, 1, 30)
    clustered = cluster_bootstrap_median(
        values,
        np.arange(30),
        name="m",
        n_bootstrap=40,
        rng=task_rng(1, "x"),
        n_batches=2,
    )
    ordinary = bootstrap(
        values, {"m": median_of_rows}, n_bootstrap=40, rng=task_rng(1, "x"), n_batches=2
    )["m"]
    # Same draws: each draw picks 30 of 30 singletons with replacement.
    assert np.allclose(np.sort(clustered.replicates), np.sort(ordinary.replicates))


def test_bootstrap_rows_with_one_column_matches_bootstrap() -> None:
    values = np.arange(1.0, 41.0) ** 1.5
    one = bootstrap(
        values,
        {"median": median_of_rows},
        n_bootstrap=200,
        rng=task_rng(0, "rows"),
        n_batches=4,
    )["median"]
    rows = bootstrap_rows(
        values[:, np.newaxis],
        {"median": lambda x: np.median(x[:, :, 0], axis=1)},
        n_bootstrap=200,
        rng=task_rng(0, "rows"),
        n_batches=4,
    )["median"]
    assert rows.estimate == one.estimate
    np.testing.assert_array_equal(rows.replicates, one.replicates)


def test_bootstrap_rows_keeps_each_unit_whole() -> None:
    # Column 1 is always column 0 + 7, so in every resample the medians
    # differ by exactly 7: rows were never split.
    first = np.arange(30.0)
    values = np.column_stack([first, first + 7])
    result = bootstrap_rows(
        values,
        {
            "gap": lambda x: (
                np.median(x[:, :, 1], axis=1) - np.median(x[:, :, 0], axis=1)
            )
        },
        n_bootstrap=100,
        rng=task_rng(0, "whole"),
        n_batches=2,
    )["gap"]
    assert set(result.replicates) == {7.0}


def test_bootstrap_rows_rejects_missing_values_and_1d_input() -> None:
    def stat(x: np.ndarray) -> np.ndarray:
        return x[:, :, 0].mean(axis=1)

    with pytest.raises(ValueError):
        bootstrap_rows(np.array([[1.0], [np.nan]]), {"s": stat}, n_bootstrap=10,
                       rng=task_rng(0, "x"), n_batches=2)  # fmt: skip
    with pytest.raises(ValueError):
        bootstrap_rows(np.arange(5.0), {"s": stat}, n_bootstrap=10,
                       rng=task_rng(0, "x"), n_batches=2)  # fmt: skip


def test_result_from_replicates_matches_bootstrap_summary() -> None:
    values = np.arange(1.0, 21.0)
    direct = bootstrap(
        values, {"mean": mean_of_rows}, n_bootstrap=100, rng=task_rng(1, "r"),
        n_batches=5,
    )["mean"]  # fmt: skip
    again = result_from_replicates(
        "mean", direct.estimate, direct.replicates, level=0.95, n_batches=5
    )
    assert again.interval == direct.interval
    assert again.monte_carlo.se_mcse == direct.monte_carlo.se_mcse
    with pytest.raises(ValueError):
        result_from_replicates(
            "bad", 0.0, np.array([1.0, np.nan]), level=0.95, n_batches=2
        )
