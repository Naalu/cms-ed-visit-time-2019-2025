"""Bootstrap and permutation methods for the change scores.

Everything random in the analysis goes through this module. Each function
takes its own ``numpy.random.Generator``; ``task_rng`` builds one per named
task from the single project seed, so adding or reordering tasks (or
running the animation code) never changes another task's draws.

Replicates are drawn in blocks of ``batch_size`` rows. Blocks keep memory
small (one block of 1,000 draws of 3,787 hospitals is about 30 MB of
indices, against 300 MB for all 10,000 at once), and the same blocks are
the batches used for the Monte Carlo error summary.

Statistics are vectorized: a ``Statistic`` takes a 2-D array with one
resample per row and returns one value per row.
"""

from __future__ import annotations

import math
import zlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
Statistic = Callable[[FloatArray], FloatArray]
"""Maps an (r, n) array of r resamples to an (r,) array of statistics."""


def median_of_rows(samples: FloatArray) -> FloatArray:
    """Median of each row (the mean of the two middle values when n is even)."""
    return np.median(samples, axis=1)


def mean_of_rows(samples: FloatArray) -> FloatArray:
    """Mean of each row."""
    return np.mean(samples, axis=1)


def task_rng(seed: int, task: str) -> np.random.Generator:
    """Return an independent random generator for one named task.

    Notes
    -----
    The stream is ``SeedSequence(seed, spawn_key=(crc32(task),))``. The key
    depends only on the task name, not on how many other streams exist or
    the order they were created in, so each task's draws are reproducible
    on their own.
    """
    key = zlib.crc32(task.encode("utf-8"))
    return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(key,)))


def percentile_interval(replicates: FloatArray, level: float) -> tuple[float, float]:
    """Return the percentile interval of bootstrap replicates.

    Notes
    -----
    Uses ``numpy.quantile(..., method="inverted_cdf")``, so both endpoints
    are values that occurred among the replicates (ANALYSIS_PLAN.md). On
    the half-minute lattice of a median this avoids endpoints that no
    resample could produce.
    """
    if not 0 < level < 1:
        raise ValueError(f"level must be in (0, 1), got {level}")
    alpha = 1 - level
    lower, upper = np.quantile(
        replicates, [alpha / 2, 1 - alpha / 2], method="inverted_cdf"
    )
    return float(lower), float(upper)


@dataclass(frozen=True)
class MonteCarloSummary:
    """How much the bootstrap summaries move between batches of replicates.

    Attributes
    ----------
    batch_size
        Replicates per batch (consecutive blocks of the full run).
    batch_se
        Bootstrap SE computed within each batch.
    se_mcse
        Monte Carlo SE of the full-run bootstrap SE: sd(batch_se) / sqrt(k),
        with k - 1 degrees of freedom.
    batch_lower, batch_upper
        Percentile-interval endpoints computed within each batch.
    lower_matches, upper_matches
        Number of batches whose endpoint equals the full-run endpoint
        exactly. On a lattice this is more informative than an endpoint
        Monte Carlo SE, which can come out as exactly zero.
    """

    batch_size: int
    batch_se: FloatArray
    se_mcse: float
    batch_lower: FloatArray
    batch_upper: FloatArray
    lower_matches: int
    upper_matches: int

    @property
    def endpoint_mcse(self) -> tuple[float, float]:
        """Monte Carlo SE of each interval endpoint: sd(batch endpoints) / sqrt(k).

        Meaningful for a continuous statistic such as the mean; for a
        statistic on a lattice use ``lower_matches`` and ``upper_matches``.
        """
        root_k = np.sqrt(self.n_batches)
        return (
            float(self.batch_lower.std(ddof=1) / root_k),
            float(self.batch_upper.std(ddof=1) / root_k),
        )

    @property
    def n_batches(self) -> int:
        """Number of batches."""
        return len(self.batch_se)


def batch_summary(
    replicates: FloatArray,
    n_batches: int,
    level: float,
    full_interval: tuple[float, float],
) -> MonteCarloSummary:
    """Summarize Monte Carlo error from consecutive batches of replicates.

    Raises
    ------
    ValueError
        If the replicates do not split into ``n_batches`` equal batches of
        at least two values.
    """
    n_total = len(replicates)
    if n_batches < 2 or n_total % n_batches != 0 or n_total // n_batches < 2:
        raise ValueError(f"cannot split {n_total} replicates into {n_batches} batches")
    batches = replicates.reshape(n_batches, -1)
    batch_se = batches.std(axis=1, ddof=1)
    endpoints = np.array([percentile_interval(batch, level) for batch in batches])
    return MonteCarloSummary(
        batch_size=batches.shape[1],
        batch_se=batch_se,
        se_mcse=float(batch_se.std(ddof=1) / np.sqrt(n_batches)),
        batch_lower=endpoints[:, 0],
        batch_upper=endpoints[:, 1],
        lower_matches=int((endpoints[:, 0] == full_interval[0]).sum()),
        upper_matches=int((endpoints[:, 1] == full_interval[1]).sum()),
    )


@dataclass(frozen=True)
class BootstrapResult:
    """A bootstrap estimate with its replicates, interval and error summaries.

    Attributes
    ----------
    name
        Label for the statistic, e.g. "median(d)".
    estimate
        The statistic on the observed data.
    replicates
        The statistic on each bootstrap resample, in draw order.
    level
        Confidence level of ``interval``.
    interval
        Percentile interval (see ``percentile_interval``).
    se
        Bootstrap standard error: sd of the replicates (ddof = 1).
    monte_carlo
        Batch summary of Monte Carlo error.
    """

    name: str
    estimate: float
    replicates: FloatArray
    level: float
    interval: tuple[float, float]
    se: float
    monte_carlo: MonteCarloSummary

    @property
    def n_distinct(self) -> int:
        """Number of distinct replicate values (lumpiness on a lattice)."""
        return len(np.unique(self.replicates))

    def to_frame(self) -> pd.DataFrame:
        """Return a one-row summary table for the report."""
        mc = self.monte_carlo
        return pd.DataFrame(
            {
                "statistic": [self.name],
                "estimate": [self.estimate],
                "lower": [self.interval[0]],
                "upper": [self.interval[1]],
                "bootstrap SE": [self.se],
                "MCSE of SE": [mc.se_mcse],
                "lower endpoint reproduced": [f"{mc.lower_matches} of {mc.n_batches}"],
                "upper endpoint reproduced": [f"{mc.upper_matches} of {mc.n_batches}"],
                "distinct replicate values": [self.n_distinct],
            }
        )


def _make_result(
    name: str,
    estimate: float,
    replicates: FloatArray,
    level: float,
    n_batches: int,
) -> BootstrapResult:
    interval = percentile_interval(replicates, level)
    return BootstrapResult(
        name=name,
        estimate=estimate,
        replicates=replicates,
        level=level,
        interval=interval,
        se=float(replicates.std(ddof=1)),
        monte_carlo=batch_summary(replicates, n_batches, level, interval),
    )


def bootstrap(
    values: FloatArray,
    statistics: Mapping[str, Statistic],
    *,
    n_bootstrap: int,
    rng: np.random.Generator,
    level: float = 0.95,
    n_batches: int = 10,
) -> dict[str, BootstrapResult]:
    """Nonparametric bootstrap of one or more statistics of one sample.

    Every statistic is computed on the same resamples, so results for the
    median and the mean are paired draw by draw.

    Parameters
    ----------
    values
        One value per sampling unit. For the primary analysis this is the
        change score d_i, one per hospital: resampling d_i resamples
        hospitals, and both of a hospital's years move together because d_i
        already contains both.
    statistics
        Named vectorized statistics (see ``Statistic``).
    n_bootstrap
        Number of resamples B. Must be a multiple of ``n_batches``.
    rng
        Random generator; use ``task_rng`` for a reproducible stream.
    level
        Confidence level for the percentile interval.
    n_batches
        Number of consecutive batches for the Monte Carlo summary. Draws
        are made one batch at a time.

    Returns
    -------
    dict of str to BootstrapResult
        One result per statistic, keyed like ``statistics``.
    """
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or len(values) < 2 or np.isnan(values).any():
        raise ValueError("values must be a 1-D array of at least 2 non-missing numbers")
    if n_bootstrap % n_batches != 0:
        raise ValueError("n_bootstrap must be a multiple of n_batches")
    n = len(values)
    batch_size = n_bootstrap // n_batches
    replicates = {name: np.empty(n_bootstrap) for name in statistics}
    for batch in range(n_batches):
        # Indices of hospitals drawn with replacement, one resample per row.
        rows = rng.integers(0, n, size=(batch_size, n))
        resamples = values[rows]
        block = slice(batch * batch_size, (batch + 1) * batch_size)
        for name, statistic in statistics.items():
            replicates[name][block] = statistic(resamples)
    return {
        name: _make_result(
            name,
            float(statistic(values[np.newaxis, :])[0]),
            replicates[name],
            level,
            n_batches,
        )
        for name, statistic in statistics.items()
    }


def result_from_replicates(
    name: str,
    estimate: float,
    replicates: FloatArray,
    *,
    level: float,
    n_batches: int,
) -> BootstrapResult:
    """Summarize replicates computed elsewhere, e.g. a ratio of two statistics.

    The replicates must be in draw order, so the batch summary splits them
    into the same consecutive batches as the statistics they came from.
    """
    replicates = np.asarray(replicates, dtype=np.float64)
    if np.isnan(replicates).any():
        raise ValueError(f"{name}: replicates must not be missing")
    return _make_result(name, estimate, replicates, level, n_batches)


RowStatistic = Callable[[FloatArray], FloatArray]
"""Maps an (r, n, k) array (r resamples of n units, k values each) to (r,)."""


def bootstrap_rows(
    values: FloatArray,
    statistics: Mapping[str, RowStatistic],
    *,
    n_bootstrap: int,
    rng: np.random.Generator,
    level: float = 0.95,
    n_batches: int = 10,
) -> dict[str, BootstrapResult]:
    """Bootstrap units that carry several values each, keeping each unit whole.

    Like ``bootstrap``, but ``values`` has one row per unit (a hospital) and
    one column per measurement (a year). A resample draws whole rows, so a
    hospital's years always move together, and every statistic is computed
    on the same resamples. With one column it makes exactly the draws
    ``bootstrap`` makes from the same generator.

    Parameters
    ----------
    values
        Array of shape (n, k) with no missing values.
    statistics
        Named vectorized statistics (see ``RowStatistic``).
    n_bootstrap, rng, level, n_batches
        As in ``bootstrap``.
    """
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2 or len(values) < 2 or np.isnan(values).any():
        raise ValueError("values must be an (n, k) array, n >= 2, with no missing")
    if n_bootstrap % n_batches != 0:
        raise ValueError("n_bootstrap must be a multiple of n_batches")
    n = len(values)
    batch_size = n_bootstrap // n_batches
    replicates = {name: np.empty(n_bootstrap) for name in statistics}
    for batch in range(n_batches):
        rows = rng.integers(0, n, size=(batch_size, n))
        resamples = values[rows]
        block = slice(batch * batch_size, (batch + 1) * batch_size)
        for name, statistic in statistics.items():
            replicates[name][block] = statistic(resamples)
    return {
        name: _make_result(
            name,
            float(statistic(values[np.newaxis, :, :])[0]),
            replicates[name],
            level,
            n_batches,
        )
        for name, statistic in statistics.items()
    }


def bootstrap_difference(
    group_a: FloatArray,
    group_b: FloatArray,
    statistic: Statistic,
    *,
    name: str,
    n_bootstrap: int,
    rng: np.random.Generator,
    level: float = 0.95,
    n_batches: int = 10,
) -> BootstrapResult:
    """Bootstrap statistic(group_a) - statistic(group_b), resampling within groups.

    Each group is resampled at its own size, so the group sizes are fixed
    as in the data (ANALYSIS_PLAN.md, secondary contrast).
    """
    group_a = np.asarray(group_a, dtype=np.float64)
    group_b = np.asarray(group_b, dtype=np.float64)
    if min(len(group_a), len(group_b)) < 2:
        raise ValueError("each group needs at least 2 values")
    if n_bootstrap % n_batches != 0:
        raise ValueError("n_bootstrap must be a multiple of n_batches")
    batch_size = n_bootstrap // n_batches
    replicates = np.empty(n_bootstrap)
    for batch in range(n_batches):
        rows_a = rng.integers(0, len(group_a), size=(batch_size, len(group_a)))
        rows_b = rng.integers(0, len(group_b), size=(batch_size, len(group_b)))
        block = slice(batch * batch_size, (batch + 1) * batch_size)
        replicates[block] = statistic(group_a[rows_a]) - statistic(group_b[rows_b])
    observed = float(
        statistic(group_a[np.newaxis, :])[0] - statistic(group_b[np.newaxis, :])[0]
    )
    return _make_result(name, observed, replicates, level, n_batches)


@dataclass(frozen=True)
class PermutationResult:
    """A two-sided permutation test of a difference between two groups.

    Attributes
    ----------
    observed
        statistic(group a) - statistic(group b) on the real labels.
    replicates
        The same difference under each random relabelling.
    n_extreme
        Relabellings with |T*| >= |T_obs| - tolerance.
    p_value
        (1 + n_extreme) / (B + 1).
    tolerance
        Allowance for floating-point error on the half-minute lattice.
    """

    observed: float
    replicates: FloatArray
    n_extreme: int
    p_value: float
    tolerance: float

    def to_frame(self) -> pd.DataFrame:
        """Return a one-row summary table for the report."""
        return pd.DataFrame(
            {
                "observed T": [self.observed],
                "permutations": [len(self.replicates)],
                "as or more extreme": [self.n_extreme],
                "p (two-sided)": [self.p_value],
            }
        )


def permutation_test(
    group_a: FloatArray,
    group_b: FloatArray,
    statistic: Statistic,
    *,
    n_permutations: int,
    rng: np.random.Generator,
    tolerance: float = 1e-9,
    batch_size: int = 1_000,
) -> PermutationResult:
    """Two-sided permutation test of statistic(a) - statistic(b).

    Group labels are shuffled across the pooled values, keeping both group
    sizes fixed. The null hypothesis is that the two groups' values are
    exchangeable (identical distributions), so a small p can reflect a
    difference in spread as well as in location.

    Notes
    -----
    The p-value adds one to the numerator and denominator, which counts
    the observed labelling as one of the permutations; this keeps the test
    valid (Type I error at most alpha) with a finite number of shuffles.
    """
    group_a = np.asarray(group_a, dtype=np.float64)
    group_b = np.asarray(group_b, dtype=np.float64)
    pooled = np.concatenate([group_a, group_b])
    n_a = len(group_a)
    observed = float(
        statistic(group_a[np.newaxis, :])[0] - statistic(group_b[np.newaxis, :])[0]
    )
    replicates = np.empty(n_permutations)
    for start in range(0, n_permutations, batch_size):
        size = min(batch_size, n_permutations - start)
        # Each row is an independent random ordering of the pooled values;
        # the first n_a positions play group a.
        order = rng.permuted(np.tile(np.arange(len(pooled)), (size, 1)), axis=1)
        shuffled = pooled[order]
        replicates[start : start + size] = statistic(shuffled[:, :n_a]) - statistic(
            shuffled[:, n_a:]
        )
    n_extreme = int((np.abs(replicates) >= abs(observed) - tolerance).sum())
    return PermutationResult(
        observed=observed,
        replicates=replicates,
        n_extreme=n_extreme,
        p_value=(1 + n_extreme) / (n_permutations + 1),
        tolerance=tolerance,
    )


def plugin_se_of_mean(values: FloatArray) -> float:
    """Return the exact plug-in bootstrap SE of the mean.

    The formula is s * sqrt((n - 1) / n) / sqrt(n), with s the sample SD
    (ddof = 1). With B -> infinity the bootstrap SE of the mean converges to this
    value, so comparing the two checks the resampling code.
    """
    values = np.asarray(values, dtype=np.float64)
    n = len(values)
    return float(values.std(ddof=1) * np.sqrt((n - 1) / n) / np.sqrt(n))


def order_statistic_interval(values: FloatArray, level: float) -> tuple[float, float]:
    """Distribution-free (sign-test) confidence interval for a median.

    The interval is [x_(k), x_(n-k+1)] for the largest k with
    P(Binomial(n, 1/2) <= k - 1) <= (1 - level) / 2, so its coverage is at
    least ``level`` for any continuous distribution. Used as a cross-check
    on the bootstrap interval for median(d).

    Raises
    ------
    ValueError
        If ``n`` is too small for any order-statistic interval at ``level``.
    """
    if not 0 < level < 1:
        raise ValueError(f"level must be in (0, 1), got {level}")
    ordered = np.sort(np.asarray(values, dtype=np.float64))
    if np.isnan(ordered).any():
        raise ValueError("values must not contain NaN")
    n = len(ordered)
    alpha_half = (1 - level) / 2
    # Exact binomial tail with integer arithmetic: P(B <= j) = sum C(n, i) / 2^n.
    total = 2**n
    cumulative = 0
    k = 0
    for j in range(n // 2 + 1):
        cumulative += math.comb(n, j)
        if cumulative / total > alpha_half:
            break
        k = j + 1
    if k == 0:
        raise ValueError(f"n = {n} is too small for a {level:.0%} interval")
    return float(ordered[k - 1]), float(ordered[n - k])


def cluster_bootstrap_median(
    values: FloatArray,
    clusters: NDArray[np.int64],
    *,
    name: str,
    n_bootstrap: int,
    rng: np.random.Generator,
    level: float = 0.95,
    n_batches: int = 10,
) -> BootstrapResult:
    """Bootstrap the median by resampling whole clusters (for example, states).

    Each draw picks as many clusters as there are, with replacement, and
    takes the median of every value in the picked clusters (a cluster
    picked twice counts twice). Correlation within a cluster is kept, so
    the interval is wider than a unit-level bootstrap when units in the
    same cluster move together.

    Notes
    -----
    The median of the resample is computed as a weighted median over the
    sorted values, with each value weighted by how many times its cluster
    was drawn. For an even total the two middle values are averaged, which
    matches ``numpy.median`` on the expanded sample.
    """
    values = np.asarray(values, dtype=np.float64)
    clusters = np.asarray(clusters, dtype=np.int64)
    if values.shape != clusters.shape or np.isnan(values).any():
        raise ValueError("values and clusters must match and values must not be NaN")
    if n_bootstrap % n_batches != 0:
        raise ValueError("n_bootstrap must be a multiple of n_batches")
    order = np.argsort(values, kind="stable")
    sorted_values = values[order]
    _, cluster_index = np.unique(clusters[order], return_inverse=True)
    n_clusters = int(cluster_index.max()) + 1
    batch_size = n_bootstrap // n_batches
    replicates = np.empty(n_bootstrap)
    for batch in range(n_batches):
        picks = rng.integers(0, n_clusters, size=(batch_size, n_clusters))
        times_drawn = np.stack([np.bincount(p, minlength=n_clusters) for p in picks])
        weights = times_drawn[:, cluster_index]  # (batch, n) weight of each value
        cumulative = np.cumsum(weights, axis=1)
        total = cumulative[:, -1]
        lower_position = (total - 1) // 2  # 0-based positions in the expanded sample
        upper_position = total // 2
        lower = (cumulative > lower_position[:, None]).argmax(axis=1)
        upper = (cumulative > upper_position[:, None]).argmax(axis=1)
        block = slice(batch * batch_size, (batch + 1) * batch_size)
        replicates[block] = (sorted_values[lower] + sorted_values[upper]) / 2
    return _make_result(name, float(np.median(values)), replicates, level, n_batches)
