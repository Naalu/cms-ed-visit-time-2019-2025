"""The pre-specified analyses from ANALYSIS_PLAN.md, built on src.resample.

``resample`` knows nothing about hospitals; this module knows which
hospitals enter each analysis, which random stream each analysis uses,
and how a result is read against the practical thresholds. Every number
in the report's inference sections comes from a function here, so the
population rules are written (and tested) once.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import AnalysisConfig
from src.resample import (
    BootstrapResult,
    PermutationResult,
    bootstrap,
    bootstrap_difference,
    cluster_bootstrap_median,
    mean_of_rows,
    median_of_rows,
    permutation_test,
    plugin_se_of_mean,
    task_rng,
)

MEDIAN_LABEL = "median(d)"
MEAN_LABEL = "mean(d)"
SE_CHECK_TOLERANCE = 0.03
"""Plan's code check: |SE_boot(mean) - plug-in SE| / (s / sqrt(n)) < 0.03."""


@dataclass(frozen=True)
class PrimaryResult:
    """The graded analysis: paired bootstrap of median(d) and mean(d).

    Attributes
    ----------
    median, mean
        Bootstrap results computed on the same resamples.
    n
        Number of matched hospitals.
    plugin_se
        Exact plug-in bootstrap SE of the mean (code check).
    se_check_gap
        |SE_boot(mean) - plugin_se| / (s / sqrt(n)); must be below 0.03.
    median_leads
        False when the lead rule was applied and the median's bootstrap
        distribution has fewer distinct values than the plan's minimum, in
        which case the mean leads. Always True when the rule was not applied.
    """

    median: BootstrapResult
    mean: BootstrapResult
    n: int
    plugin_se: float
    se_check_gap: float
    median_leads: bool

    @property
    def lead(self) -> BootstrapResult:
        """The result the conclusion is stated in (the plan's lead rule)."""
        return self.median if self.median_leads else self.mean

    @property
    def se_check_passed(self) -> bool:
        """Whether the bootstrap SE of the mean matches its plug-in value."""
        return self.se_check_gap < SE_CHECK_TOLERANCE


def change_bootstrap(
    change_min: pd.Series,
    config: AnalysisConfig,
    task: str,
    *,
    apply_lead_rule: bool = False,
) -> PrimaryResult:
    """Bootstrap median and mean change for one set of hospitals.

    Parameters
    ----------
    change_min
        One change score per hospital (missing values are not allowed:
        pass matched pairs only).
    config
        Supplies B, the batch count, the confidence level and the seed.
    task
        Name of the random stream (see ``resample.task_rng``). Each
        analysis uses its own name so its draws do not depend on the others.
    apply_lead_rule
        Apply the plan's lumpiness rule (mean leads when the bootstrap
        medians take too few distinct values). ANALYSIS_PLAN.md applies it
        to the primary estimate only, so it is off by default.
    """
    if change_min.isna().any():
        raise ValueError("change scores must not be missing (use matched pairs)")
    values = change_min.to_numpy(dtype=np.float64)
    results = bootstrap(
        values,
        {MEDIAN_LABEL: median_of_rows, MEAN_LABEL: mean_of_rows},
        n_bootstrap=config.n_bootstrap,
        rng=task_rng(config.seed, task),
        level=config.ci_level,
        n_batches=config.n_mc_batches,
    )
    median, mean = results[MEDIAN_LABEL], results[MEAN_LABEL]
    plugin = plugin_se_of_mean(values)
    s_over_root_n = values.std(ddof=1) / np.sqrt(len(values))
    return PrimaryResult(
        median=median,
        mean=mean,
        n=len(values),
        plugin_se=plugin,
        # With no spread at all both SEs are exactly zero and agree.
        se_check_gap=(
            0.0 if s_over_root_n == 0 else float(abs(mean.se - plugin) / s_over_root_n)
        ),
        median_leads=(
            not apply_lead_rule
            or median.n_distinct >= config.min_distinct_bootstrap_medians
        ),
    )


def primary_analysis(matched: pd.DataFrame, config: AnalysisConfig) -> PrimaryResult:
    """Run the graded analysis on the matched pairs."""
    return change_bootstrap(
        matched["change_min"], config, task="primary", apply_lead_rule=True
    )


@dataclass(frozen=True)
class ContrastResult:
    """The tier contrast T = median d (very high) - median d (low).

    Attributes
    ----------
    interval
        Bootstrap of T, resampling within each tier (reported first).
    test
        Permutation test of exchangeable tier labels.
    n_high, n_low
        Hospitals in each tier of the contrast.
    n_left_out
        Matched hospitals outside the contrast: other tiers, "not
        available", no 2018 tier at all, and (for row A) critical access
        hospitals.
    """

    interval: BootstrapResult
    test: PermutationResult
    n_high: int
    n_low: int
    n_left_out: int


def tier_contrast(
    matched: pd.DataFrame,
    config: AnalysisConfig,
    *,
    exclude_critical_access: bool = False,
) -> ContrastResult:
    """Run the pre-specified tier contrast (or sensitivity row A).

    Parameters
    ----------
    matched
        Matched pairs with ``tier_2018``, ``change_min`` and
        ``is_critical_access``.
    exclude_critical_access
        Row A: drop critical access hospitals before forming the contrast.
        Its p-value is descriptive only (ANALYSIS_PLAN.md).
    """
    high_label, low_label = config.tier_contrast
    pool = (
        matched.loc[~matched["is_critical_access"]]
        if exclude_critical_access
        else matched
    )
    high = pool.loc[pool["tier_2018"].eq(high_label), "change_min"].to_numpy(np.float64)
    low = pool.loc[pool["tier_2018"].eq(low_label), "change_min"].to_numpy(np.float64)
    suffix = " without critical access" if exclude_critical_access else ""
    name = f"T = median d ({high_label}) {chr(0x2212)} median d ({low_label}){suffix}"
    interval = bootstrap_difference(
        high,
        low,
        median_of_rows,
        name=name,
        n_bootstrap=config.n_bootstrap,
        rng=task_rng(config.seed, f"tier contrast bootstrap{suffix}"),
        level=config.ci_level,
        n_batches=config.n_mc_batches,
    )
    test = permutation_test(
        high,
        low,
        median_of_rows,
        n_permutations=config.n_permutation,
        rng=task_rng(config.seed, f"tier contrast permutation{suffix}"),
    )
    return ContrastResult(
        interval=interval,
        test=test,
        n_high=len(high),
        n_low=len(low),
        n_left_out=len(matched) - len(high) - len(low),
    )


@dataclass(frozen=True)
class SensitivityRow:
    """One row of the sensitivity table: the primary estimate on another set."""

    row: str
    description: str
    result: PrimaryResult
    years: int
    """Length of the change interval: 1 for the pre-period rows, else 6."""


def sensitivity_rows(
    hospitals: pd.DataFrame, matched: pd.DataFrame, config: AnalysisConfig
) -> list[SensitivityRow]:
    """Recompute median(d) under the plan's sensitivity rows B, C and D.

    Row A changes the tier contrast, not median(d); see ``tier_contrast``.

    * B (all): change 2018 -> 2019 for every hospital with usable scores in
      both of those releases, whatever its 2025 status.
    * B (matched): the same change for hospitals in the primary matched set.
    * C: matched pairs without footnote 3 in either year.
    * D: matched pairs with at least 100 abstracted charts in both years.
    """
    pre_all = hospitals.loc[
        hospitals["op18b_2018_min"].notna() & hospitals["op18b_2019_min"].notna()
    ]
    pre_matched = matched.loc[matched["op18b_2018_min"].notna()]
    rows = [
        (
            "B (all)",
            "2018 to 2019, all hospitals usable in both",
            pre_all["op18b_2019_min"] - pre_all["op18b_2018_min"],
        ),
        (
            "B (matched)",
            "2018 to 2019, hospitals in the matched set",
            pre_matched["op18b_2019_min"] - pre_matched["op18b_2018_min"],
        ),
        (
            "C",
            "Matched, no footnote 3 in either year",
            matched.loc[~matched["has_short_period_footnote"], "change_min"],
        ),
        (
            "D",
            "Matched, at least 100 charts in both years",
            matched.loc[matched["sample_at_least_100"], "change_min"],
        ),
    ]
    return [
        SensitivityRow(
            row,
            description,
            change_bootstrap(change, config, f"sensitivity {row}"),
            years=1 if row.startswith("B") else 6,
        )
        for row, description, change in rows
    ]


@dataclass(frozen=True)
class SubgroupResult:
    """median(d) and mean(d) for one labelled group of matched hospitals."""

    label: str
    result: PrimaryResult


def tier_subgroups(
    matched: pd.DataFrame, config: AnalysisConfig, primary: PrimaryResult
) -> list[SubgroupResult]:
    """Return the primary result followed by a median(d) bootstrap for each tier.

    The first row reuses ``primary`` so a figure's top row and the headline
    come from the same resamples. Tier intervals are exploratory
    (ANALYSIS_PLAN.md: comparisons other than the one pre-specified
    contrast get intervals only, no p-values). Hospitals with no 2018 tier
    appear only in the first row.
    """
    tiers = [
        SubgroupResult(
            tier,
            change_bootstrap(
                matched.loc[matched["tier_2018"].eq(tier), "change_min"],
                config,
                f"subgroup {tier}",
            ),
        )
        for tier in config.tier_levels
    ]
    return [SubgroupResult("all matched", primary), *tiers]


def state_clustered_median(
    matched: pd.DataFrame, config: AnalysisConfig
) -> BootstrapResult:
    """median(d) with an interval from resampling whole states.

    An addition to the plan (logged in ANALYSIS_PLAN.md): hospitals in the
    same state share payers, policy and labor markets, so resampling states
    shows how much the hospital-level interval understates uncertainty.
    """
    states = pd.factorize(matched["state"])[0].astype(np.int64)
    return cluster_bootstrap_median(
        matched["change_min"].to_numpy(dtype=np.float64),
        states,
        name="median(d), states resampled",
        n_bootstrap=config.n_bootstrap,
        rng=task_rng(config.seed, "primary state clusters"),
        level=config.ci_level,
        n_batches=config.n_mc_batches,
    )


def threshold_reading(interval: tuple[float, float], config: AnalysisConfig) -> str:
    """Say where a change interval lies relative to the practical thresholds.

    Returns one of a fixed set of phrases, so the conclusion's wording is
    decided by the numbers and the pre-specified thresholds only.
    """
    lower, upper = interval
    negligible, operational = (
        config.negligible_threshold_min,
        config.operational_threshold_min,
    )
    if -negligible <= lower and upper <= negligible:
        return "lies entirely within the negligible band"
    if lower > operational:
        return "lies entirely above the operational benchmark"
    if upper < -operational:
        return "lies entirely below minus the operational benchmark"
    if lower > negligible:
        if upper >= operational:
            return (
                "lies above the negligible band and overlaps the operational benchmark"
            )
        return "lies above the negligible band but below the operational benchmark"
    if upper < -negligible:
        if lower <= -operational:
            return (
                "lies below the negligible band and overlaps minus the "
                "operational benchmark"
            )
        return (
            "lies below the negligible band but above minus the operational benchmark"
        )
    return "overlaps the negligible band"
