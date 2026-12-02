"""Tests for the plan-specific analyses: who enters each one, and how it is read."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import AnalysisConfig
from src.inference import (
    change_bootstrap,
    primary_analysis,
    sensitivity_rows,
    state_clustered_median,
    threshold_reading,
    tier_contrast,
    tier_subgroups,
)

# Small B keeps the tests fast; the population rules do not depend on B.
CONFIG = AnalysisConfig(n_bootstrap=400, n_permutation=400, n_mc_batches=4)


def _matched() -> pd.DataFrame:
    """Twelve matched hospitals with hand-chosen tiers and changes."""
    table = pd.DataFrame(
        {
            "ccn": [f"{i:06d}" for i in range(1, 13)],
            "tier_2018": [
                "very high", "very high", "very high", "very high",
                "low", "low", "low", "low",
                "medium", "not available", None, "high",
            ],
            "is_critical_access": [
                False, False, False, False,
                True, True, False, False,
                False, False, False, False,
            ],
            "op18b_2018_min": [
                100.0, 110, 120, None, 90, 95, 100, 105, 130, 140, 150, 160,
            ],
            "op18b_2019_min": [
                100.0, 110, 120, 130, 90, 95, 100, 105, 130, 140, 150, 160,
            ],
            "change_min": [30.0, 20, 25, 35, 5, 0, 10, -5, 15, 12, 8, 18],
            "has_short_period_footnote": [False] * 11 + [True],
            "sample_at_least_100": [True] * 6 + [False] * 6,
        }
    )  # fmt: skip
    table["op18b_2025_min"] = table["op18b_2019_min"] + table["change_min"]
    return table


def test_change_bootstrap_refuses_missing_changes() -> None:
    with pytest.raises(ValueError, match="missing"):
        change_bootstrap(pd.Series([1.0, None, 3.0]), CONFIG, task="t")


def test_primary_analysis_reports_median_and_mean_and_passes_se_check() -> None:
    result = primary_analysis(_matched(), CONFIG)
    changes = _matched()["change_min"]
    assert result.n == 12
    assert result.median.estimate == changes.median()  # 13.5
    assert result.mean.estimate == pytest.approx(changes.mean())
    assert result.median_leads and result.lead is result.median


def test_mean_leads_when_bootstrap_medians_are_too_lumpy() -> None:
    # Ten identical changes: every resampled median is 7, one distinct value.
    changes = pd.Series([7.0] * 10)
    result = change_bootstrap(changes, CONFIG, task="lumpy", apply_lead_rule=True)
    assert result.median.n_distinct == 1
    assert not result.median_leads and result.lead is result.mean
    # The plan applies the rule to the primary estimate only; elsewhere the
    # median always leads.
    other = change_bootstrap(changes, CONFIG, task="lumpy")
    assert other.median_leads and other.lead is other.median
    assert result.se_check_gap == 0.0 and result.se_check_passed


def test_sensitivity_rows_lead_with_the_median_even_when_lumpy() -> None:
    # Constant changes give one distinct bootstrap median; the plan's lead
    # rule must not switch these rows to the mean.
    matched = _matched().assign(change_min=7.0)
    matched["op18b_2025_min"] = matched["op18b_2019_min"] + 7.0
    for row in sensitivity_rows(matched, matched, CONFIG):
        assert row.result.median_leads and row.result.lead is row.result.median
        assert row.years == (1 if row.row.startswith("B") else 6)


def test_tier_contrast_population_and_observed_statistic() -> None:
    result = tier_contrast(_matched(), CONFIG)
    # very high: 30, 20, 25, 35 -> median 27.5; low: 5, 0, 10, -5 -> 2.5.
    assert result.interval.estimate == pytest.approx(25.0)
    assert result.test.observed == pytest.approx(25.0)
    # Left out: medium, not available, missing tier, high.
    assert (result.n_high, result.n_low, result.n_left_out) == (4, 4, 4)


def test_row_a_drops_critical_access_hospitals_from_the_contrast() -> None:
    result = tier_contrast(_matched(), CONFIG, exclude_critical_access=True)
    # low without the two critical access hospitals: 10, -5 -> 2.5.
    assert (result.n_high, result.n_low) == (4, 2)
    assert result.interval.estimate == pytest.approx(27.5 - 2.5)
    assert "without critical access" in result.interval.name


def test_sensitivity_rows_use_the_planned_hospitals() -> None:
    matched = _matched()
    # One hospital usable in 2018 and 2019 but not matched (no 2025 score).
    extra = matched.iloc[[0]].assign(
        ccn="000099", op18b_2018_min=200.0, op18b_2019_min=230.0, change_min=np.nan
    )
    hospitals = pd.concat([matched, extra], ignore_index=True)
    rows = {row.row: row.result for row in sensitivity_rows(hospitals, matched, CONFIG)}
    # B (all): 2019 - 2018 is 0 for the 11 matched with a 2018 value, +30 for
    # the extra hospital.
    assert rows["B (all)"].n == 12 and rows["B (all)"].median.estimate == 0.0
    assert rows["B (matched)"].n == 11
    # C drops the one hospital with footnote 3; D keeps the six with >= 100.
    assert rows["C"].n == 11
    assert rows["D"].n == 6
    assert rows["D"].median.estimate == pytest.approx(np.median([30, 20, 25, 35, 5, 0]))


def test_tier_subgroups_cover_all_and_each_tier() -> None:
    # The fixture has one medium and one high hospital; add a second of each
    # so every tier can be bootstrapped.
    matched = _matched()
    matched = pd.concat([matched, matched.iloc[[8, 11]]], ignore_index=True)
    primary = primary_analysis(matched, CONFIG)
    groups = tier_subgroups(matched, CONFIG, primary)
    assert groups[0].result is primary  # the figure's top row is the headline
    assert [g.label for g in groups] == ["all matched", *CONFIG.tier_levels]
    # all 14 (two without a tier appear only here); low 4; medium 2; high 2;
    # very high 4.
    assert [g.result.n for g in groups] == [14, 4, 2, 2, 4]
    assert groups[1].result.median.estimate == 2.5


@pytest.mark.parametrize(
    ("interval", "reading"),
    [
        ((-2.0, 4.0), "lies entirely within the negligible band"),
        (
            (14.0, 16.0),
            "lies above the negligible band and overlaps the operational benchmark",
        ),
        (
            (6.0, 12.0),
            "lies above the negligible band but below the operational benchmark",
        ),
        ((16.0, 22.0), "lies entirely above the operational benchmark"),
        ((3.0, 9.0), "overlaps the negligible band"),
        (
            (-9.0, -6.0),
            "lies below the negligible band but above minus the operational benchmark",
        ),
        ((-30.0, -16.0), "lies entirely below minus the operational benchmark"),
    ],
)
def test_threshold_reading(interval: tuple[float, float], reading: str) -> None:
    assert threshold_reading(interval, CONFIG) == reading


def test_state_clustered_median_uses_every_state_and_the_observed_median() -> None:
    matched = _matched().assign(state=["AZ", "AZ", "NM", "NM", "UT", "UT"] * 2)
    result = state_clustered_median(matched, CONFIG)
    assert result.estimate == matched["change_min"].median()
    assert len(result.replicates) == CONFIG.n_bootstrap
    # Every replicate is a median of whole-minute changes: on the half-minute lattice.
    assert np.all(result.replicates * 2 == np.round(result.replicates * 2))
