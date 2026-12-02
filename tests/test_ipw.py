"""Tests for plan-v2 extension E2 (inverse-probability weighting)."""

from __future__ import annotations

import dataclasses
from itertools import product

import numpy as np
import pandas as pd
import pytest

from src.config import AnalysisConfig, ExtensionConfig
from src.ipw import (
    CENSUS_REGIONS,
    PropensityModelError,
    c_statistic,
    census_region,
    fit_logistic,
    ipw_analysis,
    is_balanced,
    kish_ess,
    predict_logistic,
    propensity_covariates,
    sparse_levels,
    standardized_differences,
    truncated_inverse_weights,
    weighted_median,
)
from src.resample import task_rng

CONFIG = dataclasses.replace(AnalysisConfig(), n_mc_batches=4)
EXTENSION = ExtensionConfig(n_ipw_bootstrap=40)


def test_census_regions_cover_every_state_once_and_reject_unknown_codes() -> None:
    codes = [code for region in CENSUS_REGIONS.values() for code in region]
    assert len(codes) == len(set(codes))
    assert len(codes) == 51  # 50 states and DC
    # Territories join the South (logged deviation from plan-v2).
    assert census_region(pd.Series(["AZ", "NY", "DC", "PR"])).tolist() == [
        "West",
        "Northeast",
        "South",
        "South",
    ]
    with pytest.raises(ValueError, match="ZZ"):
        census_region(pd.Series(["AZ", "ZZ"]))
    with pytest.raises(ValueError):
        census_region(pd.Series(["AZ", None]))


def test_logistic_fit_matches_the_saturated_closed_form() -> None:
    # One binary covariate: the MLE reproduces each group's log odds.
    x = np.repeat([0.0, 1.0], [40, 60])
    y = np.concatenate(
        [np.repeat([1.0, 0.0], [10, 30]), np.repeat([1.0, 0.0], [45, 15])]
    )
    coef = fit_logistic(x[:, np.newaxis], y)

    def logit(p: float) -> float:
        return float(np.log(p / (1 - p)))

    assert coef[0] == pytest.approx(logit(10 / 40))
    assert coef[1] == pytest.approx(logit(45 / 60) - logit(10 / 40))


def test_logistic_fit_solves_the_score_equations() -> None:
    rng = task_rng(0, "logit")
    design = rng.normal(size=(500, 3))
    truth = 0.5 + design @ np.array([1.0, -0.5, 0.25])
    y = (rng.uniform(size=500) < 1 / (1 + np.exp(-truth))).astype(float)
    coef = fit_logistic(design, y)
    fitted = predict_logistic(design, coef)
    x = np.column_stack([np.ones(500), design])
    np.testing.assert_allclose(x.T @ (y - fitted), 0.0, atol=1e-8)


def test_covariates_merge_the_sparse_levels() -> None:
    reporters = pd.DataFrame(
        {
            "op18b_2019_min": [100.0, 120.0, 140.0, 160.0, 180.0, 200.0],
            "tier_2018": ["low", "medium", "high", "very high", "not available", None],
            "state": ["NY", "OH", "TX", "AZ", "PR", "NY"],
            "is_critical_access": [False, True, False, False, False, True],
        }
    )
    covariates = propensity_covariates(reporters, CONFIG)
    assert list(covariates.columns) == [
        "2019 value (centered)",
        "2019 value squared",
        "tier: medium",
        "tier: high or very high",
        "tier: not available or missing",
        "critical access",
        "region: Midwest",
        "region: South",
        "region: West",
    ]
    assert covariates["tier: high or very high"].tolist() == [0, 0, 1, 1, 0, 0]
    assert covariates["tier: not available or missing"].tolist() == [0, 0, 0, 0, 1, 1]
    assert covariates["region: South"].tolist() == [0, 0, 1, 0, 1, 0]
    assert covariates["2019 value (centered)"].sum() == pytest.approx(0.0)


def test_logistic_fit_refuses_separated_data() -> None:
    x = np.arange(20.0)[:, np.newaxis]
    y = (x[:, 0] >= 10).astype(float)
    with pytest.raises(PropensityModelError):
        fit_logistic(x, y)


def test_far_outlier_with_outcome_zero_does_not_stop_the_fit() -> None:
    # A quadratic term sends one far, lost point's probability to about 0;
    # the MLE still exists and the fit returns it.
    rng = task_rng(0, "outlier")
    core = rng.normal(0, 1.5, 300)
    keep = rng.uniform(size=300) < 1 / (1 + np.exp(-(2 - core**2)))
    x = np.concatenate([core, [8.0]])
    y = np.concatenate([keep.astype(float), [0.0]])
    design = np.column_stack([x, x**2])
    coef = fit_logistic(design, y)
    fitted = predict_logistic(design, coef)
    assert fitted[-1] < 1e-6
    full = np.column_stack([np.ones(301), design])
    np.testing.assert_allclose(full.T @ (y - fitted), 0.0, atol=1e-7)


def test_zero_probability_has_no_inverse_weight() -> None:
    with pytest.raises(PropensityModelError):
        truncated_inverse_weights(np.array([0.5, 0.0]), (1.0, 99.0))


def test_truncated_inverse_weights_clip_at_the_weight_percentiles() -> None:
    probabilities = np.array([0.05, 0.25, 0.5, 0.5, 1.0])
    # Weights 20, 4, 2, 2, 1; the 0th and 50th percentiles are 1 and 2.
    weights = truncated_inverse_weights(probabilities, (0.0, 50.0))
    assert weights.tolist() == [2.0, 2.0, 2.0, 2.0, 1.0]


@pytest.mark.parametrize(
    ("values", "weights", "expected"),
    [
        ([3.0, 1.0, 2.0], [1.0, 1.0, 1.0], 2.0),
        # Cumulative weight is exactly 0.5 at 2, so average 2 and 3.
        ([1.0, 2.0, 3.0, 4.0], [1.0, 1.0, 1.0, 1.0], 2.5),
        # Tied values are pooled before accumulating.
        ([5.0, 1.0, 5.0], [1.0, 1.0, 1.0], 5.0),
        # A heavy weight pulls the median to its value.
        ([1.0, 2.0, 30.0], [1.0, 1.0, 5.0], 30.0),
        ([10.0, 20.0], [3.0, 1.0], 10.0),
    ],
)
def test_weighted_median_by_hand(
    values: list[float], weights: list[float], expected: float
) -> None:
    assert weighted_median(np.array(values), np.array(weights)) == expected


def test_weighted_median_with_equal_weights_is_the_ordinary_median() -> None:
    values = task_rng(0, "wm").integers(-20, 40, size=301).astype(float)
    assert weighted_median(values, np.ones(301)) == np.median(values)


def test_kish_ess() -> None:
    assert kish_ess(np.ones(50)) == pytest.approx(50.0)
    assert kish_ess(np.array([1.0, 0.0, 0.0])) == pytest.approx(1.0)
    assert kish_ess(np.array([2.0, 1.0, 1.0])) == pytest.approx(16 / 6)


def test_c_statistic_matches_counting_all_pairs() -> None:
    rng = task_rng(0, "auc")
    scores = rng.integers(0, 6, size=60).astype(float)  # many ties
    outcome = rng.integers(0, 2, size=60).astype(float)
    pos, neg = scores[outcome == 1], scores[outcome == 0]
    brute = np.mean(
        [1.0 if a > b else 0.5 if a == b else 0.0 for a, b in product(pos, neg)]
    )
    assert c_statistic(scores, outcome) == pytest.approx(brute)
    assert c_statistic(np.array([0.1, 0.9]), np.array([0.0, 1.0])) == 1.0


def test_weights_that_restore_the_target_mean_give_zero_smd_after() -> None:
    covariates = pd.DataFrame({"x": [0.0, 1.0, 1.0, 1.0, 0.0, 0.0]})
    matched = np.array([True, True, True, True, False, False])
    # Target mean 1/2; matched mean 3/4 before. Weights 3, 1, 1, 1 -> 1/2.
    table = standardized_differences(
        covariates, matched, np.array([3.0, 1.0, 1.0, 1.0])
    )
    before, after = table.loc["x", ["SMD before", "SMD after"]].to_numpy(float)
    assert before > 0.3
    assert after == pytest.approx(0.0)


def _hospitals(n: int, seed: int, *, selective: bool) -> pd.DataFrame:
    rng = task_rng(seed, "ipw table")
    states = rng.choice(["NY", "OH", "TX", "AZ"], size=n)  # all four regions
    x19 = rng.uniform(90, 250, size=n).round()
    tiers = rng.choice(["low", "medium", "high", "very high", "not available"], size=n)
    change = rng.integers(5, 26, size=n).astype(float)
    # Missing completely at random, or more often lost when slow in 2019.
    p_keep = 0.8 if not selective else 1 / (1 + np.exp((x19 - 260) / 40))
    kept = rng.uniform(size=n) < p_keep
    return pd.DataFrame(
        {
            "op18b_2019_min": x19,
            "tier_2018": tiers,
            "state": states,
            "is_critical_access": rng.uniform(size=n) < 0.2,
            "change_min": np.where(kept, change, np.nan),
        }
    )


def test_ipw_under_random_loss_is_balanced_and_close_to_the_plain_median() -> None:
    # Large enough that every level has at least 20 lost hospitals.
    hospitals = _hospitals(2000, 1, selective=False)
    result = ipw_analysis(hospitals, CONFIG, EXTENSION)
    plain = hospitals["change_min"].median()
    assert result.n_reporters == 2000
    assert result.n_matched == hospitals["change_min"].notna().sum()
    assert result.balanced
    assert abs(result.median.estimate - plain) <= 1.0
    assert 0.4 < result.c_statistic < 0.7
    assert len(result.median.replicates) == EXTENSION.n_ipw_bootstrap
    assert "not interpreted" not in result.reading(plain, CONFIG)


def test_ipw_is_reproducible_and_skips_hospitals_without_a_2019_score() -> None:
    hospitals = _hospitals(2000, 2, selective=True)
    hospitals.loc[:9, "op18b_2019_min"] = np.nan
    first = ipw_analysis(hospitals, CONFIG, EXTENSION)
    second = ipw_analysis(hospitals, CONFIG, EXTENSION)
    assert first.n_reporters == 1990
    np.testing.assert_array_equal(first.median.replicates, second.median.replicates)


def test_reading_declines_when_unbalanced_and_flags_a_large_shift() -> None:
    result = ipw_analysis(_hospitals(2000, 3, selective=False), CONFIG, EXTENSION)
    unbalanced = dataclasses.replace(result, balanced=False)
    assert unbalanced.reading(15.0, CONFIG) == "not balanced, so not interpreted"
    balanced = dataclasses.replace(result, balanced=True)
    far = result.median.estimate + 5.0
    assert "differs from the primary median" in balanced.reading(far, CONFIG)
    near = result.median.estimate + 4.5
    assert "differs" not in balanced.reading(near, CONFIG)


def test_sparse_levels_counts_every_level_including_the_references() -> None:
    reporters = pd.DataFrame(
        {
            "op18b_2019_min": np.linspace(100, 200, 8),
            "tier_2018": [
                "low",
                "low",
                "medium",
                "high",
                "very high",
                None,
                "low",
                "low",
            ],
            "state": ["NY", "NY", "OH", "TX", "AZ", "PR", "NY", "OH"],
            "is_critical_access": [
                False,
                True,
                False,
                False,
                False,
                False,
                False,
                False,
            ],
        }
    )
    matched = np.array([False, False, True, False, True, False, True, True])
    covariates = propensity_covariates(reporters, CONFIG)
    # Lost: rows 0 (low, NY, not CAH), 1 (low, NY, CAH), 3 (high, TX), 5 (none, PR).
    counts = sparse_levels(covariates, matched, minimum=100)
    assert counts["tier: low"] == 2
    assert counts["tier: high or very high"] == 1
    assert counts["tier: not available or missing"] == 1
    assert counts["tier: medium"] == 0
    assert counts["region: Northeast"] == 2
    assert counts["region: South"] == 2  # TX and PR
    assert counts["critical access"] == 1 and counts["not critical access"] == 3
    assert sparse_levels(covariates, matched, minimum=0) == {}


def test_too_sparse_a_level_stops_the_analysis() -> None:
    with pytest.raises(PropensityModelError, match="fewer than 20 lost"):
        ipw_analysis(_hospitals(300, 4, selective=False), CONFIG, EXTENSION)


def test_balance_rule_at_its_edges() -> None:
    limit, share = EXTENSION.max_weighted_smd, EXTENSION.min_ess_fraction
    ok = pd.DataFrame({"SMD after": [limit, -limit, 0.0]})
    assert is_balanced(ok, share * 100, 100, EXTENSION)  # both edges inclusive
    too_far = pd.DataFrame({"SMD after": [0.0, -(limit + 1e-9)]})
    assert not is_balanced(too_far, 100.0, 100, EXTENSION)
    assert not is_balanced(ok, share * 100 - 1e-9, 100, EXTENSION)


def test_logistic_fit_is_unchanged_by_rescaling_a_covariate() -> None:
    rng = task_rng(5, "scale")
    x = rng.normal(150, 40, 400)
    y = (rng.uniform(size=400) < 1 / (1 + np.exp(-(x - 150) / 30))).astype(float)
    centered = x - x.mean()
    coef = fit_logistic(np.column_stack([centered, centered**2]), y)
    coef_minutes = fit_logistic(
        np.column_stack([centered / 60, (centered / 60) ** 2]), y
    )
    np.testing.assert_allclose(coef_minutes[1:], coef[1:] * [60, 3600], rtol=1e-8)
    assert coef_minutes[0] == pytest.approx(coef[0])


def test_constant_column_is_refused() -> None:
    with pytest.raises(PropensityModelError, match="constant"):
        fit_logistic(
            np.column_stack([np.ones(10), np.arange(10.0)]), np.tile([0.0, 1.0], 5)
        )
