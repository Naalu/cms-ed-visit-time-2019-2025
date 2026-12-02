"""Tests for plan-v2 extension E1 (trajectory), on hand-built tables."""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from src.clean import DataRuleError
from src.config import AnalysisConfig, ExtensionConfig
from src.trajectory import (
    YEARS,
    all_reporter_medians,
    early_share_reading,
    panel_attrition,
    recent_step_reading,
    trajectory_bootstrap,
    trajectory_table,
    year_column,
)

CONFIG = dataclasses.replace(AnalysisConfig(), n_bootstrap=200, n_mc_batches=4)
EXTENSION = ExtensionConfig()
CUTOFFS = EXTENSION.early_share_cutoffs


def _scores(rows: list[tuple[int, str, float | None, str]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["year", "ccn", "score_min", "footnote_codes"])


def _matched(values: dict[str, dict[int, float | None]]) -> pd.DataFrame:
    records = []
    for ccn, by_year in values.items():
        later, earlier = by_year[2025], by_year[2019]
        assert later is not None and earlier is not None
        records.append(
            {
                "ccn": ccn,
                "state": "AZ",
                "tier_2018": "low",
                "is_critical_access": False,
                "change_min": later - earlier,
                year_column(2018): by_year.get(2018),
                year_column(2019): by_year[2019],
                year_column(2025): by_year[2025],
            }
        )
    return pd.DataFrame.from_records(records).astype(
        {year_column(2018): float, year_column(2019): float, year_column(2025): float}
    )


def _scores_from(values: dict[str, dict[int, float | None]]) -> pd.DataFrame:
    rows = [
        (year, ccn, score, "" if score is not None else "5")
        for ccn, by_year in values.items()
        for year, score in by_year.items()
    ]
    return _scores(rows).astype({"score_min": float})


@pytest.mark.parametrize(
    ("interval", "expected"),
    [
        ((0.7, 0.9), "most of the change had arrived by 2021"),
        ((0.1, 0.3), "most of the change came after 2021"),
        ((0.5, 0.9), "the data cannot place when the change arrived"),
        # Strictly above / below: an endpoint on a cutoff does not count.
        ((2 / 3, 0.9), "the data cannot place when the change arrived"),
        (None, "the data cannot place when the change arrived"),
    ],
)
def test_early_share_reading(
    interval: tuple[float, float] | None, expected: str
) -> None:
    assert early_share_reading(interval, CUTOFFS) == expected


@pytest.mark.parametrize(
    ("interval", "expected"),
    [
        ((-5.0, 5.0), "roughly flat since 2023"),  # band edges included
        ((5.5, 9.0), "still rising"),
        ((-9.0, -5.5), "falling"),
        ((2.0, 7.0), "cannot tell"),
        ((-7.0, 7.0), "cannot tell"),
    ],
)
def test_recent_step_reading(interval: tuple[float, float], expected: str) -> None:
    assert recent_step_reading(interval, 5.0) == expected


VALUES: dict[str, dict[int, float | None]] = {
    "000001": {2018: 100, 2019: 100, 2021: 110, 2023: 112, 2025: 115},
    "000002": {2018: 140, 2019: 150, 2021: 160, 2023: 162, 2025: 165},
    "000003": {2018: None, 2019: 120, 2021: 130, 2023: 132, 2025: 135},
    "000004": {2018: 90, 2019: 95, 2021: None, 2023: 107, 2025: 110},
}


def test_trajectory_table_flags_the_five_year_panel() -> None:
    scores = _scores_from(VALUES)
    # Hospital 4 is not listed in 2021 at all; hospital 3 is listed in 2018
    # with no usable score.
    scores = scores.loc[~((scores["ccn"] == "000004") & (scores["year"] == 2021))]
    table = trajectory_table(_matched(VALUES), scores)
    assert table["in_panel"].tolist() == [True, True, False, False]
    assert table[year_column(2021)].tolist()[:3] == [110.0, 160.0, 130.0]


def test_trajectory_table_refuses_to_disagree_with_the_graded_pipeline() -> None:
    scores = _scores_from(VALUES)
    scores.loc[(scores["ccn"] == "000001") & (scores["year"] == 2019), "score_min"] = 99
    with pytest.raises(DataRuleError, match="op18b_2019_min"):
        trajectory_table(_matched(VALUES), scores)


def test_panel_attrition_counts_each_reason() -> None:
    scores = _scores_from(VALUES)
    scores = scores.loc[~((scores["ccn"] == "000004") & (scores["year"] == 2021))]
    attrition = panel_attrition(trajectory_table(_matched(VALUES), scores), scores)
    assert attrition.to_dict("records") == [
        {
            "year": 2018,
            "status": "not available",
            "footnote codes": "5",
            "hospitals": 1,
        },
        {"year": 2021, "status": "not listed", "footnote codes": "", "hospitals": 1},
    ]


def test_all_reporter_medians_ignore_unusable_scores() -> None:
    scores = _scores_from(VALUES)
    medians = all_reporter_medians(scores)
    assert medians.loc[2018, "hospitals"] == 3
    assert medians.loc[2018, "median (min)"] == 100.0
    assert medians.loc[2021, "median (min)"] == 130.0
    assert list(medians.index) == list(YEARS)


def _shifted_panel(n: int, offsets: dict[int, float]) -> pd.DataFrame:
    # Every hospital moves by the same amount each year, so every resample
    # gives exactly the same changes and steps.
    base = np.linspace(80, 200, n)
    values = {f"{i:06d}": {y: base[i] + offsets[y] for y in YEARS} for i in range(n)}
    return trajectory_table(_matched(values), _scores_from(values))


def test_bootstrap_recovers_known_steps_and_share() -> None:
    offsets = {2018: -2.0, 2019: 0.0, 2021: 12.0, 2023: 14.0, 2025: 15.0}
    result = trajectory_bootstrap(_shifted_panel(40, offsets), CONFIG, EXTENSION)
    assert result.n_panel == 40
    steps = result.steps_frame()
    assert steps["median step (min)"].tolist() == [2.0, 12.0, 2.0, 1.0]
    assert steps["years"].tolist() == [1, 2, 2, 2]
    assert steps["per year (min)"].tolist() == [2.0, 6.0, 1.0, 0.5]
    assert (steps["lower"] == steps["median step (min)"]).all()
    assert result.changes[2025].interval == (15.0, 15.0)
    assert result.early_share is not None
    assert result.early_share.estimate == pytest.approx(0.8)
    assert result.early_reading == "most of the change had arrived by 2021"
    assert result.recent_reading == "roughly flat since 2023"


def test_share_is_undefined_when_the_overall_change_is_not_positive() -> None:
    offsets = {2018: 0.0, 2019: 0.0, 2021: 3.0, 2023: 1.0, 2025: 0.0}
    result = trajectory_bootstrap(_shifted_panel(30, offsets), CONFIG, EXTENSION)
    assert result.early_share is None
    assert result.early_reading == "the data cannot place when the change arrived"


def test_share_is_undefined_when_some_resample_has_no_overall_change() -> None:
    # Eleven hospitals gain 1 minute by 2025 and ten gain nothing: the
    # observed median change is +1, but resamples with more zeros than ones
    # have median 0, where S is undefined.
    values: dict[str, dict[int, float | None]] = {
        f"{i:06d}": {
            2018: 100.0,
            2019: 100.0,
            2021: 101.0,
            2023: 101.0,
            2025: 101.0 if i < 11 else 100.0,
        }
        for i in range(21)
    }
    table = trajectory_table(_matched(values), _scores_from(values))
    result = trajectory_bootstrap(table, CONFIG, EXTENSION)
    assert result.changes[2025].estimate == 1.0
    assert (result.changes[2025].replicates <= 0).any()
    assert result.early_share is None
    assert result.early_reading == "the data cannot place when the change arrived"


def test_bootstrap_is_reproducible() -> None:
    offsets = {2018: -2.0, 2019: 0.0, 2021: 12.0, 2023: 14.0, 2025: 15.0}
    table = _shifted_panel(25, offsets)
    rng_noise = np.random.default_rng(0).normal(0, 5, size=(25, 5))
    for j, year in enumerate(YEARS):
        if year not in (2019, 2025, 2018):
            table[year_column(year)] += rng_noise[:, j]
    first = trajectory_bootstrap(table, CONFIG, EXTENSION)
    second = trajectory_bootstrap(table, CONFIG, EXTENSION)
    np.testing.assert_array_equal(
        first.levels[2021].replicates, second.levels[2021].replicates
    )


def test_committed_releases_stage_cleanly_and_agree_with_the_graded_pipeline() -> None:
    from src.clean import build_staged_data
    from src.config import DataSourceConfig
    from src.trajectory import staged_op18b_scores

    config = AnalysisConfig()
    scores = staged_op18b_scores(config, EXTENSION)
    assert not scores.duplicated(["year", "ccn"]).any()
    # One OP-18b row per hospital listed in each release (counts read before
    # the plan-v2 tag for 2021 and 2023).
    counts = scores.groupby("year").size()
    assert counts[2021] == 4_708 and counts[2023] == 4_647
    matched = build_staged_data(config, DataSourceConfig()).matched
    # Raises if the 2018, 2019 or 2025 values differ from the graded ones.
    table = trajectory_table(matched, scores)
    assert len(table) == len(matched) == 3_787
