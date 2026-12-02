"""Tests for descriptive summaries (hand-computed expectations)."""

from __future__ import annotations

import pandas as pd
import pytest

from src.config import AnalysisConfig
from src.describe import (
    DROPPED_LABEL,
    MATCHED_LABEL,
    attrition_summary,
    baseline_gap_minutes,
    display_table,
    dropout_comparison,
    tier_summary,
    year_summary,
)

CONFIG = AnalysisConfig()


def _hospitals() -> pd.DataFrame:
    table = pd.DataFrame(
        {
            "ccn": ["000001", "000002", "000003", "000004", "000005"],
            "op18b_2019_min": [100.0, 140.0, 120.0, 90.0, None],
            "op18b_2025_min": [130.0, 150.0, None, None, 160.0],
            "tier_2018": ["low", "very high", "low", "low", None],
            "hospital_type": [
                "Critical Access Hospitals",
                "Acute Care Hospitals",
                "Critical Access Hospitals",
                "Acute Care Hospitals",
                "Acute Care Hospitals",
            ],
            "hospital_type_2025": [
                "Critical Access Hospitals",
                "Acute Care Hospitals",
                "Rural Emergency Hospital",
                None,
                "Acute Care Hospitals",
            ],
            "sample_2025": [100.0, 300.0, None, None, 50.0],
        }
    )
    table["change_min"] = table["op18b_2025_min"] - table["op18b_2019_min"]
    return table


def test_attrition_summary_collapses_footnotes_and_shares_sum_to_one() -> None:
    attrition = pd.DataFrame(
        {
            "status_2019": ["numeric", "not available", "not available", "numeric"],
            "status_2025": ["numeric", "numeric", "numeric", "not listed"],
            "footnotes_2019": ["-", "5", "19", "-"],
            "footnotes_2025": ["-", "-", "-", "-"],
            "n_hospitals": [6, 1, 2, 1],
        }
    )
    summary = attrition_summary(attrition)
    columns = ["status_2019", "status_2025", "n_hospitals"]
    assert summary[columns].to_numpy().tolist() == [
        ["numeric", "numeric", 6],
        ["not available", "numeric", 3],
        ["numeric", "not listed", 1],
    ]
    assert summary["share"].sum() == pytest.approx(1.0)


def test_dropout_comparison_and_baseline_gap() -> None:
    table = dropout_comparison(_hospitals(), CONFIG).set_index("group")
    matched, dropped = table.loc[MATCHED_LABEL], table.loc[DROPPED_LABEL]
    # Matched: 000001 (100) and 000002 (140). Dropped: 000003 (120), 000004 (90).
    assert matched["n"] == 2 and dropped["n"] == 2
    assert matched["median 2019 (min)"] == 120.0
    assert dropped["median 2019 (min)"] == 105.0
    assert matched["critical access"] == 0.5
    assert dropped["tier low"] == 1.0
    assert dropped["now Rural Emergency Hospital"] == 1
    # Dropouts were 15 minutes faster at baseline.
    assert baseline_gap_minutes(_hospitals(), CONFIG) == -15.0


def test_year_summary_uses_matched_rows() -> None:
    matched = _hospitals().dropna(subset=["op18b_2019_min", "op18b_2025_min"])
    summary = year_summary(matched).set_index("quantity (min)")
    assert summary.loc["2019", "median"] == 120.0
    assert summary.loc["2025", "median"] == 140.0
    assert summary.iloc[2]["median"] == 20.0  # changes are 30 and 10
    assert summary.iloc[2]["mean"] == 20.0
    assert summary["n"].tolist() == [2, 2, 2]


def test_tier_summary_orders_tiers_and_labels_missing() -> None:
    hospitals = _hospitals()
    hospitals.loc[4, "op18b_2019_min"] = 150.0  # make 000005 a matched pair too
    hospitals["change_min"] = hospitals["op18b_2025_min"] - hospitals["op18b_2019_min"]
    matched = hospitals.dropna(subset=["change_min"])
    summary = tier_summary(matched, CONFIG)
    assert summary["2018 volume tier"].tolist() == ["low", "very high", "missing"]
    assert summary["median change (min)"].tolist() == [30.0, 10.0, 10.0]


def test_display_table_hides_index_and_formats_numbers() -> None:
    frame = pd.DataFrame({"n": [1234], "share": [0.12345], "minutes": [3.14159]})
    html = display_table(frame, percent=("share",)).to_html()
    assert "1,234" in html
    assert "12.3%" in html
    assert "3.1" in html and "3.14" not in html
    assert '<th class="blank level0"' not in html  # index column is hidden
