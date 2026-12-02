"""Tests for value parsing, SQL staging and the analysis table.

Expected values are written out by hand from the rules in ANALYSIS_PLAN.md
("Rules for keys, scores and footnotes"), not taken from the code's output.
"""

from __future__ import annotations

import math
import sqlite3
from pathlib import Path

import pandas as pd
import pytest

from src.clean import (
    ANALYSIS_COLUMNS,
    DataRuleError,
    add_change_scores,
    build_database,
    has_footnote_code,
    matched_pairs,
    normalize_tier,
    parse_footnote_codes,
    parse_sample_size,
    parse_score,
    run_query,
    stage_measures,
    standardize_ccn,
    standardize_column_names,
    write_analysis_table,
)
from src.config import AnalysisConfig, SnapshotRole

SQL_DIR = Path(__file__).resolve().parents[1] / "sql"
CONFIG = AnalysisConfig()

# ---------------------------------------------------------------------------
# Value-level rules
# ---------------------------------------------------------------------------


def test_column_names_become_snake_case_with_aliases() -> None:
    frame = pd.DataFrame(columns=["Facility ID", "City/Town", "Measure ID"])
    assert list(standardize_column_names(frame).columns) == [
        "facility_id",
        "city_town",
        "measure_id",
    ]
    older = pd.DataFrame(columns=["Provider ID"])
    assert list(standardize_column_names(older).columns) == ["facility_id"]


def test_column_name_collision_raises() -> None:
    with pytest.raises(DataRuleError):
        standardize_column_names(pd.DataFrame(columns=["Facility ID", "Provider ID"]))


def test_ccn_keeps_leading_zeros_and_letters() -> None:
    ccns = pd.Series([" 010001", "0A0002", "670001 "])
    assert standardize_ccn(ccns).tolist() == ["010001", "0A0002", "670001"]


@pytest.mark.parametrize("bad", ["10001", "0100011", "0a0002", "01-001", ""])
def test_ccn_that_is_not_six_characters_raises(bad: str) -> None:
    with pytest.raises(DataRuleError):
        standardize_ccn(pd.Series(["010001", bad]))


def test_score_rule_numeric_positive_finite() -> None:
    parsed = parse_score(
        pd.Series(["207", " 45 ", "1e3", "Not Available", "", "0", "-3", "inf"])
    )
    expected_values = [207.0, 45.0, 1000.0, None, None, None, None, None]
    for got, want in zip(parsed["score_min"], expected_values, strict=True):
        assert (math.isnan(got) and want is None) or got == want
    assert parsed["invalid_reason"].tolist() == [
        None, None, None,
        "not numeric", "not numeric", "not positive", "not positive", "not numeric",
    ]  # fmt: skip


def test_footnotes_are_canonical_sorted_codes() -> None:
    codes = parse_footnote_codes(pd.Series(["3, 1", "1,3", "", "19", " 5 "]))
    assert codes.tolist() == ["1,3", "1,3", "", "19", "5"]


def test_unknown_footnote_format_raises() -> None:
    with pytest.raises(DataRuleError):
        parse_footnote_codes(pd.Series(["1, a"]))


def test_footnote_code_match_is_exact_not_substring() -> None:
    codes = pd.Series(["1,3", "13", "", None, "3"])
    # "13" must not count as containing code 3.
    assert has_footnote_code(codes, 3).tolist() == [True, False, False, False, True]


def test_tier_labels_are_case_insensitive() -> None:
    tiers = pd.Series(["Very High", "low", " Medium ", "Not Available"])
    assert normalize_tier(tiers, CONFIG.tier_levels).tolist() == [
        "very high",
        "low",
        "medium",
        "not available",
    ]
    with pytest.raises(DataRuleError):
        normalize_tier(pd.Series(["huge"]), CONFIG.tier_levels)


def test_sample_size_parses_integers_only() -> None:
    parsed = parse_sample_size(pd.Series(["394", "", "Not Available", " 12 "]))
    assert parsed.tolist()[0] == 394
    assert parsed.isna().tolist() == [False, True, True, False]
    assert parsed.tolist()[3] == 12


# ---------------------------------------------------------------------------
# SQL staging, pivot/join and attrition (small synthetic release)
# ---------------------------------------------------------------------------


def _timely(rows: list[tuple[str, str, str, str, str]]) -> pd.DataFrame:
    """Rows of (ccn, measure, score, sample, footnote) in raw-extract shape."""
    return pd.DataFrame(
        rows, columns=["facility_id", "measure_id", "score", "sample", "footnote"]
    )


def _info(rows: list[tuple[str, str]]) -> pd.DataFrame:
    return pd.DataFrame(
        [(c, t, "Proprietary", "AZ", "Yes") for c, t in rows],
        columns=[
            "ccn", "hospital_type", "hospital_ownership", "state",
            "emergency_services",
        ],
    )  # fmt: skip


@pytest.fixture
def staged() -> pd.DataFrame:
    extracts = {
        SnapshotRole.OUTCOME_2019: _timely([
            ("000001", "OP_18b", "100", "200", ""),
            ("000002", "OP_18b", "Not Available", "", "5"),
            ("000003", "OP_18b", "150", "90", "3"),
            ("000004", "OP_18b", "120", "300", ""),
            ("000001", "EDV", "low", "", ""),
        ]),
        SnapshotRole.OUTCOME_2025: _timely([
            ("000001", "OP_18b", "130", "250", ""),
            ("000002", "OP_18b", "140", "100", ""),
            ("000003", "OP_18b", "140", "150", ""),
            ("000005", "OP_18b", "160", "120", ""),
        ]),
        SnapshotRole.PRE_2018: _timely([
            ("000001", "OP_18b", "95", "210", ""),
            ("000009", "OP_18b", "99", "50", ""),  # only in 2018: not a hospital row
        ]),
        SnapshotRole.TIER_2018: _timely([
            ("000001", "EDV", "Very High", "", ""),
            ("000003", "EDV", "low", "", ""),
        ]),
    }  # fmt: skip
    return stage_measures(extracts, CONFIG)


@pytest.fixture
def info() -> pd.DataFrame:
    frames = [
        _info([("000001", "Acute Care Hospitals"),
               ("000003", "Critical Access Hospitals")])
        .assign(role="outcome_2019"),
        _info([("000001", "Acute Care Hospitals"),
               ("000005", "Rural Emergency Hospital")])
        .assign(role="outcome_2025"),
    ]  # fmt: skip
    return pd.concat(frames, ignore_index=True)


def test_duplicate_ccn_within_release_is_rejected(info: pd.DataFrame) -> None:
    extracts = {
        SnapshotRole.OUTCOME_2019: _timely([
            ("000001", "OP_18b", "100", "200", ""),
            ("000001", "OP_18b", "101", "200", ""),
        ])
    }  # fmt: skip
    with pytest.raises(sqlite3.IntegrityError):
        build_database(stage_measures(extracts, CONFIG), info, SQL_DIR)


def test_pivot_join_produces_one_row_per_outcome_hospital(
    staged: pd.DataFrame, info: pd.DataFrame
) -> None:
    connection = build_database(staged, info, SQL_DIR)
    wide = run_query(connection, SQL_DIR / "02_pivot_join.sql").set_index("ccn")
    connection.close()

    # 000009 is only in the 2018 file, so it is not an outcome-file hospital.
    assert wide.index.tolist() == ["000001", "000002", "000003", "000004", "000005"]
    h1 = wide.loc["000001"]
    assert (h1.op18b_2019_min, h1.op18b_2025_min, h1.op18b_2018_min) == (
        100.0,
        130.0,
        95.0,
    )
    assert h1.tier_2018 == "very high"  # 2018 tier used, not the 2019 EDV row
    assert h1.hospital_type == "Acute Care Hospitals"
    assert wide.loc["000002", "invalid_reason_2019"] == "not numeric"
    assert wide.loc["000002", "footnotes_2019"] == "5"
    assert wide["op18b_2025_min"].isna()["000004"]
    assert wide.loc["000004", "in_file_2025"] == 0
    # 000005 is missing from the 2019 info file, so its 2025 type is used and flagged.
    assert wide.loc["000005", "hospital_type"] == "Rural Emergency Hospital"
    assert wide.loc["000005", "type_from_2025"] == 1
    assert wide.loc["000001", "type_from_2025"] == 0


def test_attrition_counts_every_outcome_hospital_once(
    staged: pd.DataFrame, info: pd.DataFrame
) -> None:
    connection = build_database(staged, info, SQL_DIR)
    attrition = run_query(connection, SQL_DIR / "03_attrition.sql")
    connection.close()
    counts = {
        (r.status_2019, r.status_2025, r.footnotes_2019): r.n_hospitals
        for r in attrition.itertuples()
    }
    assert counts == {
        ("numeric", "numeric", "-"): 2,  # 000001, 000003
        ("not available", "numeric", "5"): 1,  # 000002
        ("numeric", "not listed", "-"): 1,  # 000004
        ("not listed", "numeric", "-"): 1,  # 000005
    }
    assert attrition["n_hospitals"].sum() == 5
    # Matched pairs come first.
    assert tuple(attrition.iloc[0][["status_2019", "status_2025"]]) == (
        "numeric",
        "numeric",
    )


def test_change_scores_and_flags(staged: pd.DataFrame, info: pd.DataFrame) -> None:
    connection = build_database(staged, info, SQL_DIR)
    wide = run_query(connection, SQL_DIR / "02_pivot_join.sql")
    connection.close()
    table = add_change_scores(wide, CONFIG).set_index("ccn")

    assert table.loc["000001", "change_min"] == 30.0
    assert table.loc["000001", "relative_change"] == pytest.approx(0.30)
    assert table.loc["000003", "change_min"] == -10.0
    assert bool(table.loc["000003", "is_critical_access"])
    assert bool(table.loc["000003", "has_short_period_footnote"])
    assert not bool(table.loc["000001", "has_short_period_footnote"])
    # sample >= 100 in both years: 000001 (200, 250) yes; 000003 (90, 150) no.
    assert bool(table.loc["000001", "sample_at_least_100"])
    assert not bool(table.loc["000003", "sample_at_least_100"])
    assert bool(table.loc["000001", "in_tier_contrast"])  # very high
    assert bool(table.loc["000003", "in_tier_contrast"])  # low

    matched = matched_pairs(table.reset_index())
    assert sorted(matched["ccn"]) == ["000001", "000003"]


def test_analysis_table_round_trips_with_ccns_as_text(
    staged: pd.DataFrame, info: pd.DataFrame, tmp_path: Path
) -> None:
    connection = build_database(staged, info, SQL_DIR)
    wide = run_query(connection, SQL_DIR / "02_pivot_join.sql")
    connection.close()
    matched = matched_pairs(add_change_scores(wide, CONFIG))
    path = write_analysis_table(matched, tmp_path / "out" / "analysis.csv")

    assert b"\r\n" not in path.read_bytes()
    back = pd.read_csv(path, dtype={"ccn": str})
    assert back.columns.tolist() == list(ANALYSIS_COLUMNS)
    assert back["ccn"].tolist() == ["000001", "000003"]
    assert back["change_min"].tolist() == [30.0, -10.0]
    assert "200.0" not in path.read_text()  # sample sizes written as integers


def test_analysis_table_rejects_unmatched_rows(
    staged: pd.DataFrame, info: pd.DataFrame, tmp_path: Path
) -> None:
    connection = build_database(staged, info, SQL_DIR)
    wide = run_query(connection, SQL_DIR / "02_pivot_join.sql")
    connection.close()
    with pytest.raises(DataRuleError, match="matched pairs only"):
        write_analysis_table(add_change_scores(wide, CONFIG), tmp_path / "a.csv")
