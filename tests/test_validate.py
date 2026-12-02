"""Tests for the assumption checks."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from src.config import AnalysisConfig
from src.validate import check_manifest, validate_analysis_table

CONFIG = AnalysisConfig(expected_matched_hospitals=2, matched_count_tolerance=0.0)


def _table(**overrides: list[object]) -> pd.DataFrame:
    base: dict[str, list[object]] = {
        "ccn": ["000001", "000002", "000003"],
        "op18b_2018_min": [90.0, None, 100.0],
        "op18b_2019_min": [100.0, 110.0, None],
        "op18b_2025_min": [130.0, 120.0, 140.0],
        "tier_2018": ["low", "very high", None],
        "hospital_type": ["Acute Care Hospitals"] * 3,
        "type_from_2025": [0, 0, 1],
    }
    base.update(overrides)
    table = pd.DataFrame(base)
    table["change_min"] = table["op18b_2025_min"] - table["op18b_2019_min"]
    return table


def _attrition(matched: int = 2, other: int = 1) -> pd.DataFrame:
    """Attrition counts consistent with ``_table()``: two matched, one not."""
    return pd.DataFrame(
        {
            "status_2019": ["numeric", "not listed"],
            "status_2025": ["numeric", "numeric"],
            "footnotes_2019": ["-", "-"],
            "footnotes_2025": ["-", "-"],
            "n_hospitals": [matched, other],
        }
    )


def test_valid_table_passes_every_check() -> None:
    report = validate_analysis_table(_table(), _attrition(), CONFIG)
    assert report.all_passed, report.to_frame()
    report.raise_if_failed()  # does not raise


@pytest.mark.parametrize(
    ("overrides", "failing_check"),
    [
        ({"ccn": ["000001", "000001", "000003"]}, "CCN is unique"),
        ({"op18b_2018_min": [90.0, -1.0, 100.0]}, "Usable scores are positive"),
        ({"op18b_2019_min": [100.5, 110.0, None]}, "Scores are whole minutes"),
        ({"tier_2018": ["low", "giant", None]}, "Tier labels are known"),
        ({"op18b_2019_min": [100.0, None, None]}, "Matched count near"),
    ],
)
def test_each_violation_fails_its_named_check(
    overrides: dict[str, list[object]], failing_check: str
) -> None:
    table = _table(**overrides)
    n_matched = int(table["change_min"].notna().sum())
    attrition = _attrition(matched=n_matched, other=len(table) - n_matched)
    report = validate_analysis_table(table, attrition, CONFIG)
    failed = [c.name for c in report.checks if not c.passed]
    assert len(failed) == 1 and failed[0].startswith(failing_check), failed
    with pytest.raises(AssertionError, match=failing_check):
        report.raise_if_failed()


@pytest.mark.parametrize(
    ("attrition", "failing_check"),
    [
        (_attrition(matched=2, other=2), "Attrition table accounts"),
        (_attrition(matched=1, other=2), "Attrition numeric/numeric"),
    ],
)
def test_attrition_must_reconcile_with_hospital_table(
    attrition: pd.DataFrame, failing_check: str
) -> None:
    report = validate_analysis_table(_table(), attrition, CONFIG)
    failed = [c.name for c in report.checks if not c.passed]
    assert len(failed) == 1 and failed[0].startswith(failing_check), failed


def test_check_manifest_warns_on_changed_file(tmp_path: Path) -> None:
    good = tmp_path / "a.csv"
    good.write_bytes(b"x\n1\n")
    manifest = {
        "extracts": [
            {"extract_file": "a.csv",
             "extract_sha256": hashlib.sha256(b"x\n1\n").hexdigest()},
            {"extract_file": "gone.csv", "extract_sha256": "0" * 64},
        ]
    }  # fmt: skip
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.warns(UserWarning, match="gone.csv"):
        assert check_manifest(tmp_path) == ["gone.csv (missing)"]

    good.write_bytes(b"x\r\n1\r\n")  # what a CRLF checkout would do
    with pytest.warns(UserWarning) as record:
        problems = check_manifest(tmp_path)
    assert problems == ["a.csv (checksum differs)", "gone.csv (missing)"]
    assert [str(w.message) for w in record] == [
        f"raw extract mismatch: {p}" for p in problems
    ]
