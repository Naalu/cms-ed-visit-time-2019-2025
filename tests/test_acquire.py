"""Tests for archive parsing and extract writing (no network access).

Each test builds a small synthetic zip that mimics a CMS archive, so the
behaviour under test (member matching, window checks, faithful extraction)
is pinned down independently of the real files.
"""

from __future__ import annotations

import csv
import zipfile
from datetime import date
from pathlib import Path

import pytest

from src.acquire import (
    AcquisitionError,
    ArchiveEntry,
    extract_snapshot,
    find_member,
    read_member_rows,
    sha256_of,
    verify_window,
)
from src.config import MeasureWindow, SnapshotRole, SnapshotSpec

HEADER = [
    "Facility ID",
    "Facility Name",
    "Measure ID",
    "Score",
    "Sample",
    "Footnote",
    "Start Date",
    "End Date",
]
_W2025 = ["01/01/2025", "12/31/2025"]
_W2024 = ["01/01/2024", "12/31/2024"]
ROWS = [
    ["010001", "Hospital A, Inc.", "OP_18b", "207", "394", "", *_W2025],
    ["010001", "Hospital A, Inc.", "EDV", "very high", "", "", *_W2024],
    ["010001", "Hospital A, Inc.", "OP_22", "2", "100", "", *_W2025],
    ["0A0002", "Hospital B", "OP_18b", "Not Available", "", "1, 3", *_W2025],
    ["0A0002", "Hospital B", "EDV", "low", "", "", *_W2024],
]

SPEC = SnapshotSpec(
    role=SnapshotRole.OUTCOME_2025,
    release_date=date(2026, 11, 12),
    op18b_window=MeasureWindow(date(2025, 1, 1), date(2025, 12, 31)),
    edv_window=MeasureWindow(date(2024, 1, 1), date(2024, 12, 31)),
    keep_hospital_info=True,
)


def _csv_bytes(header: list[str], rows: list[list[str]], encoding: str) -> bytes:
    lines = [",".join(f'"{v}"' if "," in v else v for v in r) for r in [header, *rows]]
    return ("\r\n".join(lines) + "\r\n").encode(encoding)


@pytest.fixture
def fake_archive(tmp_path: Path) -> Path:
    path = tmp_path / "hospitals_2026-11-12.zip"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr(
            "yv7e-xc69_2026-10-19_Timely_and_Effective_Care-Hospital.csv",
            _csv_bytes(HEADER, ROWS, "utf-8"),
        )
        zf.writestr(
            "97xg-v3wv_2026-10-19_REH_Timely_and_Effective_Care-Hospital.csv",
            _csv_bytes(HEADER, ROWS[:1], "utf-8"),
        )
        zf.writestr(
            "xubh-q36u_2026-10-26_Hospital_General_Information_2.csv",
            _csv_bytes(
                ["Facility ID", "Hospital Type"], [["010001", "Acute"]], "utf-8"
            ),
        )
    return path


def _entry(path: Path) -> ArchiveEntry:
    return ArchiveEntry(
        name=path.name,
        release_date=date(2026, 11, 12),
        url="https://example.invalid/" + path.name,
        size_bytes=path.stat().st_size,
        kind="theme",
    )


def test_find_member_ignores_dataset_prefix_and_excludes_reh_file() -> None:
    names = [
        "yv7e-xc69_2026-10-19_Timely_and_Effective_Care-Hospital.csv",
        "97xg-v3wv_2026-10-19_REH_Timely_and_Effective_Care-Hospital.csv",
        "isrn-hqyy_2026-10-19_Timely_and_Effective_Care-National.csv",
    ]
    member, excluded = find_member(
        names, r"timelyandeffectivecarehospitalcsv", "timelyandeffectivecare"
    )
    assert member == names[0]
    assert set(excluded) == set(names[1:])


def test_find_member_matches_older_unprefixed_names() -> None:
    names = ["Timely and Effective Care - Hospital.csv", "Other.csv"]
    member, _ = find_member(
        names, r"timelyandeffectivecarehospitalcsv", "timelyandeffectivecare"
    )
    assert member == names[0]


def test_find_member_raises_when_ambiguous_or_missing() -> None:
    with pytest.raises(AcquisitionError):
        find_member(["Other.csv"], r"timelyandeffectivecarehospitalcsv", "timely")
    with pytest.raises(AcquisitionError):
        find_member(
            ["Timely_and_Effective_Care-Hospital.csv",
             "Timely and Effective Care - Hospital.csv"],
            r"timelyandeffectivecarehospitalcsv",
            "timely",
        )  # fmt: skip


def test_verify_window_accepts_expected_and_rejects_other_years() -> None:
    assert (
        verify_window(ROWS, HEADER, "OP_18b", SPEC.op18b_window)
        == "2025-01-01/2025-12-31"
    )
    wrong = MeasureWindow(date(2019, 1, 1), date(2019, 12, 31))
    with pytest.raises(AcquisitionError):
        verify_window(ROWS, HEADER, "OP_18b", wrong)
    with pytest.raises(AcquisitionError):
        verify_window(ROWS, HEADER, "OP_99", wrong)


CP1252_TEXT = "Caf\u00e9 \u2013 Clinic"  # e-acute and en dash differ from UTF-8


def test_read_member_rows_falls_back_to_cp1252(tmp_path: Path) -> None:
    path = tmp_path / "a.zip"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("x.csv", _csv_bytes(["Name"], [[CP1252_TEXT]], "cp1252"))
    with zipfile.ZipFile(path) as zf:
        _header, rows, encoding = read_member_rows(zf, "x.csv")
    assert encoding == "cp1252"
    assert rows == [[CP1252_TEXT]]


def test_extract_keeps_only_target_measures_with_values_unchanged(
    fake_archive: Path, tmp_path: Path
) -> None:
    raw_dir = tmp_path / "raw"
    records = extract_snapshot(fake_archive, _entry(fake_archive), SPEC, raw_dir)

    measures_file = raw_dir / SPEC.measures_extract_name
    with measures_file.open(encoding="utf-8", newline="") as fh:
        written = list(csv.reader(fh))
    # Header and the OP_18b/EDV rows survive byte-for-byte as text; OP_22 is dropped.
    assert written[0] == HEADER
    assert written[1:] == [r for r in ROWS if r[2] in {"OP_18b", "EDV"}]
    # Leading zeros, letters in the CCN and comma-containing fields are preserved.
    # written[3] is Hospital B's OP_18b row (header is written[0]).
    assert written[3][0] == "0A0002"
    assert written[3][2] == "OP_18b"
    assert written[3][5] == "1, 3"
    # LF line endings, so checksums are platform-independent.
    assert b"\r\n" not in measures_file.read_bytes()

    by_file = {r.extract_file: r for r in records}
    rec = by_file[SPEC.measures_extract_name]
    assert rec.n_rows == 4
    assert rec.extract_sha256 == sha256_of(measures_file)
    assert rec.verified_windows == {
        "OP_18b": "2025-01-01/2025-12-31",
        "EDV": "2024-01-01/2024-12-31",
    }
    assert any("REH" in m for m in rec.excluded_members)
    assert SPEC.hospital_info_extract_name in by_file


def test_extract_stops_on_unexpected_window(fake_archive: Path, tmp_path: Path) -> None:
    wrong_spec = SnapshotSpec(
        role=SnapshotRole.OUTCOME_2019,
        release_date=date(2021, 1, 27),
        op18b_window=MeasureWindow(date(2019, 1, 1), date(2019, 12, 31)),
        edv_window=SPEC.edv_window,
    )
    with pytest.raises(AcquisitionError):
        extract_snapshot(fake_archive, _entry(fake_archive), wrong_spec, tmp_path)
