"""Tests for archive parsing and extract writing (no network access).

Each test builds a small synthetic zip that mimics a CMS archive, so the
behaviour under test (member matching, window checks, faithful extraction)
is pinned down independently of the real files.
"""

from __future__ import annotations

import csv
import zipfile
from collections.abc import Iterator
from dataclasses import replace
from datetime import date
from pathlib import Path

import pytest

from src.acquire import (
    AcquisitionError,
    ArchiveEntry,
    CmsArchiveClient,
    build_manifest,
    compare_with_manifest,
    extract_snapshot,
    find_member,
    read_manifest,
    read_member_rows,
    sha256_of,
    verify_window,
    write_manifest,
)
from src.config import DataSourceConfig, MeasureWindow, SnapshotRole, SnapshotSpec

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

MAX_BYTES = 10_000_000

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
            "y9us-9xdf_2025-09-18_Footnote_Crosswalk.csv",
            _csv_bytes(
                ["Footnote", "Footnote Text"], [["5", "Not available."]], "utf-8"
            ),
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
        _header, rows, encoding = read_member_rows(zf, "x.csv", MAX_BYTES)
    assert encoding == "cp1252"
    assert rows == [[CP1252_TEXT]]


def test_extract_keeps_only_target_measures_with_values_unchanged(
    fake_archive: Path, tmp_path: Path
) -> None:
    raw_dir = tmp_path / "raw"
    records = extract_snapshot(
        fake_archive, _entry(fake_archive), SPEC, raw_dir, MAX_BYTES
    )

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
    assert by_file[SPEC.footnote_extract_name].n_rows == 1


def test_extract_stops_on_unexpected_window(fake_archive: Path, tmp_path: Path) -> None:
    wrong_spec = SnapshotSpec(
        role=SnapshotRole.OUTCOME_2019,
        release_date=date(2021, 1, 27),
        op18b_window=MeasureWindow(date(2019, 1, 1), date(2019, 12, 31)),
        edv_window=SPEC.edv_window,
    )
    with pytest.raises(AcquisitionError):
        extract_snapshot(
            fake_archive, _entry(fake_archive), wrong_spec, tmp_path, MAX_BYTES
        )


# ---------------------------------------------------------------------------
# Parsing edge cases
# ---------------------------------------------------------------------------


def _zip_with(tmp_path: Path, member: str, payload: bytes) -> zipfile.ZipFile:
    path = tmp_path / "edge.zip"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr(member, payload)
    return zipfile.ZipFile(path)


def test_read_member_rows_strips_utf8_bom_and_keeps_embedded_newlines(
    tmp_path: Path,
) -> None:
    payload = '﻿ID,Name\r\n1,"two\r\nlines"\r\n'.encode()
    with _zip_with(tmp_path, "x.csv", payload) as zf:
        header, rows, encoding = read_member_rows(zf, "x.csv", MAX_BYTES)
    assert encoding == "utf-8-sig"
    assert header == ["ID", "Name"]  # BOM removed from the first field
    assert rows == [["1", "two\r\nlines"]]


def test_read_member_rows_rejects_empty_and_ragged_files(tmp_path: Path) -> None:
    with (
        _zip_with(tmp_path, "empty.csv", b"") as zf,
        pytest.raises(AcquisitionError, match="empty"),
    ):
        read_member_rows(zf, "empty.csv", MAX_BYTES)
    with (
        _zip_with(tmp_path, "ragged.csv", b"a,b\n1,2\n3\n") as zf,
        pytest.raises(AcquisitionError, match="line 3"),
    ):
        read_member_rows(zf, "ragged.csv", MAX_BYTES)


def test_read_member_rows_enforces_size_limit(tmp_path: Path) -> None:
    with (
        _zip_with(tmp_path, "big.csv", b"a\n" + b"1\n" * 100) as zf,
        pytest.raises(AcquisitionError, match="exceeds limit"),
    ):
        read_member_rows(zf, "big.csv", max_bytes=50)


def test_verify_window_rejects_mixed_windows_and_bad_dates() -> None:
    mixed = [*ROWS, ["0B0003", "C", "OP_18b", "1", "", "", "01/01/2024", "12/31/2024"]]
    with pytest.raises(AcquisitionError, match="windows"):
        verify_window(mixed, HEADER, "OP_18b", SPEC.op18b_window)
    blank = [["0B0003", "C", "OP_18b", "1", "", "", "", "12/31/2025"]]
    with pytest.raises(AcquisitionError, match="unparseable date"):
        verify_window(blank, HEADER, "OP_18b", SPEC.op18b_window)


def test_hospital_info_extract_is_complete_with_no_exclusions(
    fake_archive: Path, tmp_path: Path
) -> None:
    records = extract_snapshot(
        fake_archive, _entry(fake_archive), SPEC, tmp_path, MAX_BYTES
    )
    info = next(r for r in records if r.extract_file == SPEC.hospital_info_extract_name)
    assert info.n_rows == 1
    assert info.excluded_members == []
    assert info.verified_windows == {}


# ---------------------------------------------------------------------------
# HTTP client (fake session: no network)
# ---------------------------------------------------------------------------


class FakeResponse:
    def __init__(self, *, payload: object = None, content: bytes = b"") -> None:
        self._payload = payload
        self._content = content

    def raise_for_status(self) -> None:
        return None

    def json(self) -> object:
        return self._payload

    def iter_content(self, chunk_size: int) -> Iterator[bytes]:
        for i in range(0, len(self._content), chunk_size):
            yield self._content[i : i + chunk_size]

    def __enter__(self) -> FakeResponse:
        return self

    def __exit__(self, *args: object) -> None:
        return None


class FakeSession:
    """Serves a fixed listing and archive bytes; counts archive downloads."""

    def __init__(self, archive_bytes: bytes, listed_size: int | None = None) -> None:
        self.archive_bytes = archive_bytes
        self.listed_size = len(archive_bytes) if listed_size is None else listed_size
        self.downloads = 0

    def get(self, url: str, timeout: float, stream: bool = False) -> FakeResponse:
        if url.endswith("/relative"):
            return FakeResponse(
                payload={
                    "data": [
                        {"type": "theme", "date": "2026-11-12",
                         "url": "/files/hospitals_2026-11-12.zip",
                         "size": str(self.listed_size)},
                        {"type": "annual_theme", "date": "2026-11-12",
                         "url": "/files/hospitals_annual_2026.zip", "size": "1"},
                    ]
                }
            )  # fmt: skip
        if url.endswith(".zip"):
            self.downloads += 1
            return FakeResponse(content=self.archive_bytes)
        return FakeResponse(payload={"title": "T", "modified": "m", "released": "r"})

    def close(self) -> None:
        return None


def _client(
    tmp_path: Path, session: FakeSession, known: dict[str, str] | None = None
) -> CmsArchiveClient:
    return CmsArchiveClient(
        DataSourceConfig(),
        tmp_path / "cache",
        known_archive_sha256=known,
        session=session,  # type: ignore[arg-type]  # duck-typed test double
    )


def test_list_archives_keeps_per_release_entries_only(
    fake_archive: Path, tmp_path: Path
) -> None:
    session = FakeSession(fake_archive.read_bytes())
    listing = _client(tmp_path, session).list_archives()
    assert list(listing) == ["hospitals_2026-11-12.zip"]
    entry = listing["hospitals_2026-11-12.zip"]
    assert entry.url == "https://data.cms.gov/files/hospitals_2026-11-12.zip"
    assert entry.release_date == date(2026, 11, 12)


def test_archive_entry_missing_from_listing_raises(
    fake_archive: Path, tmp_path: Path
) -> None:
    client = _client(tmp_path, FakeSession(fake_archive.read_bytes()))
    spec_2019 = DataSourceConfig().snapshot(SnapshotRole.OUTCOME_2019)
    with pytest.raises(AcquisitionError, match="not in the CMS listing"):
        client.archive_entry(spec_2019)


def test_download_then_reuse_valid_cache(fake_archive: Path, tmp_path: Path) -> None:
    session = FakeSession(fake_archive.read_bytes())
    client = _client(tmp_path, session)
    path, _ = client.download(SPEC)
    assert path.read_bytes() == fake_archive.read_bytes()
    client.download(SPEC)
    assert session.downloads == 1  # second call used the cache


def test_cache_with_wrong_checksum_is_downloaded_again(
    fake_archive: Path, tmp_path: Path
) -> None:
    session = FakeSession(fake_archive.read_bytes())
    _client(tmp_path, session).download(SPEC)
    stale = _client(tmp_path, session, known={SPEC.archive_name: "0" * 64})
    stale.download(SPEC)
    assert session.downloads == 2


def test_size_mismatch_raises_and_leaves_no_partial_file(
    fake_archive: Path, tmp_path: Path
) -> None:
    session = FakeSession(fake_archive.read_bytes(), listed_size=123)
    with pytest.raises(AcquisitionError, match="downloaded"):
        _client(tmp_path, session).download(SPEC)
    assert list((tmp_path / "cache").iterdir()) == []


def test_live_dataset_metadata_is_recorded(fake_archive: Path, tmp_path: Path) -> None:
    meta = _client(tmp_path, FakeSession(b"")).live_dataset_metadata()
    assert meta == {
        "dataset_id": "yv7e-xc69", "title": "T", "modified": "m", "released": "r",
    }  # fmt: skip


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------


def test_manifest_round_trip_and_comparison(fake_archive: Path, tmp_path: Path) -> None:
    records = extract_snapshot(
        fake_archive, _entry(fake_archive), SPEC, tmp_path, MAX_BYTES
    )
    path = tmp_path / "manifest.json"
    write_manifest(path, build_manifest(records, {"dataset_id": "x"}))
    assert b"\r\n" not in path.read_bytes()
    manifest = read_manifest(path)
    assert manifest is not None
    assert [e["extract_file"] for e in manifest["extracts"]] == [
        r.extract_file for r in records
    ]
    assert compare_with_manifest(records, manifest) == []

    changed = [replace(records[0], extract_sha256="f" * 64), *records[1:]]
    assert compare_with_manifest(changed, manifest) == [
        f"{records[0].extract_file}: extract_sha256 changed"
    ]
    assert compare_with_manifest(records[:1], manifest) == sorted(
        f"missing from new run: {r.extract_file}" for r in records[1:]
    )
    assert compare_with_manifest(records, None) == ["no committed manifest"]


def test_extensions_flag_uses_its_own_releases_and_folder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src import acquire
    from src.config import EXTENSION_SNAPSHOTS, AnalysisConfig, ExtensionConfig

    calls: list[tuple[DataSourceConfig, AnalysisConfig]] = []

    def fake_acquire_all(
        source: DataSourceConfig, config: AnalysisConfig, *, update: bool = False
    ) -> list[acquire.ExtractRecord]:
        calls.append((source, config))
        return []

    monkeypatch.setattr(acquire, "acquire_all", fake_acquire_all)
    acquire.main(["--extensions"])
    acquire.main([])
    (ext_source, ext_config), (source, config) = calls
    assert ext_source.snapshots == EXTENSION_SNAPSHOTS
    assert ext_config.manifest_path == ExtensionConfig().manifest_path
    # Without the flag, the graded releases and folder are untouched.
    assert source.snapshots == DataSourceConfig().snapshots
    assert config.raw_dir == AnalysisConfig().raw_dir


class ListingWithNewerRelease(FakeSession):
    """A listing with the newest release used, one older and one newer."""

    def get(self, url: str, timeout: float, stream: bool = False) -> FakeResponse:
        if url.endswith("/relative"):
            return FakeResponse(
                payload={
                    "data": [
                        {
                            "type": "theme",
                            "date": day,
                            "url": f"/files/hospitals_{day}.zip",
                            "size": "2000000",
                        }
                        for day in ("2026-09-30", "2026-11-12", "2027-02-24")
                    ]
                }
            )
        raise AssertionError(f"--list-new must not request {url}")


def test_newer_releases_lists_only_releases_after_the_newest_used(
    tmp_path: Path,
) -> None:
    from src.acquire import NEW_RELEASE_RULE, new_release_report, newer_releases
    from src.config import DEFAULT_SNAPSHOTS, EXTENSION_SNAPSHOTS

    client = _client(tmp_path, ListingWithNewerRelease(b""))
    used = (*DEFAULT_SNAPSHOTS, *EXTENSION_SNAPSHOTS)
    newer = newer_releases(client.list_archives(), used)
    assert [entry.name for entry in newer] == ["hospitals_2027-02-24.zip"]
    lines = new_release_report(client)
    assert lines == [
        "Newest release used: 2026-11-12",
        "Newer: hospitals_2027-02-24.zip (2.0 MB)",
        NEW_RELEASE_RULE,
    ]
    # Nothing was downloaded: the fake raises on any other request.
    assert not (tmp_path / "cache").exists()


def test_new_release_report_says_when_nothing_is_newer(
    fake_archive: Path, tmp_path: Path
) -> None:
    from src.acquire import new_release_report

    lines = new_release_report(
        _client(tmp_path, FakeSession(fake_archive.read_bytes()))
    )
    assert lines[1] == "No newer release is listed."
