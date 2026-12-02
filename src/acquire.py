"""Download CMS hospital archive snapshots and write committed raw extracts.

Run once to (re)build ``data/raw/``::

    uv run python -m src.acquire

The analysis itself never calls this module: the report reads only the
committed extracts, so rendering is offline and reproducible. This module
exists so a reader can see, and repeat, exactly how those extracts were
made.

Design notes
------------
* ``CmsArchiveClient`` is a class because it owns state shared by its
  methods: an HTTP session, a cache directory and the listing of available
  archives. Everything else here is a plain function.
* Extracts are *row* subsets of the CMS files (the OP-18b and EDV rows) with
  every column and every value kept as text, exactly as published. Only the
  serialisation changes (CSV re-written as UTF-8 by the csv module).
* Each archive's contents are checked against its ``SnapshotSpec`` (the
  expected collection windows). A mismatch stops acquisition with an error
  instead of silently analysing the wrong years.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import logging
import re
import zipfile
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from types import TracebackType
from typing import Any, Self

import requests

from src.config import (
    AnalysisConfig,
    DataSourceConfig,
    MeasureWindow,
    SnapshotSpec,
)

logger = logging.getLogger(__name__)

MEASURES_TO_EXTRACT: tuple[str, ...] = ("OP_18b", "EDV")
"""CMS measure IDs kept in the timely-and-effective-care extracts."""

# Since 2026 CMS prefixes archived file names with "<dataset id>_<date>_".
_DATASET_PREFIX = re.compile(r"^[a-z0-9]{4}-[a-z0-9]{4}_\d{4}-\d{2}-\d{2}_", re.I)
_CHUNK_BYTES = 1 << 20


class AcquisitionError(RuntimeError):
    """Raised when an archive is missing or does not match its specification."""


@dataclass(frozen=True)
class ArchiveEntry:
    """One downloadable archive as listed by the CMS archive endpoint."""

    name: str
    release_date: date
    url: str
    size_bytes: int
    kind: str


@dataclass(frozen=True)
class ExtractRecord:
    """Provenance for one committed extract (one entry in the manifest)."""

    extract_file: str
    extract_sha256: str
    n_rows: int
    role: str
    release_date: str
    source_member: str
    source_encoding: str
    archive_name: str
    archive_url: str
    archive_sha256: str
    archive_size_bytes: int
    verified_windows: dict[str, str]
    excluded_members: list[str]


# ---------------------------------------------------------------------------
# HTTP client
# ---------------------------------------------------------------------------


class CmsArchiveClient:
    """Thin client for the CMS Provider Data Catalog archive endpoints.

    Parameters
    ----------
    source
        Endpoint and snapshot configuration.
    cache_dir
        Directory where downloaded zips are kept (git-ignored). A zip that
        is already cached and matches the listed size is not re-downloaded.
    session
        Optional pre-configured ``requests.Session`` (useful in tests).

    Notes
    -----
    Use as a context manager so the HTTP session is closed::

        with CmsArchiveClient(source, cache_dir) as client:
            path = client.download(spec)
    """

    def __init__(
        self,
        source: DataSourceConfig,
        cache_dir: Path,
        session: requests.Session | None = None,
    ) -> None:
        self._source = source
        self._cache_dir = cache_dir
        self._session = session or requests.Session()
        self._listing: dict[str, ArchiveEntry] | None = None

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self._session.close()

    def _get(self, path_or_url: str, *, stream: bool = False) -> requests.Response:
        """GET a CMS path (or absolute URL) and raise on HTTP errors."""
        url = (
            path_or_url
            if path_or_url.startswith("http")
            else self._source.base_url + path_or_url
        )
        response = self._session.get(
            url, timeout=self._source.request_timeout_s, stream=stream
        )
        response.raise_for_status()
        return response

    def list_archives(self) -> dict[str, ArchiveEntry]:
        """Return the hospital-theme archives CMS currently lists, keyed by file name.

        Only per-release ("theme") archives are returned; annual roll-ups
        are excluded because their contents span several releases.
        """
        if self._listing is None:
            payload = self._get(self._source.archive_listing_path).json()
            entries = {}
            for item in payload["data"]:
                if item.get("type") != "theme":
                    continue
                entry = ArchiveEntry(
                    name=item["url"].rsplit("/", 1)[-1],
                    release_date=date.fromisoformat(item["date"]),
                    url=self._source.base_url + item["url"],
                    size_bytes=int(item["size"]),
                    kind=item["type"],
                )
                entries[entry.name] = entry
            self._listing = entries
        return self._listing

    def archive_entry(self, spec: SnapshotSpec) -> ArchiveEntry:
        """Look up the listing entry for ``spec``.

        Raises
        ------
        AcquisitionError
            If CMS no longer lists the archive.
        """
        listing = self.list_archives()
        try:
            return listing[spec.archive_name]
        except KeyError:
            raise AcquisitionError(
                f"{spec.archive_name} is not in the CMS archive listing"
            ) from None

    def download(self, spec: SnapshotSpec) -> tuple[Path, ArchiveEntry]:
        """Download the archive for ``spec`` into the cache (if needed).

        Returns
        -------
        path, entry
            Local path of the zip and its listing entry.

        Raises
        ------
        AcquisitionError
            If the downloaded size differs from the size CMS lists.
        """
        entry = self.archive_entry(spec)
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        path = self._cache_dir / entry.name
        if path.exists() and path.stat().st_size == entry.size_bytes:
            logger.info("using cached %s", path)
            return path, entry

        logger.info("downloading %s (%.1f MB)", entry.url, entry.size_bytes / 1e6)
        partial = path.with_suffix(".part")
        with self._get(entry.url, stream=True) as response, partial.open("wb") as fh:
            for chunk in response.iter_content(chunk_size=_CHUNK_BYTES):
                fh.write(chunk)
        if partial.stat().st_size != entry.size_bytes:
            raise AcquisitionError(
                f"{entry.name}: downloaded {partial.stat().st_size} bytes, "
                f"listing says {entry.size_bytes}"
            )
        partial.replace(path)
        return path, entry

    def live_dataset_metadata(self) -> dict[str, Any]:
        """Return the live dataset's ``modified``/``released`` dates (for the manifest).

        The live dataset is overwritten every quarter, so it is recorded for
        context only and never used as analysis input.
        """
        path = self._source.metastore_path_template.format(
            dataset_id=self._source.live_dataset_id
        )
        meta = self._get(path).json()
        return {
            "dataset_id": self._source.live_dataset_id,
            "title": meta.get("title"),
            "modified": meta.get("modified"),
            "released": meta.get("released"),
        }


# ---------------------------------------------------------------------------
# Reading archive members
# ---------------------------------------------------------------------------


def _normalized_member_name(member: str) -> str:
    """Lower-case letters and digits of a member's base name, CMS prefix removed."""
    base = _DATASET_PREFIX.sub("", Path(member).name)
    return re.sub(r"[^a-z0-9]", "", base.lower())


def find_member(names: list[str], pattern: str, family: str) -> tuple[str, list[str]]:
    """Find exactly one archive member whose normalized name matches ``pattern``.

    Parameters
    ----------
    names
        Member names in the zip.
    pattern
        Regular expression matched (``fullmatch``) against the normalized name.
    family
        Substring shared by related members (e.g. ``"timelyandeffectivecare"``);
        members containing it that do not match ``pattern`` are reported.

    Returns
    -------
    member, near_misses
        The matching member, and other CSV members that share the measure
        family but were excluded (recorded in the manifest so exclusions are
        visible, e.g. the separate Rural Emergency Hospital file).

    Raises
    ------
    AcquisitionError
        If zero or several members match.
    """
    regex = re.compile(pattern)
    matches = [n for n in names if regex.fullmatch(_normalized_member_name(n))]
    if len(matches) != 1:
        raise AcquisitionError(
            f"expected one member matching {pattern!r}, found {matches}"
        )
    near_misses = [
        n for n in names if n != matches[0] and family in _normalized_member_name(n)
    ]
    return matches[0], near_misses


def read_member_rows(
    archive: zipfile.ZipFile, member: str
) -> tuple[list[str], list[list[str]], str]:
    """Read a CSV member as text rows without altering any value.

    Returns
    -------
    header, rows, encoding
        Header fields, data rows and the encoding that decoded the file.
        UTF-8 (with or without BOM) is tried first, then cp1252, which some
        older CMS releases used.
    """
    raw = archive.read(member)
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            text = raw.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    else:  # pragma: no cover - both decoders failing would be a new CMS format
        raise AcquisitionError(f"{member}: not decodable as UTF-8 or cp1252")
    reader = csv.reader(io.StringIO(text, newline=""))
    header = next(reader)
    rows = [row for row in reader if row]
    for i, row in enumerate(rows, start=2):
        if len(row) != len(header):
            raise AcquisitionError(f"{member}: line {i} has {len(row)} fields")
    return header, rows, encoding


def _column_index(header: list[str], *candidates: str) -> int:
    """Index of the first header field whose normalized name is in ``candidates``."""
    normalized = [re.sub(r"[^a-z0-9]", "", h.lower()) for h in header]
    for candidate in candidates:
        if candidate in normalized:
            return normalized.index(candidate)
    raise AcquisitionError(f"none of {candidates} in header {header}")


def _parse_cms_date(text: str) -> date:
    """Parse the MM/DD/YYYY dates CMS uses in the start/end columns."""
    return datetime.strptime(text.strip(), "%m/%d/%Y").date()


def verify_window(
    rows: list[list[str]],
    header: list[str],
    measure_id: str,
    expected: MeasureWindow,
) -> str:
    """Check every row of ``measure_id`` carries the expected collection window.

    Returns
    -------
    str
        The verified window as ``"YYYY-MM-DD/YYYY-MM-DD"``.

    Raises
    ------
    AcquisitionError
        If the measure is absent or any row has a different window.
    """
    i_measure = _column_index(header, "measureid")
    i_start = _column_index(header, "startdate")
    i_end = _column_index(header, "enddate")
    windows = {
        (_parse_cms_date(r[i_start]), _parse_cms_date(r[i_end]))
        for r in rows
        if r[i_measure] == measure_id
    }
    if not windows:
        raise AcquisitionError(f"measure {measure_id} not found")
    if windows != {(expected.start, expected.end)}:
        raise AcquisitionError(
            f"{measure_id}: windows {sorted(windows)} != expected "
            f"{(expected.start, expected.end)}"
        )
    return f"{expected.start.isoformat()}/{expected.end.isoformat()}"


# ---------------------------------------------------------------------------
# Writing extracts and the manifest
# ---------------------------------------------------------------------------


def sha256_of(path: Path) -> str:
    """Hex SHA-256 of a file, read in chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_rows(path: Path, header: list[str], rows: list[list[str]]) -> None:
    """Write rows as UTF-8 CSV with LF line endings (stable checksums)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def extract_snapshot(
    zip_path: Path,
    entry: ArchiveEntry,
    spec: SnapshotSpec,
    raw_dir: Path,
) -> list[ExtractRecord]:
    """Write the committed extracts for one snapshot and return their provenance.

    The OP-18b and EDV rows of "Timely and Effective Care - Hospital" are
    always extracted; "Hospital General Information" is written in full when
    ``spec.keep_hospital_info`` is set.
    """
    archive_sha = sha256_of(zip_path)
    records: list[ExtractRecord] = []
    with zipfile.ZipFile(zip_path) as archive:
        names = [n for n in archive.namelist() if n.lower().endswith(".csv")]

        member, excluded = find_member(
            names, r"timelyandeffectivecarehospitalcsv", "timelyandeffectivecare"
        )
        header, rows, encoding = read_member_rows(archive, member)
        windows = {
            "OP_18b": verify_window(rows, header, "OP_18b", spec.op18b_window),
            "EDV": verify_window(rows, header, "EDV", spec.edv_window),
        }
        i_measure = _column_index(header, "measureid")
        kept = [r for r in rows if r[i_measure] in MEASURES_TO_EXTRACT]
        out = raw_dir / spec.measures_extract_name
        write_rows(out, header, kept)
        records.append(
            _record(
                out,
                len(kept),
                spec,
                member,
                encoding,
                entry,
                archive_sha,
                windows,
                excluded,
            )
        )

        if spec.keep_hospital_info:
            member, excluded = find_member(
                names, r"hospitalgeneralinformation\d*csv", "hospitalgeneralinformation"
            )
            header, rows, encoding = read_member_rows(archive, member)
            out = raw_dir / spec.hospital_info_extract_name
            write_rows(out, header, rows)
            records.append(
                _record(
                    out,
                    len(rows),
                    spec,
                    member,
                    encoding,
                    entry,
                    archive_sha,
                    {},
                    excluded,
                )
            )
    return records


def _record(
    out: Path,
    n_rows: int,
    spec: SnapshotSpec,
    member: str,
    encoding: str,
    entry: ArchiveEntry,
    archive_sha: str,
    windows: dict[str, str],
    excluded: list[str],
) -> ExtractRecord:
    """Assemble one manifest record (keeps ``extract_snapshot`` readable)."""
    return ExtractRecord(
        extract_file=out.name,
        extract_sha256=sha256_of(out),
        n_rows=n_rows,
        role=spec.role.value,
        release_date=spec.release_date.isoformat(),
        source_member=member,
        source_encoding=encoding,
        archive_name=entry.name,
        archive_url=entry.url,
        archive_sha256=archive_sha,
        archive_size_bytes=entry.size_bytes,
        verified_windows=windows,
        excluded_members=excluded,
    )


def write_manifest(
    path: Path,
    records: list[ExtractRecord],
    live_dataset: dict[str, Any],
) -> None:
    """Write ``manifest.json`` describing every committed extract."""
    manifest = {
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "source": "CMS Provider Data Catalog, hospital archive snapshots",
        "license": "U.S. government work, public domain",
        "note": (
            "Extracts are row subsets of the CMS files with all columns and "
            "values kept as published text, re-serialised as UTF-8 CSV."
        ),
        "live_dataset_at_acquisition": live_dataset,
        "extracts": [asdict(r) for r in records],
    }
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def acquire_all(
    source: DataSourceConfig, config: AnalysisConfig
) -> Iterator[ExtractRecord]:
    """Download, verify and extract every configured snapshot.

    Yields records as each snapshot finishes and writes the manifest at the
    end, so a failure part-way leaves the previous manifest untouched.
    """
    records: list[ExtractRecord] = []
    with CmsArchiveClient(source, config.cache_dir) as client:
        for spec in source.snapshots:
            zip_path, entry = client.download(spec)
            new = extract_snapshot(zip_path, entry, spec, config.raw_dir)
            records.extend(new)
            yield from new
        live = client.live_dataset_metadata()
    write_manifest(config.manifest_path, records, live)


def main() -> None:
    """Command-line entry point: ``uv run python -m src.acquire``."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    for record in acquire_all(DataSourceConfig(), AnalysisConfig()):
        logger.info("wrote %s (%d rows)", record.extract_file, record.n_rows)


if __name__ == "__main__":
    main()
