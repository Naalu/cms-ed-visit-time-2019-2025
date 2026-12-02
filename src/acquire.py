"""Download CMS hospital archive snapshots and write the committed raw extracts.

Usage (from the repository root)::

    uv run python -m src.acquire               # rebuild and verify against the manifest
    uv run python -m src.acquire --update      # accept changed files and rewrite it
    uv run python -m src.acquire --extensions  # the same for the plan-v2 releases
    uv run python -m src.acquire --list-new    # list releases newer than any used

The analysis never calls this module. The report reads only the committed
extracts, so rendering is offline and reproducible. This module exists so a
reader can see, and repeat, exactly how those extracts were made.

Design notes
------------
* ``CmsArchiveClient`` is a class because its methods share state: an HTTP
  session, a cache directory and the archive listing. Everything else is a
  plain function.
* Extracts are *row* subsets of the CMS files (the rows for the measures in
  ``SnapshotSpec.measure_windows``). Every column and every value is kept as
  published text; only the serialisation changes (UTF-8, LF line endings).
* Acquisition is transactional. Extracts are first written to a temporary
  directory and compared with the committed manifest. If any archive or
  extract checksum differs, the run stops and nothing in ``data/raw/``
  changes, unless ``--update`` is given. A re-run therefore verifies the
  data; it cannot silently replace them.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import hashlib
import io
import json
import logging
import re
import shutil
import tempfile
import zipfile
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from types import TracebackType
from typing import Any, Self

import requests

from src.config import (
    DEFAULT_SNAPSHOTS,
    EXTENSION_SNAPSHOTS,
    AnalysisConfig,
    DataSourceConfig,
    ExtensionConfig,
    MeasureWindow,
    SnapshotSpec,
)

logger = logging.getLogger(__name__)

# Since 2026 CMS prefixes archived file names with "<dataset id>_<date>_".
_DATASET_PREFIX = re.compile(r"^[a-z0-9]{4}-[a-z0-9]{4}_\d{4}-\d{2}-\d{2}_", re.I)
_CHUNK_BYTES = 1 << 20

TIMELY_CARE_PATTERN = r"timelyandeffectivecarehospitalcsv"
TIMELY_CARE_FAMILY = "timelyandeffectivecare"
HOSPITAL_INFO_PATTERN = r"hospitalgeneralinformation\d*csv"
HOSPITAL_INFO_FAMILY = "hospitalgeneralinformation"
FOOTNOTE_PATTERN = r"footnotecrosswalkcsv"
FOOTNOTE_FAMILY = "footnote"


class AcquisitionError(RuntimeError):
    """Raised when an archive is missing, corrupt, or not what the spec expects."""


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
        Directory for downloaded zips (git-ignored).
    known_archive_sha256
        Archive checksums from the committed manifest. A cached zip is
        reused only if its SHA-256 matches. Without a known checksum it must
        at least pass ``ZipFile.testzip``.
    session
        Optional pre-configured ``requests.Session`` (used by the tests).

    Notes
    -----
    Use as a context manager so the HTTP session is closed::

        with CmsArchiveClient(source, cache_dir) as client:
            path, entry = client.download(spec)
    """

    def __init__(
        self,
        source: DataSourceConfig,
        cache_dir: Path,
        known_archive_sha256: dict[str, str] | None = None,
        session: requests.Session | None = None,
    ) -> None:
        self._source = source
        self._cache_dir = cache_dir
        self._known_sha256 = dict(known_archive_sha256 or {})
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
        """Return the per-release hospital archives CMS lists, keyed by file name.

        Annual roll-ups (``type != "theme"``) are left out because their
        contents span several releases.

        Raises
        ------
        AcquisitionError
            If the listing names the same file twice.
        """
        if self._listing is None:
            payload = self._get(self._source.archive_listing_path).json()
            entries: dict[str, ArchiveEntry] = {}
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
                if entry.name in entries:
                    raise AcquisitionError(f"listing names {entry.name} twice")
                entries[entry.name] = entry
            self._listing = entries
        return self._listing

    def archive_entry(self, spec: SnapshotSpec) -> ArchiveEntry:
        """Return the listing entry for ``spec``, checking its release date.

        Raises
        ------
        AcquisitionError
            If CMS no longer lists the archive, or lists it under another date.
        """
        entry = self.list_archives().get(spec.archive_name)
        if entry is None:
            raise AcquisitionError(f"{spec.archive_name} is not in the CMS listing")
        if entry.release_date != spec.release_date:
            raise AcquisitionError(
                f"{entry.name}: listed date {entry.release_date} != "
                f"spec date {spec.release_date}"
            )
        return entry

    def _cached_copy_is_valid(self, path: Path, entry: ArchiveEntry) -> bool:
        """Whether a cached zip can be reused (right size and checksum, or intact)."""
        if not path.exists() or path.stat().st_size != entry.size_bytes:
            return False
        known = self._known_sha256.get(entry.name)
        if known is not None:
            return sha256_of(path) == known
        with zipfile.ZipFile(path) as archive:
            return archive.testzip() is None

    def download(self, spec: SnapshotSpec) -> tuple[Path, ArchiveEntry]:
        """Download the archive for ``spec`` into the cache, unless a valid copy exists.

        Returns
        -------
        path, entry
            Local path of the zip and its listing entry.

        Raises
        ------
        AcquisitionError
            If the downloaded file's size differs from the listing. The
            partial file is removed in that case, and on any other error.
        """
        entry = self.archive_entry(spec)
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        path = self._cache_dir / entry.name
        if self._cached_copy_is_valid(path, entry):
            logger.info("using cached %s", path)
            return path, entry

        logger.info("downloading %s (%.1f MB)", entry.url, entry.size_bytes / 1e6)
        partial = path.with_name(path.name + ".part")
        try:
            with (
                self._get(entry.url, stream=True) as response,
                partial.open("wb") as handle,
            ):
                for chunk in response.iter_content(chunk_size=_CHUNK_BYTES):
                    handle.write(chunk)
            size = partial.stat().st_size
            if size != entry.size_bytes:
                raise AcquisitionError(
                    f"{entry.name}: downloaded {size} bytes, "
                    f"listing says {entry.size_bytes}"
                )
            partial.replace(path)
        except BaseException:
            # Never leave a half-written zip that a later run could mistake
            # for a complete one.
            partial.unlink(missing_ok=True)
            raise
        return path, entry

    def live_dataset_metadata(self) -> dict[str, Any]:
        """Return the live dataset's ``modified`` and ``released`` dates.

        These go in the manifest for context only. The live dataset is
        overwritten every quarter, so it is never used as analysis input.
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
        Regular expression that must ``fullmatch`` the normalized name.
    family
        Substring shared by related members (e.g. ``"timelyandeffectivecare"``).
        Members that contain it but do not match ``pattern`` are returned,
        so exclusions are visible in the manifest (for example the separate
        Rural Emergency Hospital file).

    Returns
    -------
    member, excluded
        The matching member, and the sorted names of the related members
        that were excluded.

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
    excluded = sorted(
        n for n in names if n != matches[0] and family in _normalized_member_name(n)
    )
    return matches[0], excluded


def read_member_rows(
    archive: zipfile.ZipFile, member: str, max_bytes: int
) -> tuple[list[str], list[list[str]], str]:
    """Read a CSV member as text rows without altering any value.

    UTF-8 (with or without a byte-order mark) is tried first, then cp1252,
    which some older CMS releases used. The encoding that worked is returned
    and recorded in the manifest.

    Returns
    -------
    header, rows, encoding

    Raises
    ------
    AcquisitionError
        If the member is larger than ``max_bytes``, empty, not decodable, or
        has a row whose field count differs from the header's.
    """
    size = archive.getinfo(member).file_size
    if size > max_bytes:
        raise AcquisitionError(f"{member}: {size} bytes exceeds limit {max_bytes}")
    raw = archive.read(member)
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            text = raw.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise AcquisitionError(f"{member}: not decodable as UTF-8 or cp1252")

    reader = csv.reader(io.StringIO(text, newline=""))
    header = next(reader, None)
    if not header:
        raise AcquisitionError(f"{member}: empty file")
    rows: list[list[str]] = []
    n_blank = 0
    for row in reader:
        if not row:
            n_blank += 1
            continue
        if len(row) != len(header):
            raise AcquisitionError(
                f"{member}: line {reader.line_num} has {len(row)} fields, "
                f"header has {len(header)}"
            )
        rows.append(row)
    if n_blank:
        logger.info("%s: skipped %d blank lines", member, n_blank)
    return header, rows, encoding


def _column_index(header: list[str], *candidates: str) -> int:
    """Index of the first header field whose normalized name is in ``candidates``."""
    normalized = [re.sub(r"[^a-z0-9]", "", h.lower()) for h in header]
    for candidate in candidates:
        if candidate in normalized:
            return normalized.index(candidate)
    raise AcquisitionError(f"none of {candidates} in header {header}")


def _parse_cms_date(text: str, context: str) -> date:
    """Parse the MM/DD/YYYY dates CMS uses in the start and end columns."""
    try:
        return datetime.strptime(text.strip(), "%m/%d/%Y").date()
    except ValueError:
        raise AcquisitionError(f"{context}: unparseable date {text!r}") from None


def verify_window(
    rows: list[list[str]],
    header: list[str],
    measure_id: str,
    expected: MeasureWindow,
) -> str:
    """Check that every row of ``measure_id`` has the expected collection window.

    Returns
    -------
    str
        The verified window as ``"YYYY-MM-DD/YYYY-MM-DD"``.

    Raises
    ------
    AcquisitionError
        If the measure is absent, a date is malformed, or any row has a
        different window (including a mix of windows).
    """
    i_measure = _column_index(header, "measureid")
    i_start = _column_index(header, "startdate")
    i_end = _column_index(header, "enddate")
    windows = {
        (
            _parse_cms_date(r[i_start], measure_id),
            _parse_cms_date(r[i_end], measure_id),
        )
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
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_rows(path: Path, header: list[str], rows: list[list[str]]) -> None:
    """Write rows as UTF-8 CSV with LF line endings, so checksums are stable."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def extract_snapshot(
    zip_path: Path,
    entry: ArchiveEntry,
    spec: SnapshotSpec,
    out_dir: Path,
    max_member_bytes: int,
) -> list[ExtractRecord]:
    """Write the extracts for one snapshot and return their provenance.

    The rows of "Timely and Effective Care - Hospital" for each measure in
    ``spec.measure_windows`` are always extracted, after their windows have
    been checked. When ``spec.keep_hospital_info`` is set, "Hospital
    General Information" and the footnote crosswalk are also written in full.
    """
    archive_sha = sha256_of(zip_path)
    records: list[ExtractRecord] = []

    def record(
        out: Path,
        n_rows: int,
        member: str,
        encoding: str,
        windows: dict[str, str],
        excluded: list[str],
    ) -> ExtractRecord:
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
        )  # fmt: skip

    with zipfile.ZipFile(zip_path) as archive:
        names = [n for n in archive.namelist() if n.lower().endswith(".csv")]

        member, excluded = find_member(names, TIMELY_CARE_PATTERN, TIMELY_CARE_FAMILY)
        header, rows, encoding = read_member_rows(archive, member, max_member_bytes)
        windows = {
            measure: verify_window(rows, header, measure, window)
            for measure, window in spec.measure_windows.items()
        }
        i_measure = _column_index(header, "measureid")
        kept = [r for r in rows if r[i_measure] in spec.measure_windows]
        out = out_dir / spec.measures_extract_name
        write_rows(out, header, kept)
        records.append(record(out, len(kept), member, encoding, windows, excluded))

        if spec.keep_hospital_info:
            member, excluded = find_member(
                names, HOSPITAL_INFO_PATTERN, HOSPITAL_INFO_FAMILY
            )
            header, rows, encoding = read_member_rows(archive, member, max_member_bytes)
            out = out_dir / spec.hospital_info_extract_name
            write_rows(out, header, rows)
            records.append(record(out, len(rows), member, encoding, {}, excluded))

            # CMS's own code-to-text table, so footnote meanings shown in the
            # report come from the source instead of being retyped.
            member, excluded = find_member(names, FOOTNOTE_PATTERN, FOOTNOTE_FAMILY)
            header, rows, encoding = read_member_rows(archive, member, max_member_bytes)
            out = out_dir / spec.footnote_extract_name
            write_rows(out, header, rows)
            records.append(record(out, len(rows), member, encoding, {}, excluded))
    return records


def build_manifest(
    records: list[ExtractRecord], live_dataset: dict[str, Any]
) -> dict[str, Any]:
    """Assemble the manifest dictionary (pure; written by ``write_manifest``)."""
    return {
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "source": "CMS Provider Data Catalog, hospital archive snapshots",
        "license": "U.S. government work, public domain",
        "note": (
            "Extracts are row subsets of the CMS files. All columns and values "
            "are kept as published text, re-serialised as UTF-8 CSV with LF "
            "line endings."
        ),
        "live_dataset_at_acquisition": live_dataset,
        "extracts": [asdict(r) for r in records],
    }


def write_manifest(path: Path, manifest: dict[str, Any]) -> None:
    """Write the manifest as JSON with LF line endings on every platform."""
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(manifest, handle, indent=2)
        handle.write("\n")


def read_manifest(path: Path) -> dict[str, Any] | None:
    """Load an existing manifest, or return None if there is none yet."""
    if not path.exists():
        return None
    with path.open(encoding="utf-8") as handle:
        manifest: dict[str, Any] = json.load(handle)
    return manifest


def compare_with_manifest(
    records: list[ExtractRecord], manifest: dict[str, Any] | None
) -> list[str]:
    """List differences between new extracts and the committed manifest.

    The comparison covers file names, archive checksums and extract
    checksums. An empty list means the new run reproduced the committed
    data exactly.
    """
    if manifest is None:
        return ["no committed manifest"]
    old = {e["extract_file"]: e for e in manifest["extracts"]}
    new = {r.extract_file: r for r in records}
    problems = [f"missing from new run: {name}" for name in sorted(old.keys() - new)]
    problems += [f"not in manifest: {name}" for name in sorted(new.keys() - old)]
    for name in sorted(old.keys() & new.keys()):
        for key in ("archive_sha256", "extract_sha256", "n_rows"):
            if old[name][key] != getattr(new[name], key):
                problems.append(f"{name}: {key} changed")
    return problems


def acquire_all(
    source: DataSourceConfig, config: AnalysisConfig, *, update: bool = False
) -> list[ExtractRecord]:
    """Download, verify and extract every snapshot, then commit the results.

    Extracts are built in a temporary directory. If they differ from the
    committed manifest, the run raises ``AcquisitionError`` and leaves
    ``data/raw/`` untouched, unless ``update`` is true. When ``update`` is
    true, or no manifest exists yet, the new files replace the old ones
    and the manifest is rewritten.
    """
    committed = read_manifest(config.manifest_path)
    known_sha = (
        {e["archive_name"]: e["archive_sha256"] for e in committed["extracts"]}
        if committed and not update
        else {}
    )
    records: list[ExtractRecord] = []
    with (
        tempfile.TemporaryDirectory() as tmp,
        CmsArchiveClient(
            source, config.cache_dir, known_archive_sha256=known_sha
        ) as client,
    ):
        staging = Path(tmp)
        for spec in source.snapshots:
            zip_path, entry = client.download(spec)
            records.extend(
                extract_snapshot(
                    zip_path, entry, spec, staging, source.max_member_bytes
                )
            )
        problems = compare_with_manifest(records, committed)
        if problems and committed is not None and not update:
            raise AcquisitionError(
                "new extracts differ from the committed manifest "
                "(re-run with --update to accept): " + "; ".join(problems)
            )
        if committed is None or update:
            config.raw_dir.mkdir(parents=True, exist_ok=True)
            for record in records:
                shutil.copyfile(
                    staging / record.extract_file, config.raw_dir / record.extract_file
                )
            write_manifest(
                config.manifest_path,
                build_manifest(records, client.live_dataset_metadata()),
            )
    return records


NEW_RELEASE_RULE = (
    "A new release never triggers re-analysis: analyzing one requires a new, "
    "tagged plan section first (ANALYSIS_PLAN.md, plan-v2, E4)."
)


def newer_releases(
    listing: Mapping[str, ArchiveEntry], used: Iterable[SnapshotSpec]
) -> list[ArchiveEntry]:
    """Return listed releases dated after the newest release the project uses.

    Only the archive listing is read; nothing is downloaded. The listing
    cannot say which calendar year a release covers (that needs the zip),
    so the result is a prompt to look, not a decision.
    """
    newest = max(spec.release_date for spec in used)
    return sorted(
        (entry for entry in listing.values() if entry.release_date > newest),
        key=lambda entry: entry.release_date,
    )


def new_release_report(client: CmsArchiveClient) -> list[str]:
    """Lines printed by ``--list-new``."""
    used = (*DEFAULT_SNAPSHOTS, *EXTENSION_SNAPSHOTS)
    newest = max(spec.release_date for spec in used)
    entries = newer_releases(client.list_archives(), used)
    lines = [f"Newest release used: {newest.isoformat()}"]
    if entries:
        lines += [f"Newer: {e.name} ({e.size_bytes / 1e6:.1f} MB)" for e in entries]
    else:
        lines.append("No newer release is listed.")
    return [*lines, NEW_RELEASE_RULE]


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point: ``uv run python -m src.acquire [--update]``."""
    parser = argparse.ArgumentParser(
        description="Rebuild data/raw/ from CMS archives and verify it."
    )
    parser.add_argument(
        "--update",
        action="store_true",
        help="accept differences from the committed manifest and rewrite it",
    )
    which = parser.add_mutually_exclusive_group()
    which.add_argument(
        "--extensions",
        action="store_true",
        help=(
            "work on the plan-v2 releases in data/extensions/raw/ instead of "
            "the graded releases in data/raw/"
        ),
    )
    which.add_argument(
        "--list-new",
        action="store_true",
        help="only list CMS releases newer than any the project uses (no download)",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    source, config = DataSourceConfig(), AnalysisConfig()
    if args.list_new:
        with CmsArchiveClient(source, config.cache_dir) as client:
            print("\n".join(new_release_report(client)))
        return
    if args.extensions:
        # Own folder and manifest: the graded manifest is never rewritten.
        source = DataSourceConfig(snapshots=EXTENSION_SNAPSHOTS)
        config = dataclasses.replace(config, raw_dir=ExtensionConfig().raw_dir)
    records = acquire_all(source, config, update=args.update)
    verb = "updated" if args.update else "verified against the manifest"
    for record in records:
        logger.info("%s: %s (%d rows)", verb, record.extract_file, record.n_rows)


if __name__ == "__main__":
    main()
