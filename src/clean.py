"""Turn the committed raw extracts into the one-row-per-hospital analysis table.

Pipeline (each step is a function so it can be tested on its own)::

    read_extract -> standardize_column_names
        -> stage_measures / stage_hospital_info     (parse values in Python)
        -> build_database                           (SQLite, sql/01_stage.sql)
        -> build_hospital_table                     (sql/02_pivot_join.sql)
        -> add_change_scores / matched_pairs        (pandas)

Value-level rules (CCN format, what counts as a numeric score, footnote
codes, tier labels) are implemented here and follow ANALYSIS_PLAN.md,
"Rules for keys, scores and footnotes". Reshaping and joining are done in
SQL; see the comment at the top of ``sql/01_stage.sql`` for why.

Nothing in this module drops a row silently: every exclusion is either an
error (rule violations) or a recorded status that the attrition table
counts.
"""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import AnalysisConfig, DataSourceConfig, SnapshotRole

CCN_PATTERN = re.compile(r"^[0-9A-Z]{6}$")
"""A CMS Certification Number: six digits or upper-case letters."""

NOT_AVAILABLE = "not available"

# Older releases name the key column "Provider ID"; newer ones "Facility ID".
_COLUMN_ALIASES = {"provider_id": "facility_id"}

_HOSPITAL_INFO_COLUMNS = {
    "facility_id": "ccn",
    "hospital_type": "hospital_type",
    "hospital_ownership": "hospital_ownership",
    "state": "state",
    "emergency_services": "emergency_services",
}


class DataRuleError(ValueError):
    """Raised when raw data break a rule stated in the analysis plan."""


# ---------------------------------------------------------------------------
# Value-level parsing
# ---------------------------------------------------------------------------


def read_extract(path: Path) -> pd.DataFrame:
    """Read a committed extract with every value kept as text.

    ``keep_default_na=False`` stops pandas from turning strings such as
    "Not Available" or "" into NaN on its own; deciding what is missing is
    the job of the parsing functions below, which record why.
    """
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")


def standardize_column_names(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with snake_case column names and aliases resolved.

    Examples
    --------
    "Facility ID" -> "facility_id", "City/Town" -> "city_town",
    "Provider ID" -> "facility_id".
    """
    renamed = {}
    for column in frame.columns:
        snake = re.sub(r"[^0-9a-z]+", "_", column.strip().lower()).strip("_")
        renamed[column] = _COLUMN_ALIASES.get(snake, snake)
    if len(set(renamed.values())) != len(renamed):
        raise DataRuleError(f"column names collide after renaming: {renamed}")
    return frame.rename(columns=renamed)


def standardize_ccn(ccn: pd.Series) -> pd.Series:
    """Validate CMS Certification Numbers and return them as 6-character text.

    Raises
    ------
    DataRuleError
        If any value is not exactly six digits or upper-case letters. Values
        are never padded or truncated: a short CCN means the file was read
        as numbers somewhere upstream, which must be fixed there.
    """
    cleaned = ccn.astype(str).str.strip()
    bad = ~cleaned.str.fullmatch(CCN_PATTERN)
    if bad.any():
        examples = cleaned[bad].unique()[:5].tolist()
        raise DataRuleError(f"{int(bad.sum())} invalid CCNs, e.g. {examples}")
    return cleaned


def parse_score(score_text: pd.Series) -> pd.DataFrame:
    """Parse OP-18b scores under the plan's rule for a usable value.

    A score is usable if, after trimming whitespace, it parses as a finite
    number greater than zero. There is no upper cap (large values are
    reported, not removed).

    Returns
    -------
    pandas.DataFrame
        ``score_min`` (float minutes, NaN when unusable) and
        ``invalid_reason`` (None, "not numeric" or "not positive").
    """
    stripped = score_text.astype(str).str.strip()
    # errors="coerce" maps non-numeric text to NaN; the reason is recorded
    # in the next lines, so nothing becomes missing without a label.
    value = pd.to_numeric(stripped, errors="coerce")
    not_numeric = value.isna() | ~np.isfinite(value.fillna(0.0))
    not_positive = ~not_numeric & (value <= 0)
    # Build the reasons as a plain object array so "no problem" is a real
    # None (pandas would otherwise store it as NaN, which reads ambiguously).
    reason_values = np.select(
        [not_numeric.to_numpy(), not_positive.to_numpy()],
        ["not numeric", "not positive"],
        default="",
    ).astype(object)
    reason_values[reason_values == ""] = None
    reason = pd.Series(reason_values, index=score_text.index, dtype=object)
    usable = value.where(~(not_numeric | not_positive))
    return pd.DataFrame({"score_min": usable.astype(float), "invalid_reason": reason})


def parse_footnote_codes(footnote_text: pd.Series) -> pd.Series:
    """Canonicalize CMS footnote fields to sorted, comma-joined integer codes.

    "3, 1" and "1,3" both become "1,3"; "" stays "".

    Raises
    ------
    DataRuleError
        If a footnote token is not an integer (an unknown CMS format).
    """

    def canonical(text: str) -> str:
        tokens = [t.strip() for t in text.split(",") if t.strip()]
        if not all(t.isdigit() for t in tokens):
            raise DataRuleError(f"unexpected footnote value {text!r}")
        return ",".join(str(c) for c in sorted({int(t) for t in tokens}))

    return footnote_text.astype(str).map(canonical)


def has_footnote_code(codes: pd.Series, code: int) -> pd.Series:
    """Return True where a canonical footnote string contains ``code``."""
    return codes.fillna("").map(lambda s: str(code) in s.split(",") if s else False)


def normalize_tier(tier_text: pd.Series, allowed: tuple[str, ...]) -> pd.Series:
    """Lower-case and trim ED-volume tier labels and check them.

    Raises
    ------
    DataRuleError
        If a label is neither an allowed tier nor "not available".
    """
    normalized = tier_text.astype(str).str.strip().str.lower()
    unknown = ~normalized.isin([*allowed, NOT_AVAILABLE])
    if unknown.any():
        raise DataRuleError(f"unknown tier labels: {normalized[unknown].unique()}")
    return normalized


def parse_sample_size(sample_text: pd.Series) -> pd.Series:
    """Parse the abstracted-case count; blanks and text become missing (Int64)."""
    stripped = sample_text.astype(str).str.strip()
    value = pd.to_numeric(stripped.where(stripped.str.fullmatch(r"\d+")))
    return value.astype("Int64")


# ---------------------------------------------------------------------------
# Staging
# ---------------------------------------------------------------------------


def stage_measures(
    extracts: Mapping[SnapshotRole, pd.DataFrame],
    config: AnalysisConfig,
) -> pd.DataFrame:
    """Build the long ``measure_values`` table from the timely-care extracts.

    Parameters
    ----------
    extracts
        Raw extracts keyed by role, with standardized column names.
    config
        Supplies the allowed tier labels.
    """
    frames = []
    for role, raw in extracts.items():
        staged = pd.DataFrame(
            {
                "role": role.value,
                "ccn": standardize_ccn(raw["facility_id"]),
                "measure_id": raw["measure_id"],
                "score_text": raw["score"],
                "sample_size": parse_sample_size(raw["sample"]),
                "footnote_codes": parse_footnote_codes(raw["footnote"]),
            }
        )
        is_op18b = staged["measure_id"].eq("OP_18b")
        parsed = parse_score(staged["score_text"].where(is_op18b, ""))
        staged["score_min"] = parsed["score_min"].where(is_op18b)
        staged["invalid_reason"] = parsed["invalid_reason"].where(is_op18b)
        staged["tier"] = None
        is_edv = staged["measure_id"].eq("EDV")
        staged.loc[is_edv, "tier"] = normalize_tier(
            staged.loc[is_edv, "score_text"], config.tier_levels
        )
        frames.append(staged)
    return pd.concat(frames, ignore_index=True)


def stage_hospital_info(
    extracts: Mapping[SnapshotRole, pd.DataFrame],
) -> pd.DataFrame:
    """Build the ``hospital_info`` table (one row per release and hospital)."""
    frames = []
    for role, raw in extracts.items():
        subset = raw[list(_HOSPITAL_INFO_COLUMNS)].rename(
            columns=_HOSPITAL_INFO_COLUMNS
        )
        subset = subset.assign(role=role.value, ccn=standardize_ccn(subset["ccn"]))
        frames.append(subset)
    return pd.concat(frames, ignore_index=True)


def build_database(
    measures: pd.DataFrame,
    hospital_info: pd.DataFrame,
    sql_dir: Path,
) -> sqlite3.Connection:
    """Create the in-memory SQLite staging database and load both tables.

    The schema in ``sql/01_stage.sql`` declares primary keys, so a duplicate
    CCN within a release and measure raises ``sqlite3.IntegrityError``.
    """
    connection = sqlite3.connect(":memory:")
    connection.executescript((sql_dir / "01_stage.sql").read_text(encoding="utf-8"))
    measure_columns = [
        "role", "ccn", "measure_id", "score_text", "score_min",
        "invalid_reason", "tier", "sample_size", "footnote_codes",
    ]  # fmt: skip
    _insert(connection, "measure_values", measures[measure_columns])
    info_columns = ["role", *_HOSPITAL_INFO_COLUMNS.values()]
    _insert(connection, "hospital_info", hospital_info[info_columns])
    return connection


def _insert(connection: sqlite3.Connection, table: str, frame: pd.DataFrame) -> None:
    """Insert rows with an explicit INSERT so the declared schema is enforced.

    ``DataFrame.to_sql`` would create its own table and skip the primary-key
    and CHECK constraints in ``01_stage.sql``; this keeps them in force.
    """
    columns = ", ".join(frame.columns)
    placeholders = ", ".join("?" for _ in frame.columns)
    rows = [
        tuple(None if pd.isna(v) else (int(v) if isinstance(v, np.integer) else v)
              for v in row)
        for row in frame.itertuples(index=False, name=None)
    ]  # fmt: skip
    with connection:
        connection.executemany(
            f"INSERT INTO {table} ({columns}) VALUES ({placeholders})", rows
        )


def run_query(connection: sqlite3.Connection, sql_path: Path) -> pd.DataFrame:
    """Run one query file against the staging database."""
    return pd.read_sql_query(sql_path.read_text(encoding="utf-8"), connection)


# ---------------------------------------------------------------------------
# Analysis table
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StagedData:
    """Everything the report needs from the data pipeline.

    Attributes
    ----------
    hospitals
        One row per hospital listed in the 2019 or 2025 OP-18b file
        (output of ``sql/02_pivot_join.sql`` plus derived columns).
    attrition
        Counts by 2019/2025 status and footnotes (``sql/03_attrition.sql``).
    row_counts
        Rows at each pipeline stage, shown in the report.
    hospital_info
        Raw Hospital General Information extracts (standardized column
        names), keyed by snapshot role. Used only for descriptive linkage
        of hospitals whose CCN changed.
    """

    hospitals: pd.DataFrame
    attrition: pd.DataFrame
    row_counts: dict[str, int]
    hospital_info: dict[SnapshotRole, pd.DataFrame]

    @property
    def matched(self) -> pd.DataFrame:
        """Hospitals with a usable OP-18b value in both 2019 and 2025."""
        return matched_pairs(self.hospitals)


def add_change_scores(hospitals: pd.DataFrame, config: AnalysisConfig) -> pd.DataFrame:
    """Add d = 2025 - 2019 (minutes), relative change and analysis flags.

    Flags follow ANALYSIS_PLAN.md: critical access status, footnote code 3
    in either year (sensitivity row C), sample >= 100 in both years
    (sensitivity row D), and whether the tier is in the pre-specified
    contrast.
    """
    out = hospitals.copy()
    out["change_min"] = out["op18b_2025_min"] - out["op18b_2019_min"]
    out["relative_change"] = out["change_min"] / out["op18b_2019_min"]
    out["is_critical_access"] = out["hospital_type"].eq(config.critical_access_type)
    out["has_short_period_footnote"] = has_footnote_code(
        out["footnotes_2019"], 3
    ) | has_footnote_code(out["footnotes_2025"], 3)
    out["sample_at_least_100"] = (out["sample_2019"] >= 100) & (
        out["sample_2025"] >= 100
    )
    out["sample_at_least_100"] = out["sample_at_least_100"].fillna(False).astype(bool)
    out["in_tier_contrast"] = out["tier_2018"].isin(config.tier_contrast)
    return out


def matched_pairs(hospitals: pd.DataFrame) -> pd.DataFrame:
    """Rows with a usable OP-18b value in both outcome years (the analysis set)."""
    both = hospitals["op18b_2019_min"].notna() & hospitals["op18b_2025_min"].notna()
    return hospitals.loc[both].reset_index(drop=True)


ANALYSIS_COLUMNS = (
    "ccn",
    "state",
    "hospital_type",
    "hospital_ownership",
    "tier_2018",
    "op18b_2018_min",
    "op18b_2019_min",
    "op18b_2025_min",
    "change_min",
    "relative_change",
    "footnotes_2019",
    "footnotes_2025",
    "sample_2019",
    "sample_2025",
    "is_critical_access",
    "has_short_period_footnote",
    "sample_at_least_100",
    "in_tier_contrast",
    "type_from_2025",
)
"""Columns written to ``data/processed/analysis.csv``, in order."""


def write_analysis_table(matched: pd.DataFrame, path: Path) -> Path:
    """Write the matched-pair analysis table as CSV and return the path.

    The file is a convenience copy for readers who want the analysis data
    without running the pipeline; nothing in the analysis reads it back.
    Rows are sorted by CCN and lines end in LF, so the file is identical
    on every platform and only changes when the data do.

    Raises
    ------
    DataRuleError
        If ``matched`` contains a row without a change score.
    """
    if matched["change_min"].isna().any():
        raise DataRuleError("analysis table must contain matched pairs only")
    path.parent.mkdir(parents=True, exist_ok=True)
    table = matched.loc[:, list(ANALYSIS_COLUMNS)].sort_values("ccn")
    # Chart counts are whole numbers; SQLite hands them back as floats.
    table = table.astype({"sample_2019": "Int64", "sample_2025": "Int64"})
    table.to_csv(path, index=False, lineterminator="\n")
    return path


def load_raw_extracts(
    config: AnalysisConfig, source: DataSourceConfig
) -> tuple[dict[SnapshotRole, pd.DataFrame], dict[SnapshotRole, pd.DataFrame]]:
    """Read every committed extract named by the snapshot specifications.

    Returns
    -------
    measures, hospital_info
        Standardized-column frames keyed by snapshot role.
    """
    measures: dict[SnapshotRole, pd.DataFrame] = {}
    info: dict[SnapshotRole, pd.DataFrame] = {}
    for spec in source.snapshots:
        measures[spec.role] = standardize_column_names(
            read_extract(config.raw_dir / spec.measures_extract_name)
        )
        if spec.keep_hospital_info:
            info[spec.role] = standardize_column_names(
                read_extract(config.raw_dir / spec.hospital_info_extract_name)
            )
    return measures, info


def build_staged_data(config: AnalysisConfig, source: DataSourceConfig) -> StagedData:
    """Run the full data pipeline from committed extracts to the analysis table."""
    raw_measures, raw_info = load_raw_extracts(config, source)
    measures = stage_measures(raw_measures, config)
    info = stage_hospital_info(raw_info)
    connection = build_database(measures, info, config.sql_dir)
    try:
        hospitals = run_query(connection, config.sql_dir / "02_pivot_join.sql")
        attrition = run_query(connection, config.sql_dir / "03_attrition.sql")
    finally:
        connection.close()
    hospitals = add_change_scores(hospitals, config)
    row_counts = {
        "raw measure rows": sum(len(f) for f in raw_measures.values()),
        "staged measure rows": len(measures),
        "raw hospital-info rows": sum(len(f) for f in raw_info.values()),
        "hospitals in either outcome file": len(hospitals),
        "matched pairs": len(matched_pairs(hospitals)),
    }
    return StagedData(
        hospitals=hospitals,
        attrition=attrition,
        row_counts=row_counts,
        hospital_info=raw_info,
    )


def load_footnote_crosswalks(
    config: AnalysisConfig, source: DataSourceConfig
) -> dict[str, pd.DataFrame]:
    """Read the committed CMS footnote crosswalks, keyed by release date."""
    return {
        spec.release_date.isoformat(): read_extract(
            config.raw_dir / spec.footnote_extract_name
        )
        for spec in source.snapshots
        if spec.keep_hospital_info
    }
