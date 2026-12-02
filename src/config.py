"""Single source of truth for analysis settings and CMS snapshot metadata.

Every tunable number in the project (seed, resampling sizes, thresholds,
interval levels, paths) lives in :class:`AnalysisConfig`, and every data
release is described by a :class:`SnapshotSpec`. Functions receive these
objects as arguments instead of reading module-level constants, so the
analysis has no hidden global state and a reader can see every choice in
one place.

Both classes are frozen dataclasses: settings cannot change after the
analysis starts, and two runs with equal configs are guaranteed to use the
same values.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from enum import StrEnum
from pathlib import Path


class SnapshotRole(StrEnum):
    """What each CMS release is used for in the analysis."""

    OUTCOME_2025 = "outcome_2025"
    """Calendar-2025 OP-18b values (the follow-up year)."""

    OUTCOME_2019 = "outcome_2019"
    """Calendar-2019 OP-18b values (the baseline year)."""

    PRE_2018 = "pre_2018"
    """Calendar-2018 OP-18b values (pre-period comparison and prediction feature)."""

    TIER_2018 = "tier_2018"
    """Calendar-2018 ED volume tier (EDV), fixed before the baseline year."""

    OUTCOME_2021 = "outcome_2021"
    """Calendar-2021 OP-18b values (plan-v2 extension E1 only)."""

    OUTCOME_2023 = "outcome_2023"
    """Calendar-2023 OP-18b values (plan-v2 extension E1 only)."""


@dataclass(frozen=True)
class MeasureWindow:
    """The collection period CMS reports for one measure in one release."""

    start: date
    end: date

    def __post_init__(self) -> None:
        if self.end <= self.start:
            raise ValueError(f"window end {self.end} is not after start {self.start}")


@dataclass(frozen=True)
class SnapshotSpec:
    """One archived CMS hospital release and what we expect to find in it.

    The expected windows are checked against the file on download. If CMS
    ever re-issued an archive with different contents, acquisition stops
    instead of silently analysing the wrong years.

    Parameters
    ----------
    role
        How the release is used in the analysis.
    release_date
        CMS release date; it is also the archive's file-name stem.
    op18b_window
        Expected OP-18b collection period in this release.
    edv_window
        Expected ED-volume (EDV) collection period in this release.
    keep_hospital_info
        Whether to also extract "Hospital General Information" (hospital
        type, ownership, state) and CMS's footnote crosswalk from this
        release.
    """

    role: SnapshotRole
    release_date: date
    op18b_window: MeasureWindow
    edv_window: MeasureWindow
    keep_hospital_info: bool = False

    @property
    def measure_windows(self) -> dict[str, MeasureWindow]:
        """Expected collection window per CMS measure ID extracted from this release.

        This is the single list of measures the pipeline extracts and checks.
        """
        return {"OP_18b": self.op18b_window, "EDV": self.edv_window}

    @property
    def archive_name(self) -> str:
        """File name of the archive zip on the CMS server."""
        return f"hospitals_{self.release_date.isoformat()}.zip"

    @property
    def measures_extract_name(self) -> str:
        """File name of the committed OP-18b/EDV row extract."""
        return f"timely_effective_care_{self.role.value}_{self.release_date}.csv"

    @property
    def hospital_info_extract_name(self) -> str:
        """File name of the committed hospital-information extract."""
        return f"hospital_general_info_{self.release_date}.csv"

    @property
    def footnote_extract_name(self) -> str:
        """File name of the committed CMS footnote crosswalk (code -> text)."""
        return f"footnote_crosswalk_{self.release_date}.csv"


def _window(start: str, end: str) -> MeasureWindow:
    """Build a :class:`MeasureWindow` from ISO date strings."""
    return MeasureWindow(date.fromisoformat(start), date.fromisoformat(end))


# Collection windows below were read from the archive files on 2026-12-02
# before any outcome was computed (see ANALYSIS_PLAN.md, "Data").
DEFAULT_SNAPSHOTS: tuple[SnapshotSpec, ...] = (
    SnapshotSpec(
        role=SnapshotRole.OUTCOME_2025,
        release_date=date(2026, 11, 12),
        op18b_window=_window("2025-01-01", "2025-12-31"),
        edv_window=_window("2024-01-01", "2024-12-31"),
        keep_hospital_info=True,
    ),
    SnapshotSpec(
        role=SnapshotRole.OUTCOME_2019,
        release_date=date(2021, 1, 27),
        op18b_window=_window("2019-01-01", "2019-12-31"),
        edv_window=_window("2019-01-01", "2019-12-31"),
        keep_hospital_info=True,
    ),
    SnapshotSpec(
        role=SnapshotRole.PRE_2018,
        release_date=date(2019, 10, 31),
        op18b_window=_window("2018-01-01", "2018-12-31"),
        edv_window=_window("2017-01-01", "2017-12-31"),
    ),
    SnapshotSpec(
        role=SnapshotRole.TIER_2018,
        release_date=date(2020, 1, 4),
        op18b_window=_window("2018-04-01", "2019-03-31"),
        edv_window=_window("2018-01-01", "2018-12-31"),
    ),
)


# Plan-v2 extensions (ANALYSIS_PLAN.md, "Extensions after the course
# deadline"). Each is the only archive release whose OP-18b window is the
# full calendar year; windows and row counts were read before the plan-v2
# tag. Kept apart from DEFAULT_SNAPSHOTS so the graded pipeline never reads
# them.
EXTENSION_SNAPSHOTS: tuple[SnapshotSpec, ...] = (
    SnapshotSpec(
        role=SnapshotRole.OUTCOME_2021,
        release_date=date(2022, 10, 6),
        op18b_window=_window("2021-01-01", "2021-12-31"),
        edv_window=_window("2020-01-01", "2020-12-31"),
    ),
    SnapshotSpec(
        role=SnapshotRole.OUTCOME_2023,
        release_date=date(2024, 10, 30),
        op18b_window=_window("2023-01-01", "2023-12-31"),
        edv_window=_window("2022-01-01", "2022-12-31"),
    ),
)


@dataclass(frozen=True)
class DataSourceConfig:
    """Where the CMS data come from.

    The archive listing endpoint returns permanent zip URLs; the metastore
    endpoint is queried once only to record the live dataset's dates in the
    manifest (the live dataset is overwritten each quarter, so it is never
    used as analysis input).
    """

    base_url: str = "https://data.cms.gov"
    archive_listing_path: str = (
        "/provider-data/api/1/archive/aggregate/theme/hospitals/relative"
    )
    live_dataset_id: str = "yv7e-xc69"
    metastore_path_template: str = (
        "/provider-data/api/1/metastore/schemas/dataset/items/{dataset_id}"
    )
    request_timeout_s: float = 120.0
    max_member_bytes: int = 200_000_000
    """Refuse to read a zip member larger than this (guards against zip bombs)."""

    snapshots: tuple[SnapshotSpec, ...] = DEFAULT_SNAPSHOTS

    def __post_init__(self) -> None:
        roles = [spec.role for spec in self.snapshots]
        if len(roles) != len(set(roles)):
            raise ValueError(f"each role needs exactly one snapshot, got {roles}")

    def snapshot(self, role: SnapshotRole) -> SnapshotSpec:
        """Return the snapshot used for ``role``.

        Raises
        ------
        KeyError
            If no snapshot is configured for ``role``.
        """
        for spec in self.snapshots:
            if spec.role is role:
                return spec
        raise KeyError(f"no snapshot configured for role {role!r}")


@dataclass(frozen=True)
class AnalysisConfig:
    """Pre-specified analysis settings (mirrors ANALYSIS_PLAN.md).

    Notes
    -----
    Changing any value here after the ``plan-v1`` tag is a deviation from
    the analysis plan and must be listed in the report.
    """

    seed: int = 20261210
    """Root seed. Child streams are spawned per task with ``SeedSequence``."""

    n_bootstrap: int = 10_000
    n_permutation: int = 10_000
    n_mc_batches: int = 10
    """Batches used to estimate Monte Carlo error of resampling results."""

    ci_level: float = 0.95
    prediction_interval_level: float = 0.80

    negligible_threshold_min: float = 5.0
    """Changes within +/- this many minutes are called operationally negligible."""

    operational_threshold_min: float = 15.0
    """A change this large matches a deliberate throughput intervention."""

    min_distinct_bootstrap_medians: int = 5
    """Below this many distinct bootstrap medians, the mean becomes the lead."""

    tier_levels: tuple[str, ...] = ("low", "medium", "high", "very high")
    tier_contrast: tuple[str, str] = ("very high", "low")
    critical_access_type: str = "Critical Access Hospitals"

    n_cv_folds: int = 5

    expected_matched_hospitals: int = 3_760
    """Feasibility count of hospitals with numeric OP-18b in 2019 and 2025."""

    matched_count_tolerance: float = 0.02
    """Allowed relative deviation from ``expected_matched_hospitals``."""

    raw_dir: Path = field(default_factory=lambda: Path("data/raw"))
    processed_dir: Path = field(default_factory=lambda: Path("data/processed"))
    cache_dir: Path = field(default_factory=lambda: Path("data/cache"))
    sql_dir: Path = field(default_factory=lambda: Path("sql"))
    figures_dir: Path = field(default_factory=lambda: Path("figures"))
    animations_dir: Path = field(default_factory=lambda: Path("figures/animations"))
    max_report_html_mb: float = 8.0

    def __post_init__(self) -> None:
        if not 0.0 < self.ci_level < 1.0:
            raise ValueError(f"ci_level must be in (0, 1), got {self.ci_level}")
        if not 0.0 < self.prediction_interval_level < 1.0:
            raise ValueError("prediction_interval_level must be in (0, 1)")
        if self.n_mc_batches < 2:
            raise ValueError("n_mc_batches must be at least 2")
        if self.n_bootstrap % self.n_mc_batches != 0:
            raise ValueError("n_bootstrap must be divisible by n_mc_batches")
        if not 0 < self.negligible_threshold_min < self.operational_threshold_min:
            raise ValueError("thresholds must satisfy 0 < negligible < operational")
        if not set(self.tier_contrast) <= set(self.tier_levels):
            raise ValueError("tier_contrast must name levels in tier_levels")
        if self.tier_contrast[0] == self.tier_contrast[1]:
            raise ValueError("tier_contrast must name two different levels")
        if not 0.0 <= self.matched_count_tolerance < 1.0:
            raise ValueError("matched_count_tolerance must be in [0, 1)")

    @property
    def manifest_path(self) -> Path:
        """Location of the provenance manifest for the raw extracts."""
        return self.raw_dir / "manifest.json"


@dataclass(frozen=True)
class ExtensionConfig:
    """Settings for the plan-v2 extensions (mirrors ANALYSIS_PLAN.md, plan-v2).

    Settings shared with the graded analysis (seed, the 10,000-resample
    bootstrap, batches, interval level, thresholds) come from
    :class:`AnalysisConfig`; only what plan-v2 adds lives here.

    Notes
    -----
    Changing any value here after the ``plan-v2`` tag is a deviation from
    the plan and must be logged.
    """

    raw_dir: Path = field(default_factory=lambda: Path("data/extensions/raw"))
    processed_dir: Path = field(
        default_factory=lambda: Path("data/extensions/processed")
    )
    figures_dir: Path = field(default_factory=lambda: Path("figures/extensions"))

    early_share_cutoffs: tuple[float, float] = (1 / 3, 2 / 3)
    """E1: cutoffs for S, the share of the 2019-2025 change present by 2021."""

    n_ipw_bootstrap: int = 2_000
    """E2: resamples, each refitting the propensity model."""
    ipw_truncation_percentiles: tuple[float, float] = (1.0, 99.0)
    max_weighted_smd: float = 0.1
    """E2: above this |SMD| for any covariate the row is "not balanced"."""
    min_ess_fraction: float = 0.5
    """E2: below this share of the matched set the row is "not balanced"."""

    n_coverage_samples: int = 1_000
    """E3: simulated samples per population."""
    n_coverage_bootstrap: int = 2_000
    """E3: inner bootstrap resamples per simulated sample."""

    def __post_init__(self) -> None:
        low, high = self.early_share_cutoffs
        if not 0.0 < low < high < 1.0:
            raise ValueError("early_share_cutoffs must satisfy 0 < low < high < 1")
        low, high = self.ipw_truncation_percentiles
        if not 0.0 <= low < high <= 100.0:
            raise ValueError(
                "ipw_truncation_percentiles must be increasing in [0, 100]"
            )
        if not 0.0 < self.min_ess_fraction <= 1.0:
            raise ValueError("min_ess_fraction must be in (0, 1]")

    @property
    def manifest_path(self) -> Path:
        """Location of the provenance manifest for the extension extracts."""
        return self.raw_dir / "manifest.json"
