"""Tests for the configuration objects: invalid settings must fail loudly."""

from __future__ import annotations

from collections.abc import Callable
from datetime import date

import pytest

from src.config import (
    EXTENSION_SNAPSHOTS,
    AnalysisConfig,
    DataSourceConfig,
    ExtensionConfig,
    MeasureWindow,
    SnapshotRole,
)

EXTENSION_ROLES = {SnapshotRole.OUTCOME_2021, SnapshotRole.OUTCOME_2023}


def test_default_config_is_valid_and_matches_plan() -> None:
    config = AnalysisConfig()
    # Values pre-specified in ANALYSIS_PLAN.md.
    assert config.seed == 20261210
    assert config.n_bootstrap == 10_000
    assert config.n_permutation == 10_000
    assert config.negligible_threshold_min == 5.0
    assert config.operational_threshold_min == 15.0
    assert config.tier_contrast == ("very high", "low")


@pytest.mark.parametrize(
    "overrides",
    [
        {"ci_level": 1.0},
        {"ci_level": 0.0},
        {"n_bootstrap": 10_001},
        {"negligible_threshold_min": 20.0},
        {"tier_contrast": ("very high", "tiny")},
        {"tier_contrast": ("low", "low")},
        {"n_mc_batches": 0},
        {"matched_count_tolerance": 1.5},
    ],
)
def test_invalid_settings_raise(overrides: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        AnalysisConfig(**overrides)  # type: ignore[arg-type]  # deliberate bad input


def test_measure_window_rejects_reversed_dates() -> None:
    with pytest.raises(ValueError):
        MeasureWindow(date(2025, 12, 31), date(2025, 1, 1))


def test_every_role_has_exactly_one_snapshot() -> None:
    # Graded roles live in the default source and plan-v2 roles in the
    # extension source; no role and no release appears in both.
    source = DataSourceConfig()
    extension = DataSourceConfig(snapshots=EXTENSION_SNAPSHOTS)
    graded_roles = [spec.role for spec in source.snapshots]
    assert sorted(graded_roles) == sorted(set(SnapshotRole) - EXTENSION_ROLES)
    assert {spec.role for spec in extension.snapshots} == EXTENSION_ROLES
    assert not {s.release_date for s in source.snapshots} & {
        s.release_date for s in extension.snapshots
    }
    for role in graded_roles:
        assert source.snapshot(role).role is role
    with pytest.raises(KeyError):
        source.snapshot(SnapshotRole.OUTCOME_2021)


def test_extension_releases_are_full_calendar_years() -> None:
    # Plan-v2, E1: the 2021 and 2023 OP-18b windows are full calendar years.
    for spec, year in zip(EXTENSION_SNAPSHOTS, (2021, 2023), strict=True):
        assert spec.op18b_window == MeasureWindow(date(year, 1, 1), date(year, 12, 31))


@pytest.mark.parametrize(
    "make",
    [
        lambda: ExtensionConfig(early_share_cutoffs=(2 / 3, 1 / 3)),
        lambda: ExtensionConfig(early_share_cutoffs=(0.0, 0.5)),
        lambda: ExtensionConfig(ipw_truncation_percentiles=(99.0, 1.0)),
        lambda: ExtensionConfig(min_ess_fraction=0.0),
    ],
)
def test_invalid_extension_settings_raise(make: Callable[[], ExtensionConfig]) -> None:
    with pytest.raises(ValueError):
        make()


def test_extension_data_live_apart_from_the_graded_data() -> None:
    assert ExtensionConfig().raw_dir != AnalysisConfig().raw_dir
    assert ExtensionConfig().manifest_path.parent == ExtensionConfig().raw_dir


def test_snapshot_file_names_follow_cms_pattern() -> None:
    spec = DataSourceConfig().snapshot(SnapshotRole.OUTCOME_2019)
    assert spec.archive_name == "hospitals_2021-01-27.zip"


def test_data_source_rejects_two_snapshots_for_one_role() -> None:
    source = DataSourceConfig()
    with pytest.raises(ValueError):
        DataSourceConfig(snapshots=(*source.snapshots, source.snapshots[0]))


def test_measure_windows_cover_both_extracted_measures() -> None:
    spec = DataSourceConfig().snapshot(SnapshotRole.TIER_2018)
    assert set(spec.measure_windows) == {"OP_18b", "EDV"}
    assert spec.measure_windows["EDV"] == spec.edv_window
