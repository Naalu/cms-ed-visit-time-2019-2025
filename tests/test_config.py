"""Tests for the configuration objects: invalid settings must fail loudly."""

from __future__ import annotations

from datetime import date

import pytest

from src.config import (
    AnalysisConfig,
    DataSourceConfig,
    MeasureWindow,
    SnapshotRole,
)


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
    source = DataSourceConfig()
    roles = [spec.role for spec in source.snapshots]
    assert sorted(roles) == sorted(SnapshotRole)
    for role in SnapshotRole:
        assert source.snapshot(role).role is role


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
