"""Smoke and content tests for the figure functions.

Pixels are checked by eye in the rendered report. These tests check what
can be checked in code: each function returns a figure that saves, and the
data drawn match the data passed in.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.container import BarContainer
from matplotlib.figure import Figure

from src.config import AnalysisConfig
from src.inference import (
    primary_analysis,
    sensitivity_rows,
    tier_contrast,
    tier_subgroups,
)
from src.plots import (
    SCHEMATIC_BEFORE_MIN,
    SCHEMATIC_CHANGE_MIN,
    Theme,
    interval_text,
    plot_attrition_funnel,
    plot_bootstrap_distribution,
    plot_change_by_tier,
    plot_change_histogram,
    plot_estimand_schematic,
    plot_mae_differences,
    plot_paired_scatter,
    plot_permutation_and_bootstrap,
    plot_persistence,
    plot_sensitivity,
    save_figure,
    signed,
)

CONFIG = AnalysisConfig()
THEME = Theme()


@pytest.fixture(autouse=True)
def _close_figures() -> Iterator[None]:
    yield
    plt.close("all")


def _matched(n_per_tier: int = 30) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    tiers = [*CONFIG.tier_levels, None]
    rows = []
    for tier in tiers:
        before = rng.integers(80, 250, n_per_tier).astype(float)
        after = before + rng.integers(-30, 60, n_per_tier)
        rows.append(
            pd.DataFrame(
                {"op18b_2019_min": before, "op18b_2025_min": after, "tier_2018": tier}
            )
        )
    table = pd.concat(rows, ignore_index=True)
    table["change_min"] = table["op18b_2025_min"] - table["op18b_2019_min"]
    return table


def _bar_heights(figure: Figure) -> list[float]:
    """Heights of the bars drawn by bar()/barh()/hist() on the first axes."""
    (bars,) = [c for c in figure.axes[0].containers if isinstance(c, BarContainer)]
    return [float(bar.get_height()) for bar in bars.patches]


def _saves(figure: Figure, tmp_path: Path) -> None:
    path = save_figure(figure, tmp_path / "sub" / "figure.png")
    assert path.exists() and path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_signed_uses_typographic_minus() -> None:
    assert signed(-10) == "\u221210"
    assert signed(15.04, 1) == "+15.0"
    assert signed(0) == "+0"


def test_theme_does_not_leak_rc_settings() -> None:
    before = mpl.rcParams["axes.spines.top"]
    with THEME.activate():
        pass
    assert mpl.rcParams["axes.spines.top"] == before


def test_funnel_draws_one_bar_per_step(tmp_path: Path) -> None:
    steps = [("a", 100), ("b", 80), ("c", 50)]
    figure = plot_attrition_funnel(steps, THEME)
    (bars,) = [c for c in figure.axes[0].containers if isinstance(c, BarContainer)]
    assert [bar.get_width() for bar in bars.patches] == [100, 80, 50]
    _saves(figure, tmp_path)


def test_schematic_values_separate_the_two_estimands(tmp_path: Path) -> None:
    after = SCHEMATIC_BEFORE_MIN + SCHEMATIC_CHANGE_MIN
    # The figure exists to show median(d) differs from the change in medians.
    assert np.median(SCHEMATIC_CHANGE_MIN) == 20.0
    assert np.median(after) - np.median(SCHEMATIC_BEFORE_MIN) == 5.0
    gaps = np.diff(np.sort(after))
    assert gaps.min() >= 10  # end labels cannot overlap
    _saves(plot_estimand_schematic(THEME), tmp_path)


def test_histogram_counts_every_value_in_range(tmp_path: Path) -> None:
    change = pd.Series([-12.0, -3.0, 0.0, 4.0, 7.0, 15.0, 16.0, None])
    figure = plot_change_histogram(change, CONFIG, THEME)
    heights = _bar_heights(figure)
    # Seven non-missing values, all inside the 0.5-99.5 percentile range
    # rounded outward to multiples of 5.
    assert sum(heights) == 7
    _saves(figure, tmp_path)


def test_paired_scatter_has_one_panel_per_tier_and_counts_hidden_rows(
    tmp_path: Path,
) -> None:
    matched = _matched()
    figure = plot_paired_scatter(matched, CONFIG, THEME)
    assert len(figure.axes) == len(CONFIG.tier_levels)
    plotted = sum(
        np.asarray(axis.collections[0].get_offsets()).shape[0] for axis in figure.axes
    )
    notes = [text.get_text() for text in figure.texts]
    assert any("30 without a 2018 volume tier" in note for note in notes)
    # Every tiered row is either plotted or counted in the note.
    clipped = 4 * 30 - plotted
    if clipped:
        assert any(f"{clipped} beyond" in note for note in notes)
    else:
        assert not any("beyond" in note for note in notes)


def test_paired_scatter_counts_clipped_points_exactly() -> None:
    # Deterministic values: 2019 in 100-129, 2025 ten minutes later, so the
    # 99.5th percentile rounds up to 150 and nothing but the planted point
    # (2025 = 2,000) lies beyond it.
    before = np.tile(np.arange(100.0, 130.0), 4)
    matched = pd.DataFrame(
        {
            "op18b_2019_min": before,
            "op18b_2025_min": before + 10,
            "tier_2018": np.repeat(CONFIG.tier_levels, 30),
        }
    )
    matched.loc[0, "op18b_2025_min"] = 2_000.0
    figure = plot_paired_scatter(matched, CONFIG, THEME)
    plotted = sum(
        np.asarray(axis.collections[0].get_offsets()).shape[0] for axis in figure.axes
    )
    notes = " ".join(text.get_text() for text in figure.texts)
    assert plotted == 4 * 30 - 1
    assert "1 beyond 150 min" in notes


SMALL = AnalysisConfig(n_bootstrap=200, n_permutation=200, n_mc_batches=2)


def _matched_for_inference() -> pd.DataFrame:
    table = _matched()
    return table.assign(
        is_critical_access=np.arange(len(table)) % 3 == 0,
        op18b_2018_min=table["op18b_2019_min"] - 2,
        has_short_period_footnote=False,
        sample_at_least_100=True,
    )


def test_interval_text_uses_signed_one_decimal_values() -> None:
    assert interval_text(15.0, (14.0, 16.0)) == "+15.0 (+14.0 to +16.0)"
    assert interval_text(-2.5, (-4.0, -1.0)).startswith("\u22122.5")


def test_change_by_tier_draws_one_row_per_group(tmp_path: Path) -> None:
    groups = tier_subgroups(
        _matched_for_inference(),
        SMALL,
        primary_analysis(_matched_for_inference(), SMALL),
    )
    figure = plot_change_by_tier(groups, SMALL, THEME)
    labels = [t.get_text() for t in figure.axes[0].get_yticklabels()]
    assert labels[0].startswith("all matched") and len(labels) == 5
    values = [t.get_text() for t in figure.axes[0].texts]
    first = groups[0].result.median
    assert interval_text(first.estimate, first.interval) in values
    _saves(figure, tmp_path)


def test_bootstrap_distribution_counts_every_replicate(tmp_path: Path) -> None:
    primary = primary_analysis(_matched_for_inference(), SMALL)
    figure = plot_bootstrap_distribution(primary, THEME)
    for axis in figure.axes:
        (bars,) = [c for c in axis.containers if isinstance(c, BarContainer)]
        assert sum(bar.get_height() for bar in bars.patches) == SMALL.n_bootstrap
    _saves(figure, tmp_path)


def test_permutation_figure_and_sensitivity_forest_render(tmp_path: Path) -> None:
    matched = _matched_for_inference()
    contrast = tier_contrast(matched, SMALL)
    without = tier_contrast(matched, SMALL, exclude_critical_access=True)
    figure = plot_permutation_and_bootstrap(contrast, THEME)
    for axis in figure.axes:
        (bars,) = [c for c in axis.containers if isinstance(c, BarContainer)]
        assert sum(bar.get_height() for bar in bars.patches) == 200
    _saves(figure, tmp_path)

    primary = primary_analysis(matched, SMALL)
    rows = sensitivity_rows(matched, matched, SMALL)
    forest = plot_sensitivity(primary, rows, contrast, without, SMALL, THEME)
    labels = [t.get_text() for t in forest.axes[0].get_yticklabels()]
    assert len(labels) == 1 + len(rows)
    _saves(forest, tmp_path)
    with_clusters = plot_sensitivity(
        primary, rows, contrast, without, SMALL, THEME, clustered=primary.median
    )
    labels = [t.get_text() for t in with_clusters.axes[0].get_yticklabels()]
    assert labels[1].startswith("Primary, states resampled")
    assert len(labels) == 2 + len(rows)


def test_mae_differences_draws_each_comparison(tmp_path: Path) -> None:
    table = pd.DataFrame(
        {
            "comparison": ["MAE(B0) \u2212 MAE(B1)", "MAE(B1) \u2212 MAE(M1)"],
            "difference (min)": [18.0, -0.1],
            "lower": [15.0, -0.2],
            "upper": [21.0, 0.0],
        }
    )
    figure = plot_mae_differences(table, THEME)
    labels = [t.get_text() for t in figure.axes[0].get_yticklabels()]
    assert labels == table["comparison"].tolist()
    low, high = figure.axes[0].get_xlim()
    assert low < -0.2 and high > 21.0  # every interval is inside the axis
    _saves(figure, tmp_path)


def test_persistence_quintile_lines_join_group_means(tmp_path: Path) -> None:
    before = np.arange(100.0, 200.0)
    frame = pd.DataFrame({"op18b_2019_min": before, "op18b_2025_min": before + 10})
    figure = plot_persistence(frame, 10.0, 1.0, THEME)
    right = figure.axes[1]
    starts = sorted(
        float(np.asarray(line.get_ydata())[0]) for line in right.get_lines()
    )
    # Quintiles of 100..199 have means 109.5, 129.5, ..., 189.5.
    assert starts == pytest.approx([109.5, 129.5, 149.5, 169.5, 189.5])
    _saves(figure, tmp_path)


def test_state_tiles_cover_every_state_in_the_data_once() -> None:
    from src.plots import STATE_TILES

    positions = list(STATE_TILES.values())
    assert len(positions) == len(set(positions))  # no two states share a tile
    states = set(
        pd.read_csv(CONFIG.processed_dir / "analysis.csv", usecols=["state"])["state"]
    )
    assert states <= set(STATE_TILES), states - set(STATE_TILES)


def test_state_tiles_refuse_unknown_codes() -> None:
    from src.plots import draw_state_tiles

    _figure, axis = plt.subplots()
    with pytest.raises(ValueError, match="GU"):
        draw_state_tiles(axis, {"GU"}, THEME)


def test_cv_folds_darken_exactly_each_folds_states(tmp_path: Path) -> None:
    from src.plots import plot_cv_folds

    states = pd.Series(["AZ", "AZ", "NM", "UT", "TX", "CA"])
    folds = np.array([0, 0, 0, 1, 1, 1], dtype=np.int64)
    figure = plot_cv_folds(states, folds, THEME)
    dark = THEME.tier_ramp[3]
    # Panels fill a three-column grid; unused panels are blank.
    used = [axis for axis in figure.axes if axis.patches]
    assert len(used) == 2
    for axis, expected in zip(used, [{"AZ", "NM"}, {"UT", "TX", "CA"}], strict=True):
        filled = {
            text.get_text()
            for patch, text in zip(axis.patches, axis.texts, strict=True)
            if mpl.colors.same_color(patch.get_facecolor(), dark)
        }
        assert filled == expected
    _saves(figure, tmp_path)


def test_calibration_draws_one_point_per_decile(tmp_path: Path) -> None:
    from src.plots import plot_calibration

    rng = np.random.default_rng(0)
    predicted = pd.DataFrame({"a": rng.uniform(100, 200, 500)})
    predicted["b"] = predicted["a"] + 1
    observed = predicted["a"].to_numpy() + rng.normal(0, 5, 500)
    figure = plot_calibration(predicted, observed, THEME, model_for_residuals="a")
    calibration_lines = [
        line for line in figure.axes[0].get_lines() if line.get_label() in {"a", "b"}
    ]
    assert [np.asarray(line.get_xdata()).size for line in calibration_lines] == [10, 10]
    # Each decile's mean prediction is close to its mean observed value here.
    line = calibration_lines[0]
    assert np.allclose(
        np.asarray(line.get_xdata()), np.asarray(line.get_ydata()), atol=3
    )
    _saves(figure, tmp_path)
