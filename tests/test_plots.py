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
from src.plots import (
    Theme,
    plot_attrition_funnel,
    plot_change_histogram,
    plot_estimand_schematic,
    plot_paired_scatter,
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


def test_schematic_renders(tmp_path: Path) -> None:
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
    # 30 rows have no tier; at most 0.5% of points can be clipped.
    assert any("30 without a 2018 volume tier" in note for note in notes)
    assert plotted <= 4 * 30 and plotted >= 4 * 30 - 2
    _saves(figure, tmp_path)
