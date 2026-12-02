"""Tests for the plan-v2 extension figures: they show what the tables show."""

from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.collections import PathCollection

from src.config import AnalysisConfig
from src.extension_plots import plot_balance, plot_coverage, plot_trajectory
from src.plots import Theme

THEME = Theme()
CONFIG = AnalysisConfig()


def _labels_top_to_bottom(axis: Axes) -> list[str]:
    ticks = zip(axis.get_yticks(), axis.get_yticklabels(), strict=True)
    return [label.get_text() for _, label in sorted(ticks, key=lambda t: -t[0])]


def test_trajectory_uses_a_true_time_axis_and_labels_the_panel() -> None:
    years = [2018, 2019, 2021, 2023, 2025]
    by_year = pd.DataFrame(
        {
            "year": years,
            "median (min)": [136.0, 137.0, 153.0, 155.0, 154.0],
            "lower": [135.0, 136.0, 152.0, 154.0, 153.0],
            "upper": [137.0, 138.0, 154.0, 156.0, 155.0],
            "change from 2019 (min)": [-1.0, 0.0, 14.0, 17.0, 15.0],
            "change lower": [-2.0, np.nan, 13.0, 16.0, 14.0],
            "change upper": [-1.0, np.nan, 14.0, 18.0, 16.0],
        }
    )
    reporters = pd.DataFrame(
        {"hospitals": [10] * 5, "median (min)": [135.0, 136.0, 150.0, 152.0, 149.0]},
        index=years,
    )
    figure = plot_trajectory(by_year, reporters, 3_646, CONFIG, THEME)
    left, right = figure.axes
    assert list(left.get_xticks()) == years
    legend = left.get_legend()
    assert legend is not None
    labels = [text.get_text() for text in legend.get_texts()]
    assert labels == ["Every reporting hospital", "Five-year panel, n=3,646"]
    # The change series is plotted at the calendar years themselves.
    # (Error-bar caps are separate 5-point lines; the series has round markers.)
    (series,) = [line for line in right.get_lines() if line.get_marker() == "o"]
    xs, ys = (np.asarray(a, dtype=float) for a in series.get_data())
    assert dict(zip(xs, ys, strict=True)) == {
        2018.0: -1.0,
        2019.0: 0.0,
        2021.0: 14.0,
        2023.0: 17.0,
        2025.0: 15.0,
    }


def test_balance_plot_draws_one_before_and_one_after_point_per_covariate() -> None:
    balance = pd.DataFrame(
        {"SMD before": [0.2, -0.05], "SMD after": [0.01, 0.0]}, index=["a", "b"]
    )
    figure = plot_balance(balance, 0.1, THEME)
    (axis,) = figure.axes
    points = [c for c in axis.collections if isinstance(c, PathCollection)]
    assert [len(np.asarray(p.get_offsets())) for p in points] == [2, 2]
    before = np.sort(np.asarray(points[0].get_offsets())[:, 0])
    assert before.tolist() == [0.05, 0.2]  # absolute values
    # Rows read top to bottom in the table's order.
    assert _labels_top_to_bottom(axis) == ["a", "b"]


def test_coverage_plot_labels_each_method_and_population() -> None:
    summary = pd.DataFrame(
        {
            "population": ["P0", "P0"],
            "method": ["percentile bootstrap", "sign test"],
            "coverage (%)": [97.0, 99.0],
            "coverage lower (%)": [95.8, 98.2],
            "coverage upper (%)": [97.9, 99.5],
        }
    )
    figure = plot_coverage(summary, 0.95, THEME)
    (axis,) = figure.axes
    assert _labels_top_to_bottom(axis) == [
        "percentile bootstrap\nP0",
        "sign test\nP0",
    ]
    annotations = {t.get_text() for t in axis.texts}
    assert {"97.0%", "99.0%", "nominal 95%"} <= annotations


def test_coverage_plot_marks_the_exact_sign_test_value() -> None:
    summary = pd.DataFrame(
        {
            "population": ["P1", "P1"],
            "method": ["percentile bootstrap", "sign test"],
            "coverage (%)": [93.4, 93.5],
            "coverage lower (%)": [91.7, 91.8],
            "coverage upper (%)": [94.9, 94.9],
        }
    )
    figure = plot_coverage(summary, 0.95, THEME, exact_sign_test={"P1": 95.44})
    (axis,) = figure.axes
    marks = [c for c in axis.collections if isinstance(c, PathCollection)]
    (offsets,) = [np.asarray(m.get_offsets()) for m in marks]
    # One mark, at 95.44, on the sign-test row (the lower of the two rows).
    assert offsets.tolist() == [[95.44, 0.0]]
