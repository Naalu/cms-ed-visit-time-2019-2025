"""Figures for the plan-v2 extensions page, in the graded report's theme.

Kept apart from ``src.plots`` so the graded report's figure code does not
change. Each function returns a matplotlib Figure and computes nothing the
page's tables do not also show.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from src.config import AnalysisConfig
from src.plots import Theme

YEAR_TICKS = (2018, 2019, 2021, 2023, 2025)


def plot_trajectory(
    by_year: pd.DataFrame,
    all_reporters: pd.DataFrame,
    n_panel: int,
    config: AnalysisConfig,
    theme: Theme,
) -> Figure:
    """Draw E1: median OP-18b by year, and the median change from 2019.

    Left: the panel's median each year with its 95% interval, beside the
    median of every hospital reporting that year (no panel requirement).
    Right: the panel's median change from 2019 with its interval, against
    the negligible band. Both use a true time axis; 2020 has no full-year
    data.
    """
    years = by_year["year"].to_numpy()
    neg = config.negligible_threshold_min
    with theme.activate():
        figure, (left, right) = plt.subplots(1, 2, figsize=(theme.width_in, 3.4))
        left.plot(
            all_reporters.index,
            all_reporters["median (min)"],
            color=theme.ink_secondary,
            linestyle="--",
            linewidth=1.2,
            marker="o",
            markersize=5,
            markerfacecolor=theme.surface,
            label="Every reporting hospital",
            zorder=2,
        )
        left.errorbar(
            years,
            by_year["median (min)"],
            yerr=[
                by_year["median (min)"] - by_year["lower"],
                by_year["upper"] - by_year["median (min)"],
            ],
            color=theme.blue,
            linewidth=2,
            marker="o",
            markersize=6,
            capsize=3,
            label=f"Five-year panel, n={n_panel:,}",
            zorder=3,
        )
        left.set_ylabel("Median OP-18b (min)")
        left.set_title("Median visit time each year", fontsize=theme.font_size)
        left.legend(loc="upper left", frameon=False, fontsize=8)

        right.axhspan(-neg, neg, color=theme.neutral_band, zorder=0)
        right.axhline(0, color=theme.baseline, linewidth=1, zorder=1)
        change = by_year["change from 2019 (min)"].to_numpy()
        lower = by_year["change lower"].fillna(by_year["change from 2019 (min)"])
        upper = by_year["change upper"].fillna(by_year["change from 2019 (min)"])
        right.errorbar(
            years,
            change,
            yerr=[change - lower.to_numpy(), upper.to_numpy() - change],
            color=theme.blue,
            linewidth=2,
            marker="o",
            markersize=6,
            capsize=3,
            zorder=3,
        )
        right.annotate(
            f"±{neg:g} min",
            xy=(2018.1, neg),
            va="bottom",
            fontsize=8,
            color=theme.ink_secondary,
        )
        right.set_ylabel("Median change from 2019 (min)")
        right.set_title("Change from 2019, same hospitals", fontsize=theme.font_size)
        for axis in (left, right):
            axis.set_xticks(YEAR_TICKS)
            axis.set_xlim(2017.5, 2025.5)
            axis.axvspan(2019.6, 2020.4, color=theme.grid, alpha=0.6, zorder=0)
        right.annotate(
            "no full-year\n2020 data",
            xy=(2020.0, 0.04),
            xycoords=("data", "axes fraction"),
            ha="center",
            fontsize=7,
            color=theme.ink_secondary,
        )
        figure.tight_layout()
    return figure


def plot_balance(balance: pd.DataFrame, limit: float, theme: Theme) -> Figure:
    """Draw E2's balance check: |SMD| of each covariate before and after weighting."""
    labels = list(balance.index)
    rows = np.arange(len(labels))[::-1]
    with theme.activate():
        figure, axis = plt.subplots(figsize=(theme.width_in, 0.32 * len(labels) + 1.2))
        axis.axvline(limit, color=theme.ink_secondary, linestyle="--", linewidth=1)
        axis.annotate(
            f"limit {limit:g}",
            xy=(limit, 1.0),
            xycoords=("data", "axes fraction"),
            xytext=(3, 2),
            textcoords="offset points",
            fontsize=8,
            color=theme.ink_secondary,
        )
        before = balance["SMD before"].abs().to_numpy()
        after = balance["SMD after"].abs().to_numpy()
        for y, b, a in zip(rows, before, after, strict=True):
            axis.plot([a, b], [y, y], color=theme.grid, linewidth=2, zorder=1)
        axis.scatter(
            before,
            rows,
            s=40,
            facecolor=theme.surface,
            edgecolor=theme.ink_secondary,
            linewidth=1.2,
            label="Before weighting",
            zorder=2,
        )
        axis.scatter(
            after, rows, s=40, color=theme.blue, label="After weighting", zorder=3
        )
        axis.set_yticks(rows, labels)
        axis.set_xlim(0, max(limit, before.max(), after.max()) * 1.15)
        axis.set_xlabel(
            "|standardized mean difference|, matched set vs all 2019 reporters"
        )
        axis.legend(loc="upper center", frameon=False, fontsize=8)
        axis.grid(axis="y", visible=False)
        figure.tight_layout()
    return figure


def plot_coverage(
    summary: pd.DataFrame,
    level: float,
    theme: Theme,
    *,
    exact_sign_test: dict[str, float] | None = None,
) -> Figure:
    """Draw E3: coverage of each interval method with its exact 95% interval.

    ``exact_sign_test`` maps a population to the sign test's exact coverage
    (%); when given, it is marked on that population's sign-test row.
    """
    rows = summary.reset_index(drop=True)
    labels = [f"{r.method}\n{r.population}" for r in rows.itertuples()]
    y = np.arange(len(rows))[::-1]
    with theme.activate():
        figure, axis = plt.subplots(figsize=(theme.width_in, 0.55 * len(rows) + 1.2))
        axis.axvline(
            100 * level, color=theme.ink_secondary, linestyle="--", linewidth=1
        )
        axis.annotate(
            f"nominal {100 * level:g}%",
            xy=(100 * level, 1.0),
            xycoords=("data", "axes fraction"),
            xytext=(3, 2),
            textcoords="offset points",
            fontsize=8,
            color=theme.ink_secondary,
        )
        estimate = rows["coverage (%)"].to_numpy()
        axis.errorbar(
            estimate,
            y,
            xerr=[
                estimate - rows["coverage lower (%)"].to_numpy(),
                rows["coverage upper (%)"].to_numpy() - estimate,
            ],
            fmt="o",
            color=theme.blue,
            markersize=6,
            capsize=3,
        )
        if exact_sign_test:
            sign_rows = rows["method"].eq("sign test").to_numpy()
            axis.scatter(
                [
                    exact_sign_test[str(pop)]
                    for pop in rows.loc[sign_rows, "population"]
                ],
                y[sign_rows],
                marker="x",
                s=45,
                color=theme.orange,
                linewidths=1.6,
                label="exact sign-test coverage",
                zorder=4,
            )
            axis.legend(loc="lower right", frameon=False, fontsize=8)
        for yy, value in zip(y, estimate, strict=True):
            axis.annotate(
                f"{value:.1f}%",
                xy=(value, yy),
                xytext=(0, 7),
                textcoords="offset points",
                ha="center",
                fontsize=8,
                color=theme.ink,
            )
        axis.set_yticks(y, labels, fontsize=8)
        axis.set_xlabel(
            "Coverage of the population median (%), with exact 95% interval"
        )
        axis.grid(axis="y", visible=False)
        figure.tight_layout()
    return figure
