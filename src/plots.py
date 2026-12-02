"""Static figures for the report (matplotlib).

Every figure function takes data and a :class:`Theme`, draws one figure,
and returns the ``Figure``. The report saves it with :func:`save_figure`
and Quarto displays it. Results that are drawn come from the same result
objects the tables use, so a number is computed once and shown many times.

Colour choices follow a validated reference palette (checked with the
dataviz skill's validator: categorical blue/orange pass CVD and
normal-vision separation; the four-step blue ramp for the ordered volume
tiers passes the ordinal checks). Orange is below 3:1 contrast on white, so
anything drawn in orange also carries a text label. Identity is never
carried by colour alone: tiers are separate panels, and reference lines are
labelled directly.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from numpy.typing import NDArray

from src.config import AnalysisConfig
from src.describe import MINUS
from src.inference import ContrastResult, PrimaryResult, SensitivityRow, SubgroupResult
from src.predict import decile_calibration
from src.resample import BootstrapResult

TIMES = "\u00d7"  # multiplication sign for model equations
GEQ = "\u2265"


@dataclass(frozen=True)
class Theme:
    """Colours, sizes and typography shared by every static and animated figure."""

    surface: str = "#ffffff"
    ink: str = "#191919"
    ink_secondary: str = "#666666"
    grid: str = "#e7e7e7"
    baseline: str = "#c2c2c2"
    blue: str = "#257de0"
    """Categorical slot 1: the data."""
    orange: str = "#f47230"
    """Categorical slot 2: the estimate or highlight (always text-labelled)."""
    blue_light: str = "#cce3fd"
    """Sequential step 100: fills that should recede (bands, ranges)."""
    neutral_band: str = "#efefef"
    """Neutral fill for the 'negligible' band (no hue: it is not a series)."""
    tier_ramp: tuple[str, ...] = ("#84b9f3", "#338ced", "#1b64be", "#0e3d7e")
    """Ordinal ramp for low, medium, high, very high (light to dark)."""
    font_size: float = 10.0
    width_in: float = 7.5
    dpi: int = 150

    def rc_params(self) -> dict[Any, Any]:
        """Matplotlib settings implementing the theme.

        Typed ``dict[Any, Any]`` because matplotlib's stubs key ``rc_context``
        on a Literal of every rc name; the keys below are all valid names.
        """
        params: dict[Any, Any] = {
            "figure.facecolor": self.surface,
            "axes.facecolor": self.surface,
            "savefig.facecolor": self.surface,
            "axes.edgecolor": self.baseline,
            "axes.labelcolor": self.ink_secondary,
            "axes.titlecolor": self.ink,
            "axes.titlesize": self.font_size + 1,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.labelsize": self.font_size,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": self.grid,
            "grid.linewidth": 0.8,
            "xtick.color": self.ink_secondary,
            "ytick.color": self.ink_secondary,
            "xtick.labelsize": self.font_size - 1,
            "ytick.labelsize": self.font_size - 1,
            "font.size": self.font_size,
            "legend.frameon": False,
            "legend.fontsize": self.font_size - 1,
            "figure.dpi": self.dpi,
            "savefig.dpi": self.dpi,
            "savefig.bbox": "tight",
        }
        return params

    @contextmanager
    def activate(self) -> Iterator[None]:
        """Apply the theme inside a ``with`` block only (no global side effects)."""
        with mpl.rc_context(self.rc_params()):
            yield


def save_figure(figure: Figure, path: Path) -> Path:
    """Save ``figure`` as PNG and return the path.

    Saving usually happens after ``Theme.activate`` has exited, so the
    bounding-box setting is passed explicitly here instead of relying on
    rc settings; the resolution comes from the figure, which was created
    inside the theme.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, bbox_inches="tight", pad_inches=0.12, dpi="figure")
    return path


def signed(value: float, decimals: int = 0) -> str:
    """Format a number with an explicit sign and a typographic minus."""
    return f"{value:+.{decimals}f}".replace("-", MINUS)


def _label_vline(
    axis: Axes,
    x: float,
    text: str,
    line_color: str,
    theme: Theme,
    *,
    y: float = 0.97,
) -> None:
    """Draw a vertical reference line with a direct label near the top.

    The label is set in the theme's ink, not the line colour: text wears
    text colours (and orange text would fail contrast on white).
    """
    axis.axvline(x, color=line_color, linewidth=1.8, zorder=3)
    axis.annotate(
        text,
        xy=(x, y),
        xycoords=("data", "axes fraction"),
        xytext=(4, 0),
        textcoords="offset points",
        ha="left",
        va="top",
        color=theme.ink,
        fontsize=9,
        fontweight="bold",
        # Keeps grid and reference lines from running through the label.
        bbox={"facecolor": theme.surface, "edgecolor": "none", "pad": 1.0},
        zorder=6,
    )


# ---------------------------------------------------------------------------
# Process figures
# ---------------------------------------------------------------------------


def plot_attrition_funnel(steps: Sequence[tuple[str, int]], theme: Theme) -> Figure:
    """Draw process figure P2: hospitals remaining at each selection step.

    Parameters
    ----------
    steps
        Ordered ``(label, count)`` pairs, from the widest set to the matched pairs.
    """
    labels = [label for label, _ in steps]
    counts = np.array([count for _, count in steps], dtype=float)
    with theme.activate():
        figure, axis = plt.subplots(figsize=(theme.width_in, 0.55 * len(steps) + 0.9))
        y = np.arange(len(steps))[::-1]
        axis.barh(y, counts, height=0.62, color=theme.blue, zorder=2)
        for step, (yi, count) in enumerate(zip(y, counts, strict=True)):
            # The first bar is the base, so only later bars carry a share.
            share = "" if step == 0 else f"  ({count / counts[0]:.1%})"
            axis.text(
                count + counts[0] * 0.01,
                yi,
                f"{count:,.0f}{share}",
                va="center",
                color=theme.ink,
                fontsize=9,
            )
        axis.set_yticks(y, labels)
        axis.set_xlim(0, counts[0] * 1.22)
        axis.set_xlabel("Hospitals")
        axis.xaxis.set_major_formatter(mpl.ticker.StrMethodFormatter("{x:,.0f}"))
        axis.grid(axis="y", visible=False)
        axis.tick_params(axis="y", length=0)
        axis.set_title("From every listed hospital to matched pairs")
    return figure


# Made-up values for the estimand schematic (P3). End labels are at least
# 10 minutes apart so they do not overlap, and median(d) = +20 while the
# change in the two years' medians is +5.
SCHEMATIC_BEFORE_MIN = np.array([90, 115, 140, 165, 190, 215, 240], dtype=float)
SCHEMATIC_CHANGE_MIN = np.array([60, 45, -10, 5, 30, 20, 15], dtype=float)


def plot_estimand_schematic(theme: Theme) -> Figure:
    """Draw process figure P3: what d_i and median(d) mean, on made-up values.

    Seven made-up hospitals are drawn as 2019-to-2025 slopes; each slope's
    change d_i is labelled, and the median of the d_i is marked next to the
    change in the two years' medians. The values are chosen so those two
    differ, which is the point of the figure. Illustrative values also keep
    the schematic about the definition, with no risk of identifying a real
    hospital.
    """
    before, change = SCHEMATIC_BEFORE_MIN, SCHEMATIC_CHANGE_MIN
    after = before + change
    median_change = float(np.median(change))
    change_in_medians = float(np.median(after) - np.median(before))
    with theme.activate():
        figure, (left, right) = plt.subplots(
            1, 2, figsize=(theme.width_in, 3.2), width_ratios=[1.3, 1]
        )
        for b, a, d in zip(before, after, change, strict=True):
            left.plot(
                [0, 1],
                [b, a],
                color=theme.blue,
                linewidth=1.6,
                marker="o",
                markersize=4,
            )
            left.annotate(
                signed(d),
                xy=(1, a),
                xytext=(6, 0),
                textcoords="offset points",
                va="center",
                fontsize=8,
                color=theme.ink_secondary,
            )
        left.set_xticks([0, 1], ["2019", "2025"])
        left.set_xlim(-0.15, 1.3)
        left.set_ylabel("OP-18b (minutes)")
        left.set_title(f"Each hospital: $d_i$ = 2025 {MINUS} 2019")
        left.grid(axis="x", visible=False)

        right.hlines(
            np.arange(len(change)),
            0,
            np.sort(change),
            color=theme.blue_light,
            linewidth=6,
        )
        right.plot(
            np.sort(change), np.arange(len(change)), "o", color=theme.blue, markersize=5
        )
        right.axvline(0, color=theme.baseline, linewidth=1)
        # Low on the panel, where the short bars leave room right of the line.
        _label_vline(
            right,
            median_change,
            f"median d = {signed(median_change)}",
            theme.orange,
            theme,
            y=0.36,
        )
        right.axvline(
            change_in_medians,
            color=theme.ink_secondary,
            linewidth=1,
            linestyle=(0, (4, 3)),
        )
        # The label sits in the empty lower-right corner, with a leader to
        # its line, so it cannot run into the median label or line.
        right.annotate(
            f"change in medians = {signed(change_in_medians)}",
            xy=(change_in_medians, 0.08),
            xycoords=("data", "axes fraction"),
            xytext=(0.98, 0.08),
            textcoords="axes fraction",
            ha="right",
            va="center",
            fontsize=8,
            color=theme.ink_secondary,
            arrowprops={
                "arrowstyle": "-",
                "color": theme.ink_secondary,
                "linewidth": 0.8,
                "shrinkA": 2,
                "shrinkB": 0,
            },
        )
        right.set_yticks([])
        right.set_xlabel("$d_i$ (minutes), sorted")
        right.set_title("The estimand: median of the $d_i$")
        right.grid(axis="y", visible=False)
        figure.tight_layout()
    return figure


# ---------------------------------------------------------------------------
# Result figures
# ---------------------------------------------------------------------------


def _threshold_bands(axis: Axes, config: AnalysisConfig, theme: Theme) -> None:
    """Shade the negligible band and draw the operational-benchmark lines."""
    neg, op = config.negligible_threshold_min, config.operational_threshold_min
    axis.axvspan(-neg, neg, color=theme.neutral_band, zorder=0, linewidth=0)
    for x in (-op, op):
        axis.axvline(
            x, color=theme.ink_secondary, linewidth=0.9, linestyle=(0, (4, 3)), zorder=1
        )


def plot_change_histogram(
    change_min: pd.Series, config: AnalysisConfig, theme: Theme
) -> Figure:
    """Draw result R1 (exploratory plot 1): the distribution of the d_i.

    Bins are 5 minutes wide, starting on a multiple of 5 so that zero is a
    bin edge. The few changes beyond the plotted range are counted in a
    note instead of stretching the axis.
    """
    values = change_min.dropna().to_numpy(dtype=float)
    low, high = np.percentile(values, [0.5, 99.5])
    low, high = 5 * np.floor(low / 5), 5 * np.ceil(high / 5)
    shown = values[(values >= low) & (values <= high)]
    n_outside = len(values) - len(shown)
    median_change = float(np.median(values))
    with theme.activate():
        figure, axis = plt.subplots(figsize=(theme.width_in, 3.6))
        _threshold_bands(axis, config, theme)
        axis.hist(
            shown,
            bins=np.arange(low, high + 5, 5).tolist(),
            color=theme.blue,
            edgecolor=theme.surface,
            linewidth=0.8,
            zorder=2,
        )
        axis.axvline(0, color=theme.ink, linewidth=1, zorder=3)
        _label_vline(
            axis,
            median_change,
            f"median {signed(median_change, 1)} min",
            theme.orange,
            theme,
        )
        neg, op = config.negligible_threshold_min, config.operational_threshold_min
        # Short labels just above the plotting area (they cannot collide with
        # bars or with the median label); the subtitle explains them.
        for x, text in ((-op, f"{MINUS}{op:g}"), (0.0, f"±{neg:g}"), (op, f"+{op:g}")):
            axis.annotate(
                text,
                xy=(x, 1.0),
                xycoords=("data", "axes fraction"),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
                color=theme.ink_secondary,
            )
        axis.text(
            0,
            1.08,
            f"Grey band: ±{neg:g} min (negligible). Dashed lines: ±{op:g} min "
            "(operational benchmark). Black line: no change."
            + (
                f"\nThe +{op:g} line lies under the median line."
                if abs(median_change - op) < 0.5
                else ""
            ),
            transform=axis.transAxes,
            va="bottom",
            fontsize=8.5,
            color=theme.ink_secondary,
        )
        axis.set_xlabel(f"Change in OP-18b, 2025 {MINUS} 2019 (minutes)")
        axis.set_ylabel("Hospitals")
        axis.set_title(
            f"Change in treated-and-released ED time, {len(values):,} hospitals",
            pad=46,  # room for the subtitle and threshold labels above the plot
        )
        if n_outside:
            axis.text(
                1,
                -0.24,
                f"{n_outside} hospitals outside "
                f"{signed(low)} to {signed(high)} min not shown",
                transform=axis.transAxes,
                ha="right",
                fontsize=8,
                color=theme.ink_secondary,
            )
    return figure


def plot_paired_scatter(
    matched: pd.DataFrame, config: AnalysisConfig, theme: Theme
) -> Figure:
    """Draw result R2 (exploratory plot 2): 2019 vs 2025, one panel per tier.

    Points above the dashed 45-degree line got slower. Panels separate the
    tiers, so identity never depends on colour. Axes are
    shared and clipped at the 99.5th percentile; the clipped count is noted.
    """
    tiers = list(config.tier_levels)
    upper = float(
        np.nanpercentile(
            matched[["op18b_2019_min", "op18b_2025_min"]].to_numpy(dtype=float), 99.5
        )
    )
    upper = 50 * np.ceil(upper / 50)
    lower = 50 * np.floor(
        float(np.nanmin(matched[["op18b_2019_min", "op18b_2025_min"]].to_numpy())) / 50
    )
    with theme.activate():
        figure, axes = plt.subplots(
            1, len(tiers), figsize=(theme.width_in, 2.6), sharex=True, sharey=True
        )
        n_clipped = 0
        # One colour for every panel: the panels already identify the tier,
        # so a tier colour would add a second, redundant encoding.
        for axis, tier in zip(axes, tiers, strict=True):
            subset = matched.loc[matched["tier_2018"].eq(tier)]
            x = subset["op18b_2019_min"].to_numpy(dtype=float)
            y = subset["op18b_2025_min"].to_numpy(dtype=float)
            inside = (x <= upper) & (y <= upper)
            n_clipped += int((~inside).sum())
            axis.scatter(
                x[inside],
                y[inside],
                s=4,
                color=theme.blue,
                alpha=0.3,  # dense in the low tier; lighter points show the overlap
                linewidths=0,
                zorder=2,
            )
            axis.plot(
                [lower, upper],
                [lower, upper],
                color=theme.ink_secondary,
                linewidth=1,
                linestyle=(0, (4, 3)),
                zorder=3,
            )
            axis.set_title(f"{tier} (n={len(subset):,})", fontsize=theme.font_size - 1)
            axis.set_xlim(lower, upper)
            axis.set_ylim(lower, upper)
            axis.set_aspect("equal")
            axis.xaxis.set_major_locator(mpl.ticker.MultipleLocator(100))
            axis.yaxis.set_major_locator(mpl.ticker.MultipleLocator(100))
        axes[0].set_ylabel("2025 (minutes)")
        figure.supxlabel(
            "2019 OP-18b (minutes)", fontsize=theme.font_size, color=theme.ink_secondary
        )
        figure.suptitle(
            "Each dot is a hospital; above the dashed line = slower in 2025",
            x=0.01,
            ha="left",
            fontsize=theme.font_size + 1,
            fontweight="bold",
        )
        figure.tight_layout()
        n_no_tier = int((~matched["tier_2018"].isin(tiers)).sum())
        notes = []
        if n_clipped:
            notes.append(f"{n_clipped} beyond {upper:.0f} min")
        if n_no_tier:
            notes.append(f"{n_no_tier} without a 2018 volume tier")
        if notes:
            figure.text(
                0.99,
                -0.03,
                "Not shown: " + "; ".join(notes) + ".",
                ha="right",
                fontsize=8,
                color=theme.ink_secondary,
            )
    return figure


def interval_text(estimate: float, interval: tuple[float, float]) -> str:
    """Format an estimate and interval in minutes, e.g. '+15.0 (+14.0 to +16.0)'."""
    lower, upper = interval
    return f"{signed(estimate, 1)} ({signed(lower, 1)} to {signed(upper, 1)})"


def _band_labels(axis: Axes, config: AnalysisConfig, theme: Theme) -> None:
    """Short labels for the threshold band and lines, just above the axes."""
    neg, op = config.negligible_threshold_min, config.operational_threshold_min
    low, high = axis.get_xlim()
    for x, text in ((-op, f"{MINUS}{op:g}"), (0.0, f"±{neg:g}"), (op, f"+{op:g}")):
        if low <= x <= high:
            axis.annotate(
                text,
                xy=(x, 1.0),
                xycoords=("data", "axes fraction"),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
                color=theme.ink_secondary,
            )


def _dot_interval_rows(
    axis: Axes,
    labels: Sequence[str],
    estimates: Sequence[float],
    intervals: Sequence[tuple[float, float]],
    theme: Theme,
    *,
    highlight_first: bool,
) -> None:
    """Draw one dot-and-interval row per estimate, top to bottom, with value text."""
    y = np.arange(len(labels))[::-1]
    for row, (yi, estimate, interval) in enumerate(
        zip(y, estimates, intervals, strict=True)
    ):
        color = theme.ink if (highlight_first and row == 0) else theme.blue
        axis.plot(interval, [yi, yi], color=color, linewidth=2.2, zorder=3)
        axis.plot(
            estimate,
            yi,
            "o",
            color=color,
            markersize=7,
            markeredgewidth=0,
            zorder=4,
        )
        axis.annotate(
            interval_text(estimate, interval),
            xy=(interval[1], yi),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
            fontsize=8.5,
            color=theme.ink,
            # A surface-coloured box keeps reference lines from crossing the text.
            bbox={"facecolor": theme.surface, "edgecolor": "none", "pad": 1.0},
            zorder=5,
        )
    axis.set_yticks(y, labels)
    axis.tick_params(axis="y", length=0)
    axis.grid(axis="y", visible=False)
    axis.set_ylim(-0.6, len(labels) - 0.4)


def plot_change_by_tier(
    subgroups: Sequence[SubgroupResult],
    config: AnalysisConfig,
    theme: Theme,
    *,
    title: str = "Median change in treated-and-released ED time",
) -> Figure:
    """Draw result R3 (communication figure): median change with 95% intervals.

    One row for all matched hospitals, then one per 2018 volume tier, set
    against the negligible band and the operational benchmark. ``title``
    should state the finding; the report builds it from the results.
    """
    labels = [f"{g.label} (n={g.result.n:,})" for g in subgroups]
    estimates = [g.result.median.estimate for g in subgroups]
    intervals = [g.result.median.interval for g in subgroups]
    upper = max(hi for _, hi in intervals)
    with theme.activate():
        figure, axis = plt.subplots(figsize=(theme.width_in, 0.5 * len(labels) + 1.6))
        _threshold_bands(axis, config, theme)
        _dot_interval_rows(
            axis, labels, estimates, intervals, theme, highlight_first=True
        )
        axis.axvline(0, color=theme.baseline, linewidth=1, zorder=1)
        lowest = min(lo for lo, _ in intervals)
        axis.set_xlim(min(-config.negligible_threshold_min, lowest) - 2, upper + 14)
        _band_labels(axis, config, theme)
        axis.set_xlabel(f"Median change in OP-18b, 2025 {MINUS} 2019 (minutes)")
        axis.text(
            0,
            1.07,
            "Dots: median change. Bars: 95% bootstrap interval.\nGrey band: "
            f"±{config.negligible_threshold_min:g} min (negligible). Dashed line: "
            f"+{config.operational_threshold_min:g} min (operational benchmark).",
            transform=axis.transAxes,
            va="bottom",
            fontsize=8.5,
            color=theme.ink_secondary,
        )
        axis.set_title(title, pad=46)
        n_no_tier = subgroups[0].result.n - sum(g.result.n for g in subgroups[1:])
        if n_no_tier:
            axis.text(
                1,
                -0.2 * 5 / len(labels),
                f"{n_no_tier} hospitals without a 2018 tier are in the top row only",
                transform=axis.transAxes,
                ha="right",
                fontsize=8,
                color=theme.ink_secondary,
            )
    return figure


def plot_bootstrap_distribution(primary: PrimaryResult, theme: Theme) -> Figure:
    """Draw result R4: bootstrap distributions of median(d) and mean(d).

    The median of whole-minute changes can only take half-minute values, so
    its panel uses 0.5-minute bins centred on the lattice; the mean is
    continuous and uses 0.1-minute bins. Both panels share the x-axis, so
    the gap between median and mean (right skew in d) is visible.
    """
    panels = (
        (primary.median, 0.5, "median(d)", True),
        (primary.mean, 0.1, "mean(d)", False),
    )
    lows = [r.replicates.min() for r, _, _, _ in panels]
    highs = [r.replicates.max() for r, _, _, _ in panels]
    with theme.activate():
        figure, axes = plt.subplots(
            2, 1, figsize=(theme.width_in, 4.6), sharex=True, height_ratios=[1, 1]
        )
        for axis, (result, width, title, on_lattice) in zip(axes, panels, strict=True):
            start = np.floor(min(lows) / width) * width - width / 2
            edges = np.arange(start, max(highs) + width, width)
            axis.hist(
                result.replicates,
                bins=edges.tolist(),
                color=theme.blue,
                edgecolor=theme.surface,
                linewidth=0.6,
                zorder=2,
            )
            for x in result.interval:
                axis.axvline(
                    x, color=theme.ink_secondary, linewidth=1, linestyle=(0, (4, 3))
                )
            _label_vline(
                axis,
                result.estimate,
                f"estimate {signed(result.estimate, 1)}",
                theme.orange,
                theme,
            )
            mc = result.monte_carlo
            if on_lattice and mc.lower_matches == mc.upper_matches:
                endpoint_note = (
                    f"both endpoints match the full run in {mc.lower_matches} "
                    f"of {mc.n_batches} batches"
                )
            elif on_lattice:
                endpoint_note = (
                    f"endpoints match the full run in {mc.lower_matches} (lower) "
                    f"and {mc.upper_matches} (upper) of {mc.n_batches} batches"
                )
            else:
                lower_mcse, upper_mcse = mc.endpoint_mcse
                endpoint_note = (
                    f"endpoint Monte Carlo SEs {lower_mcse:.2f} and {upper_mcse:.2f}"
                )
            # Summary above the axes on the right, clear of bars and labels.
            axis.text(
                1.0,
                1.03,
                f"95% interval {signed(result.interval[0], 1)} to "
                f"{signed(result.interval[1], 1)} (dashed); SE {result.se:.2f}\n"
                f"Monte Carlo SE of SE {mc.se_mcse:.3f}; {endpoint_note}",
                transform=axis.transAxes,
                ha="right",
                va="bottom",
                fontsize=8,
                color=theme.ink_secondary,
            )
            axis.set_title(title, fontsize=theme.font_size)
            axis.set_ylim(0, axis.get_ylim()[1] * 1.2)  # headroom for the label
            axis.set_ylabel("Resamples")
            axis.yaxis.set_major_formatter(mpl.ticker.StrMethodFormatter("{x:,.0f}"))
        axes[1].set_xlabel(
            f"Bootstrap estimate (minutes), "
            f"{len(primary.median.replicates):,} resamples"
        )
        figure.tight_layout()
    return figure


def plot_permutation_and_bootstrap(contrast: ContrastResult, theme: Theme) -> Figure:
    """Draw result R5: the permutation null and the bootstrap of T, one above the other.

    The null distribution is centred at zero because shuffling labels makes
    the tiers exchangeable; the bootstrap distribution is centred near the
    observed T because it resamples each tier as it is. Bins are 0.5
    minutes wide, matching the lattice of a difference of two medians.
    """
    test, boot = contrast.test, contrast.interval
    values = np.concatenate([test.replicates, boot.replicates])
    edges = np.arange(np.floor(values.min()) - 0.25, values.max() + 0.75, 0.5)
    with theme.activate():
        figure, (top, bottom) = plt.subplots(
            2, 1, figsize=(theme.width_in, 4.4), sharex=True
        )
        top.hist(
            test.replicates,
            bins=edges.tolist(),
            color=theme.blue,
            edgecolor=theme.surface,
            linewidth=0.4,
        )
        _label_vline(
            top,
            test.observed,
            f"observed T = {signed(test.observed, 1)}",
            theme.orange,
            theme,
        )
        # Two-sided: values beyond either line count as extreme.
        top.axvline(
            -test.observed,
            color=theme.orange,
            linewidth=1,
            linestyle=(0, (4, 3)),
        )
        top.annotate(
            f"{signed(-test.observed, 1)} (two-sided)",
            xy=(-test.observed, 0.97),
            xycoords=("data", "axes fraction"),
            xytext=(4, 0),
            textcoords="offset points",
            va="top",
            fontsize=8,
            color=theme.ink_secondary,
        )
        p_text = "p < 0.0001" if test.p_value < 1e-4 else f"p = {test.p_value:.4f}"
        # Between the null and the observed line, where there are no bars.
        top.text(
            float(np.abs(test.replicates).max()) + 1.0,
            0.7 * top.get_ylim()[1],
            f"Labels shuffled {len(test.replicates):,} times;\n"
            f"{test.n_extreme:,} with |T*| {GEQ} {abs(test.observed):.1f};\n{p_text}",
            ha="left",
            va="top",
            bbox={"facecolor": theme.surface, "edgecolor": "none", "pad": 1.0},
            fontsize=8,
            color=theme.ink_secondary,
        )
        top.set_title(
            "If tier made no difference (permutation null)", fontsize=theme.font_size
        )
        bottom.hist(
            boot.replicates,
            bins=edges.tolist(),
            color=theme.blue,
            edgecolor=theme.surface,
            linewidth=0.4,
        )
        for x in boot.interval:
            bottom.axvline(
                x, color=theme.ink_secondary, linewidth=1, linestyle=(0, (4, 3))
            )
        _label_vline(
            bottom,
            boot.estimate,
            f"T = {signed(boot.estimate, 1)}",
            theme.orange,
            theme,
        )
        bottom.text(
            0.01,
            0.95,
            f"Resampled within each tier\n95% interval {signed(boot.interval[0], 1)} "
            f"to {signed(boot.interval[1], 1)} (dashed)",
            transform=bottom.transAxes,
            va="top",
            fontsize=8,
            color=theme.ink_secondary,
        )
        bottom.set_title(
            "How precisely T is estimated (bootstrap)", fontsize=theme.font_size
        )
        bottom.set_xlabel(
            f"T = median change, very high {MINUS} low volume tier (minutes)"
        )
        for axis in (top, bottom):
            axis.set_ylim(0, axis.get_ylim()[1] * 1.2)  # headroom for the labels
            axis.set_ylabel("Resamples")
            axis.yaxis.set_major_formatter(mpl.ticker.StrMethodFormatter("{x:,.0f}"))
            axis.axvline(0, color=theme.baseline, linewidth=1, zorder=1)
        figure.tight_layout()
    return figure


def plot_sensitivity(
    primary: PrimaryResult,
    rows: Sequence[SensitivityRow],
    contrast: ContrastResult,
    contrast_without_cah: ContrastResult,
    config: AnalysisConfig,
    theme: Theme,
    *,
    clustered: BootstrapResult | None = None,
) -> Figure:
    """Draw result R6: sensitivity rows beside the primary estimates.

    Top: median change for the primary analysis, the state-clustered
    interval (if given) and rows B to D, against the threshold bands (rows
    B cover one year, the others six). Bottom: the tier contrast T and
    row A.
    """
    # Short row labels; the note under the figure explains each row.
    lead = primary.lead
    lead_note = "" if primary.median_leads else " (mean)"
    top = [(f"Primary, n={primary.n:,}{lead_note}", lead.estimate, lead.interval)]
    if clustered is not None:
        top.append(
            (
                f"Primary, states resampled, n={primary.n:,}",
                clustered.estimate,
                clustered.interval,
            )
        )
    for row in rows:
        span = ", 1-year change" if row.years == 1 else ""
        result = row.result.lead
        top.append(
            (f"{row.row}, n={row.result.n:,}{span}", result.estimate, result.interval)
        )
    top_labels = [label for label, _, _ in top]
    top_intervals = [interval for _, _, interval in top]
    right = [
        (f"T, n={contrast.n_high:,} vs {contrast.n_low:,}", contrast),
        (
            f"A, n={contrast_without_cah.n_high:,} vs {contrast_without_cah.n_low:,}",
            contrast_without_cah,
        ),
    ]
    with theme.activate():
        figure, (axis_top, axis_bottom) = plt.subplots(
            2,
            1,
            figsize=(theme.width_in, 0.5 * (len(top_labels) + len(right)) + 2.4),
            height_ratios=[len(top_labels), len(right)],
        )
        _threshold_bands(axis_top, config, theme)
        _dot_interval_rows(
            axis_top,
            top_labels,
            [estimate for _, estimate, _ in top],
            top_intervals,
            theme,
            highlight_first=True,
        )
        axis_top.axvline(0, color=theme.baseline, linewidth=1, zorder=1)
        upper = max(hi for _, hi in top_intervals)
        lowest = min(lo for lo, _ in top_intervals)
        axis_top.set_xlim(min(-config.negligible_threshold_min, lowest) - 2, upper + 14)
        _band_labels(axis_top, config, theme)
        axis_top.set_xlabel("Change in OP-18b (minutes)")
        axis_top.set_title("Change estimate under each sensitivity row", pad=22)

        _dot_interval_rows(
            axis_bottom,
            [label for label, _ in right],
            [c.interval.estimate for _, c in right],
            [c.interval.interval for _, c in right],
            theme,
            highlight_first=True,
        )
        axis_bottom.axvline(0, color=theme.baseline, linewidth=1, zorder=1)
        upper_t = max(c.interval.interval[1] for _, c in right)
        lowest_t = min(c.interval.interval[0] for _, c in right)
        axis_bottom.set_xlim(min(0, lowest_t) - 2, upper_t + 14)
        axis_bottom.set_xlabel(
            f"T = median change, very high {MINUS} low tier (minutes)"
        )
        axis_bottom.set_title("Tier contrast", fontsize=theme.font_size)
        figure.tight_layout()
        figure.text(
            0.01,
            -0.02,
            "B: 2018 to 2019. C: no shortened collection period. D: at least 100 "
            "charts in both years. Primary, states resampled: whole "
            "states drawn instead of hospitals.\n"
            "T: very-high vs low volume tier. A: T without critical access hospitals.",
            ha="left",
            va="top",
            fontsize=8,
            color=theme.ink_secondary,
        )
    return figure


def plot_mae_differences(differences: pd.DataFrame, theme: Theme) -> Figure:
    """Draw result R7: paired MAE differences between models with 95% intervals.

    ``differences`` has columns ``comparison``, ``difference (min)``,
    ``lower`` and ``upper`` (from ``predict.state_bootstrap_mae_differences``).
    A positive difference means the second model in the label has the
    smaller error.
    """
    labels = differences["comparison"].tolist()
    estimates = differences["difference (min)"].tolist()
    intervals = list(
        zip(differences["lower"].tolist(), differences["upper"].tolist(), strict=True)
    )
    with theme.activate():
        figure, axis = plt.subplots(figsize=(theme.width_in, 0.55 * len(labels) + 1.5))
        _dot_interval_rows(
            axis, labels, estimates, intervals, theme, highlight_first=False
        )
        axis.axvline(0, color=theme.ink_secondary, linewidth=1, zorder=1)
        low = min(lo for lo, _ in intervals)
        high = max(hi for _, hi in intervals)
        span = max(high, 0) - min(low, 0)
        axis.set_xlim(min(low, 0) - 0.15 * span, max(high, 0) + 0.6 * span)
        axis.set_xlabel(
            "Difference in out-of-fold mean absolute error (minutes); "
            "positive = second model better"
        )
        axis.set_title("Does a model beat the simpler one before it?", pad=8)
    return figure


def plot_persistence(
    frame: pd.DataFrame,
    intercept: float,
    slope: float,
    theme: Theme,
    *,
    n_groups: int = 5,
) -> Figure:
    """Draw result R8: persistence, and each 2019 quintile's pull toward the middle.

    Left: 2025 against 2019 for every hospital, with the fitted M1 line and
    the 45-degree line. Right: hospitals grouped by 2019 quintile; each line
    joins the group's mean in 2019 to its mean in 2025. Lines that converge
    show regression toward the middle; parallel lines would show none.
    """
    x = frame["op18b_2019_min"].to_numpy(dtype=np.float64)
    y = frame["op18b_2025_min"].to_numpy(dtype=np.float64)
    upper = float(np.percentile(np.concatenate([x, y]), 99.5))
    upper = 50 * np.ceil(upper / 50)
    lower = 50 * np.floor(min(x.min(), y.min()) / 50)
    quintile = pd.qcut(x, n_groups, labels=False)
    means = (
        pd.DataFrame({"q": quintile, "x": x, "y": y}).groupby("q")[["x", "y"]].mean()
    )
    with theme.activate():
        figure, (left, right) = plt.subplots(
            1, 2, figsize=(theme.width_in, 3.6), width_ratios=[1.15, 1]
        )
        inside = (x <= upper) & (y <= upper)
        left.scatter(
            x[inside], y[inside], s=4, color=theme.blue, alpha=0.35, linewidths=0
        )
        line_x = np.array([lower, upper])
        left.plot(
            line_x,
            line_x,
            color=theme.ink_secondary,
            linewidth=1,
            linestyle=(0, (4, 3)),
        )
        left.plot(line_x, intercept + slope * line_x, color=theme.orange, linewidth=2)
        left.annotate(
            f"M1: 2025 = {intercept:.1f} + {slope:.2f} {TIMES} 2019",
            xy=(0.03, 0.95),
            xycoords="axes fraction",
            va="top",
            fontsize=8.5,
            color=theme.ink,
        )
        left.annotate(
            "dashed: no change",
            xy=(0.97, 0.05),
            xycoords="axes fraction",
            ha="right",
            fontsize=8,
            color=theme.ink_secondary,
        )
        left.set_xlim(lower, upper)
        left.set_ylim(lower, upper)
        left.set_aspect("equal")
        left.set_xlabel("2019 OP-18b (minutes)")
        left.set_ylabel("2025 OP-18b (minutes)")
        left.set_title("Persistence", fontsize=theme.font_size)
        if (~inside).any():
            # Below the x-axis label, clear of the points.
            left.annotate(
                f"{int((~inside).sum())} beyond {upper:.0f} min not shown",
                xy=(1.0, -0.3),
                xycoords="axes fraction",
                ha="right",
                fontsize=8,
                color=theme.ink_secondary,
            )

        for position, (_, row) in enumerate(means.iterrows(), start=1):
            right.plot(
                [0, 1],
                [row["x"], row["y"]],
                color=theme.blue,
                linewidth=1.8,
                marker="o",
                markersize=4,
            )
            right.annotate(
                f"Q{position}: {signed(row['y'] - row['x'], 1)}",
                xy=(1, row["y"]),
                xytext=(6, 0),
                textcoords="offset points",
                va="center",
                fontsize=8,
                color=theme.ink_secondary,
            )
        right.set_xticks([0, 1], ["2019", "2025"])
        right.set_xlim(-0.15, 1.45)
        right.set_ylabel("Mean OP-18b (minutes)")
        right.grid(axis="x", visible=False)
        right.set_title("By 2019 quintile: mean change", fontsize=theme.font_size)
        figure.tight_layout()
    return figure


# Tile-grid positions (row, column) for a state "map" in which every state is
# one equal square, so small states are as visible as large ones. Rows run
# top to bottom. Puerto Rico sits off the southeast corner.
STATE_TILES: dict[str, tuple[int, int]] = {
    "AK": (0, 0), "ME": (0, 11),
    "VT": (1, 10), "NH": (1, 11),
    "WA": (2, 1), "ID": (2, 2), "MT": (2, 3), "ND": (2, 4), "MN": (2, 5),
    "IL": (2, 6), "WI": (2, 7), "MI": (2, 8), "NY": (2, 9), "RI": (2, 10),
    "MA": (2, 11),
    "OR": (3, 1), "NV": (3, 2), "WY": (3, 3), "SD": (3, 4), "IA": (3, 5),
    "IN": (3, 6), "OH": (3, 7), "PA": (3, 8), "NJ": (3, 9), "CT": (3, 10),
    "CA": (4, 1), "UT": (4, 2), "CO": (4, 3), "NE": (4, 4), "MO": (4, 5),
    "KY": (4, 6), "WV": (4, 7), "VA": (4, 8), "MD": (4, 9), "DE": (4, 10),
    "AZ": (5, 2), "NM": (5, 3), "KS": (5, 4), "AR": (5, 5), "TN": (5, 6),
    "NC": (5, 7), "SC": (5, 8), "DC": (5, 9),
    "OK": (6, 4), "LA": (6, 5), "MS": (6, 6), "AL": (6, 7), "GA": (6, 8),
    "HI": (7, 0), "TX": (7, 4), "FL": (7, 9), "PR": (7, 11),
}  # fmt: skip


def draw_state_tiles(
    axis: Axes,
    highlighted: set[str],
    theme: Theme,
    *,
    present: set[str] | None = None,
    secondary: set[str] | None = None,
    label_size: float = 5.5,
) -> None:
    """Draw the state tile grid, filling ``highlighted`` states in dark blue.

    States in ``secondary`` (and not highlighted) are mid blue; other states
    in ``present`` are light blue; states not in ``present`` (no hospitals
    in the data) are left as outlines.

    Raises
    ------
    ValueError
        If any state code has no tile, so a state can never drop off the
        map without notice.
    """
    present = set(STATE_TILES) if present is None else present
    secondary = secondary or set()
    unknown = (highlighted | present | secondary) - set(STATE_TILES)
    if unknown:
        raise ValueError(f"no tile position for state codes: {sorted(unknown)}")
    for state, (row, column) in STATE_TILES.items():
        if state in highlighted:
            face, text = theme.tier_ramp[3], theme.surface
        elif state in secondary:
            face, text = theme.tier_ramp[1], theme.surface
        elif state in present:
            face, text = theme.tier_ramp[0], theme.ink
        else:
            face, text = theme.surface, theme.ink_secondary
        axis.add_patch(
            Rectangle(
                (column, -row),
                0.92,
                0.92,
                facecolor=face,
                edgecolor=theme.baseline,
                linewidth=0.4,
            )
        )
        axis.text(
            column + 0.46,
            -row + 0.46,
            state,
            ha="center",
            va="center",
            fontsize=label_size,
            color=text,
        )
    axis.set_xlim(-0.2, 12.1)
    axis.set_ylim(-7.2, 1.1)
    axis.set_aspect("equal")
    axis.set_axis_off()


def plot_cv_folds(states: pd.Series, folds: NDArray[np.int64], theme: Theme) -> Figure:
    """Draw process figure P5: which states each cross-validation fold holds out.

    One small tile map per fold; the fold's test states are dark, the
    training states light. Each panel's title gives the number of test
    hospitals, so the balance across folds is visible.
    """
    table = pd.DataFrame({"state": states.astype(str).to_numpy(), "fold": folds})
    present = set(table["state"])
    fold_ids = sorted(table["fold"].unique())
    n_columns = 3
    n_rows = -(-len(fold_ids) // n_columns)  # ceiling division
    with theme.activate():
        figure, axes = plt.subplots(
            n_rows,
            n_columns,
            figsize=(theme.width_in, 2.3 * n_rows),
            squeeze=False,
        )
        for axis in axes.flat[len(fold_ids) :]:
            axis.set_axis_off()  # unused panels in the last row
        for axis, fold in zip(axes.flat, fold_ids, strict=False):
            held_out = table.loc[table["fold"].eq(fold), "state"]
            draw_state_tiles(
                axis, set(held_out), theme, present=present, label_size=4.8
            )
            axis.set_title(
                f"Fold {fold + 1}\n{held_out.size:,} test hospitals",
                fontsize=theme.font_size - 1.5,
            )
        figure.tight_layout(w_pad=0.4)
    return figure


def plot_calibration(
    predicted: pd.DataFrame,
    observed: NDArray[np.float64],
    theme: Theme,
    *,
    model_for_residuals: str,
    n_bins: int = 10,
) -> Figure:
    """Draw result R9: calibration by decile, and residuals against fitted values.

    Left: hospitals binned by decile of each model's out-of-fold prediction;
    each point is a decile's mean prediction against its mean observed 2025
    value. Points on the 45-degree line mean the model is calibrated. Right:
    out-of-fold residuals (observed minus predicted) for one model, with the
    median and the 10th and 90th percentiles of each decile.
    """
    colors = [theme.blue, theme.orange]
    models = list(predicted.columns)
    if len(models) > len(colors):
        raise ValueError(f"at most {len(colors)} models can be drawn")
    with theme.activate():
        figure, (left, right) = plt.subplots(
            1, 2, figsize=(theme.width_in, 3.4), width_ratios=[1, 1.15]
        )
        lows, highs = [], []
        for model, color, marker in zip(models, colors, ("o", "s"), strict=False):
            means = decile_calibration(
                predicted[model].to_numpy(dtype=np.float64), observed, n_bins
            )
            left.plot(
                means["mean predicted"],
                means["mean observed"],
                marker=marker,
                markersize=5,
                linewidth=1.2,
                color=color,
                label=model,
            )
            values = means[["mean predicted", "mean observed"]]
            lows.append(float(values.min().min()))
            highs.append(float(values.max().max()))
        span = (min(lows) - 5, max(highs) + 5)
        left.plot(
            span, span, color=theme.ink_secondary, linewidth=1, linestyle=(0, (4, 3))
        )
        left.set_xlim(span)
        left.set_ylim(span)
        left.set_aspect("equal")
        for axis in (left.xaxis, left.yaxis):  # same tick step on both axes
            axis.set_major_locator(mpl.ticker.MultipleLocator(50))
        left.set_xlabel("Mean predicted 2025 (min)")
        left.set_ylabel("Mean observed 2025 (min)")
        left.set_title("Calibration by decile", fontsize=theme.font_size)
        left.legend(frameon=False, fontsize=8, loc="upper left")

        fitted = predicted[model_for_residuals].to_numpy(dtype=np.float64)
        residual = observed - fitted
        right.scatter(fitted, residual, s=3, color=theme.blue, alpha=0.25, linewidths=0)
        fitted_bins = pd.qcut(fitted, n_bins, labels=False, duplicates="drop")
        summary = (
            pd.DataFrame({"f": fitted, "r": residual, "b": fitted_bins})
            .groupby("b")
            .agg(
                f=("f", "median"),
                q10=("r", lambda r: r.quantile(0.1)),
                q50=("r", "median"),
                q90=("r", lambda r: r.quantile(0.9)),
            )
        )
        right.plot(summary["f"], summary["q50"], color=theme.ink, linewidth=1.6)
        for column in ("q10", "q90"):
            right.plot(
                summary["f"],
                summary[column],
                color=theme.ink,
                linewidth=1,
                linestyle=(0, (4, 3)),
            )
        right.axhline(0, color=theme.ink_secondary, linewidth=1)
        limit = float(np.percentile(np.abs(residual), 99.5))
        right.set_ylim(-limit, limit)
        n_hidden = int((np.abs(residual) > limit).sum())
        right.set_xlabel(f"Predicted 2025, {model_for_residuals} (min)")
        right.set_ylabel(f"Observed {MINUS} predicted (min)")
        right.set_title(
            "Residuals by decile of prediction",
            fontsize=theme.font_size,
        )
        if n_hidden:
            right.annotate(
                f"{n_hidden} beyond ±{limit:.0f} min not shown",
                xy=(1.0, -0.3),  # below the x-axis label, off the points
                xycoords="axes fraction",
                ha="right",
                fontsize=7.5,
                color=theme.ink_secondary,
            )
        figure.tight_layout()
    return figure
