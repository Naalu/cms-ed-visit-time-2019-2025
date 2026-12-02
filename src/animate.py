"""Animated GIFs showing how the bootstrap, permutation test and cross-validation work.

The GIFs are teaching aids, built once and committed (entry point:
``uv run python -m src.animate``); the report embeds them but never builds
them, so a render stays fast and offline. Each animation draws from its own
named random stream (``resample.task_rng``), so building or changing an
animation cannot change any reported number. The draws shown are the
animation's own; the report's numbers come from the 10,000-resample runs.

Frames are drawn with matplotlib using the report's ``Theme`` and written
with Pillow as palette images (at most 64 colours) to keep files small.
Every GIF is saved with a static PNG of its last frame, for readers who
prefer no motion and for print.
"""

from __future__ import annotations

import io
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Colormap, ListedColormap
from matplotlib.figure import Figure
from numpy.typing import NDArray
from PIL import Image

from src.config import AnalysisConfig, DataSourceConfig
from src.describe import MINUS
from src.plots import Theme, draw_state_tiles, signed
from src.resample import task_rng

FloatArray = NDArray[np.float64]
WIDTH_IN, HEIGHT_IN, DPI = 7.2, 3.3, 100  # 720 x 330 pixels
MAX_COLOURS = 64


@dataclass(frozen=True)
class Schedule:
    """How many draws each frame adds: first one at a time, then in jumps."""

    single_frames: int = 24
    jump_sizes: tuple[int, ...] = (26, 50, 100, 200, 400, 600, 600)  # ends at 2,000

    def cumulative(self) -> list[int]:
        """Total draws shown after each frame."""
        totals = list(range(1, self.single_frames + 1))
        for jump in self.jump_sizes:
            totals.append(totals[-1] + jump)
        return totals


def _frame_to_image(figure: Figure) -> Image.Image:
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=DPI, facecolor=figure.get_facecolor())
    plt.close(figure)
    buffer.seek(0)
    return Image.open(buffer).convert("RGB")


def write_gif(
    frames: Sequence[Image.Image],
    path: Path,
    durations_ms: Sequence[int],
) -> tuple[Path, Path]:
    """Write a palette GIF and a PNG of its final frame; return both paths.

    All frames share one adaptive palette, so colours do not flicker. The
    palette is built from every frame side by side, because a colour can
    appear in some frames and not in the last one (A3's current fold).
    """
    if not frames or len({frame.size for frame in frames}) != 1:
        raise ValueError("frames must be non-empty and all the same size")
    path.parent.mkdir(parents=True, exist_ok=True)
    width, height = frames[0].size
    contact_sheet = Image.new("RGB", (width * len(frames), height))
    for position, frame in enumerate(frames):
        contact_sheet.paste(frame, (position * width, 0))
    palette_source = contact_sheet.quantize(
        colors=MAX_COLOURS, method=Image.Quantize.MEDIANCUT
    )
    paletted = [
        frame.quantize(palette=palette_source, dither=Image.Dither.NONE)
        for frame in frames
    ]
    paletted[0].save(
        path,
        save_all=True,
        append_images=paletted[1:],
        duration=list(durations_ms),
        loop=0,
        optimize=True,
        disposal=1,
    )
    still = path.with_suffix(".png")
    frames[-1].save(still, optimize=True)
    return path, still


def _durations(
    n_frames: int, *, first_ms: int = 260, last_ms: int = 4_000
) -> list[int]:
    durations = [first_ms] * n_frames
    durations[-1] = last_ms
    return durations


# ---------------------------------------------------------------------------
# A1: the bootstrap in motion
# ---------------------------------------------------------------------------


def waffle_shape(n: int) -> tuple[int, int]:
    """Rows and columns of the smallest square-ish grid that holds n cells."""
    columns = int(np.ceil(np.sqrt(n)))
    rows = int(np.ceil(n / columns))
    return rows, columns


def bootstrap_draw_counts(
    n: int, n_draws: int, rng: np.random.Generator
) -> Iterator[NDArray[np.int64]]:
    """Yield, for each bootstrap draw, how many times each unit was picked."""
    for _ in range(n_draws):
        picks = rng.integers(0, n, size=n)
        yield np.bincount(picks, minlength=n).astype(np.int64)


def _waffle(counts: NDArray[np.int64], shape: tuple[int, int]) -> NDArray[np.float64]:
    rows, columns = shape
    grid = np.full(rows * columns, np.nan)
    grid[: len(counts)] = np.minimum(counts, 3)
    return grid.reshape(rows, columns)


def _count_cmap(theme: Theme) -> Colormap:
    # 0 picks, 1, 2, 3 or more: a light-to-dark ramp, with 0 nearly blank.
    colours = ["#f3f3f3", theme.tier_ramp[0], theme.tier_ramp[2], theme.tier_ramp[3]]
    return ListedColormap(colours).with_extremes(bad=theme.surface)


def bootstrap_frames(
    change_sorted: FloatArray,
    theme: Theme,
    rng: np.random.Generator,
    schedule: Schedule,
) -> list[Image.Image]:
    """Frames for A1: hospitals as a waffle, shaded by times drawn; medians accumulate.

    ``change_sorted`` holds the change scores sorted ascending, so the waffle
    runs from the hospitals that got faster (top left) to those that got
    slower (bottom right).
    """
    n = len(change_sorted)
    shape = waffle_shape(n)
    cmap = _count_cmap(theme)
    totals = schedule.cumulative()
    medians: list[float] = []
    counts_iter = bootstrap_draw_counts(n, totals[-1], rng)
    observed = float(np.median(change_sorted))
    edges = np.arange(observed - 3.25, observed + 3.5, 0.5)
    frames = []
    last_counts = np.zeros(n, dtype=np.int64)
    for total in totals:
        while len(medians) < total:
            last_counts = next(counts_iter)
            # The median of the resample: each hospital's change repeated
            # as many times as it was drawn.
            medians.append(float(np.median(np.repeat(change_sorted, last_counts))))
        with theme.activate():
            figure, (left, right) = plt.subplots(
                1, 2, figsize=(WIDTH_IN, HEIGHT_IN), width_ratios=[1, 1.25]
            )
            left.imshow(_waffle(last_counts, shape), cmap=cmap, vmin=0, vmax=3,
                        interpolation="nearest")  # fmt: skip
            left.set_axis_off()
            blank = float(np.mean(last_counts == 0))
            left.set_title(
                f"Draw {total:,}: {blank:.0%} of hospitals not picked",
                fontsize=theme.font_size - 0.5,
            )
            left.text(
                0,
                -0.06,
                "Each square is a hospital, sorted by its change.\n"
                "Shade: picked 0, 1, 2, 3+ times in this draw.",
                transform=left.transAxes,
                va="top",
                fontsize=7.5,
                color=theme.ink_secondary,
            )
            right.hist(medians, bins=edges.tolist(), color=theme.blue,
                       edgecolor=theme.surface, linewidth=0.6)  # fmt: skip
            right.axvline(observed, color=theme.orange, linewidth=2)
            right.annotate(
                f"observed median {signed(observed, 1)}",
                xy=(observed, 0.97),
                xycoords=("data", "axes fraction"),
                xytext=(4, 0),
                textcoords="offset points",
                va="top",
                fontsize=8,
                fontweight="bold",
                color=theme.ink,
            )
            right.set_xlim(edges[0], edges[-1])
            # The y-axis grows with the tallest bar, so the first few draws
            # are visible instead of flat against a fixed final scale.
            tallest = np.histogram(medians, bins=edges)[0].max()
            right.set_ylim(0, max(5, 1.25 * tallest))
            right.set_xlabel("Median change in the resample (minutes)")
            right.set_ylabel("Draws")
            plural = "s" if len(medians) > 1 else ""
            right.set_title(
                f"Medians of {len(medians):,} resample{plural}",
                fontsize=theme.font_size - 0.5,
            )
            figure.tight_layout()
        frames.append(_frame_to_image(figure))
    return frames


# ---------------------------------------------------------------------------
# A2: the permutation test in motion
# ---------------------------------------------------------------------------


def permutation_labels(
    n_high: int, n_low: int, n_shuffles: int, rng: np.random.Generator
) -> Iterator[NDArray[np.bool_]]:
    """Yield shuffled 'very high' labels for the pooled hospitals (sizes fixed)."""
    base = np.zeros(n_high + n_low, dtype=bool)
    base[:n_high] = True
    for _ in range(n_shuffles):
        yield rng.permutation(base)


def permutation_frames(
    high: FloatArray,
    low: FloatArray,
    theme: Theme,
    rng: np.random.Generator,
    schedule: Schedule,
) -> list[Image.Image]:
    """Frames for A2: tier labels shuffle and the null distribution of T builds."""
    pooled = np.concatenate([high, low])
    order = np.argsort(pooled, kind="stable")
    pooled_sorted = pooled[order]
    is_high_observed = np.zeros(len(pooled), dtype=bool)
    is_high_observed[: len(high)] = True
    observed_labels = is_high_observed[order]
    observed = float(np.median(high) - np.median(low))
    shape = waffle_shape(len(pooled))
    cmap = ListedColormap([theme.tier_ramp[0], theme.tier_ramp[3]]).with_extremes(
        bad=theme.surface
    )
    totals = schedule.cumulative()
    statistics: list[float] = []
    labels_iter = permutation_labels(len(high), len(low), totals[-1], rng)
    # Symmetric about zero and wide enough for the observed T on either side.
    half_width = abs(observed) + 2.25
    edges = np.arange(-half_width, half_width + 0.25, 0.5)
    frames = []
    labels = observed_labels
    for frame_index, total in enumerate([0, *totals]):
        while len(statistics) < total:
            labels = next(labels_iter)
            statistics.append(
                float(
                    np.median(pooled_sorted[labels]) - np.median(pooled_sorted[~labels])
                )
            )
        shown = observed_labels if frame_index == 0 else labels
        grid = np.full(shape[0] * shape[1], np.nan)
        grid[: len(pooled)] = shown.astype(float)
        with theme.activate():
            figure, (left, right) = plt.subplots(
                1, 2, figsize=(WIDTH_IN, HEIGHT_IN), width_ratios=[1, 1.25]
            )
            left.imshow(grid.reshape(shape), cmap=cmap, vmin=0, vmax=1,
                        interpolation="nearest")  # fmt: skip
            left.set_axis_off()
            left.set_title(
                "Real tier labels" if frame_index == 0 else f"Shuffle {total:,}",
                fontsize=theme.font_size - 0.5,
            )
            left.text(
                0,
                -0.06,
                "Hospitals sorted by change. Dark: very high volume;\n"
                "light: low volume. Shuffling keeps both group sizes.",
                transform=left.transAxes,
                va="top",
                fontsize=7.5,
                color=theme.ink_secondary,
            )
            if statistics:
                right.hist(statistics, bins=edges.tolist(), color=theme.blue,
                           edgecolor=theme.surface, linewidth=0.6)  # fmt: skip
            for x in (observed, -observed):
                right.axvline(x, color=theme.orange, linewidth=2 if x > 0 else 1,
                              linestyle="-" if x > 0 else (0, (4, 3)))  # fmt: skip
            right.annotate(
                f"observed T {signed(observed, 1)}",
                xy=(observed, 0.97),
                xycoords=("data", "axes fraction"),
                xytext=(-4, 0),
                textcoords="offset points",
                ha="right",
                va="top",
                fontsize=8,
                fontweight="bold",
                color=theme.ink,
            )
            extreme = int(np.sum(np.abs(statistics) >= abs(observed) - 1e-9))
            note = (
                f"{extreme} of {len(statistics):,} shuffles as extreme\n"
                f"p = (1 + {extreme}) / ({len(statistics):,} + 1)"
                if statistics
                else f"T = median(very high) {MINUS} median(low)"
            )
            # Just inside the mirrored line, clear of the bars and the label.
            right.annotate(
                note,
                xy=(-observed, 0.97),
                xycoords=("data", "axes fraction"),
                xytext=(5, 0),
                textcoords="offset points",
                va="top",
                fontsize=7.5,
                color=theme.ink_secondary,
            )
            right.set_xlim(edges[0], edges[-1])
            tallest = np.histogram(statistics, bins=edges)[0].max() if statistics else 0
            right.set_ylim(0, max(5, 1.25 * tallest))
            right.set_xlabel("T under shuffled labels (minutes)")
            right.set_ylabel("Shuffles")
            right.set_title(
                "If tier made no difference", fontsize=theme.font_size - 0.5
            )
            figure.tight_layout()
        frames.append(_frame_to_image(figure))
    return frames


# ---------------------------------------------------------------------------
# A3: cross-validation in motion
# ---------------------------------------------------------------------------


def cv_progress(table: pd.DataFrame, done: Sequence[int]) -> tuple[int, float]:
    """Hospitals predicted so far and their mean absolute error (minutes).

    ``table`` has columns ``fold``, ``predicted`` and ``observed``; ``done``
    lists the folds already held out. With no folds done the MAE is NaN.
    """
    shown = table["fold"].isin(done)
    if not shown.any():
        return 0, float("nan")
    errors = table.loc[shown, "predicted"] - table.loc[shown, "observed"]
    return int(shown.sum()), float(errors.abs().mean())


def cv_frames(
    states: pd.Series,
    folds: NDArray[np.int64],
    predicted: FloatArray,
    observed: FloatArray,
    theme: Theme,
    *,
    model_label: str,
) -> list[Image.Image]:
    """Frames for A3: each fold's states are held out in turn.

    Left: the state tile map, with the current fold's test states dark and
    states already tested in mid blue. Right: out-of-fold predictions
    against observed values accumulate, with the current fold's points dark.
    There is no randomness here: the folds and predictions are the report's.
    """
    table = pd.DataFrame(
        {
            "state": states.astype(str).to_numpy(),
            "fold": folds,
            "predicted": predicted,
            "observed": observed,
        }
    )
    present = set(table["state"])
    fold_ids = sorted(table["fold"].unique())
    limit_low = 50 * np.floor(min(predicted.min(), np.percentile(observed, 0.5)) / 50)
    limit_high = 50 * np.ceil(
        np.percentile(np.concatenate([predicted, observed]), 99.5) / 50
    )
    frames = []
    for step in range(len(fold_ids) + 2):
        # Step 0: nothing tested yet; steps 1..k: fold k-1 tested; last: summary.
        done = fold_ids[: min(step, len(fold_ids))]
        current = fold_ids[step - 1] if 1 <= step <= len(fold_ids) else None
        with theme.activate():
            figure, (left, right) = plt.subplots(
                1, 2, figsize=(WIDTH_IN, HEIGHT_IN), width_ratios=[1, 1]
            )
            tested = set(table.loc[table["fold"].isin(done), "state"])
            now = (
                set(table.loc[table["fold"].eq(current), "state"])
                if current is not None
                else set()
            )
            draw_state_tiles(
                left,
                now,
                theme,
                present=present,
                secondary=tested - now,
                label_size=4.5,
            )
            if step == 0:
                title = f"States are split into {len(fold_ids)} folds"
            elif current is not None:
                title = f"Fold {current + 1}: these states are held out"
            else:
                title = "Every hospital predicted out of sample"
            left.set_title(title, fontsize=theme.font_size - 0.5)

            if current is None:
                this = pd.Series(False, index=table.index)
            else:
                this = table["fold"].eq(current)
            earlier = table["fold"].isin(done) & ~this
            right.scatter(
                table.loc[earlier, "predicted"],
                table.loc[earlier, "observed"],
                s=3,
                color=theme.tier_ramp[0],
                linewidths=0,
            )
            right.scatter(
                table.loc[this, "predicted"],
                table.loc[this, "observed"],
                s=4,
                color=theme.tier_ramp[3],
                linewidths=0,
            )
            line = np.array([limit_low, limit_high])
            right.plot(
                line,
                line,
                color=theme.ink_secondary,
                linewidth=1,
                linestyle=(0, (4, 3)),
            )
            n_predicted, mae = cv_progress(table, done)
            if n_predicted:
                right.text(
                    0.03,
                    0.97,
                    f"{n_predicted:,} hospitals predicted\n"
                    + (
                        f"MAE, all folds: {mae:.1f} min"
                        if current is None
                        else f"MAE so far: {mae:.1f} min"
                    ),
                    transform=right.transAxes,
                    va="top",
                    fontsize=8,
                    color=theme.ink,
                )
            outside = int(
                (
                    table[["predicted", "observed"]].lt(limit_low).any(axis=1)
                    | table[["predicted", "observed"]].gt(limit_high).any(axis=1)
                ).sum()
            )
            if outside:
                right.annotate(
                    f"{outside} hospitals beyond the axes not shown",
                    xy=(1.0, -0.3),  # below the x-axis label, off the points
                    xycoords="axes fraction",
                    ha="right",
                    fontsize=7,
                    color=theme.ink_secondary,
                )
            right.set_xlim(limit_low, limit_high)
            right.set_ylim(limit_low, limit_high)
            right.set_aspect("equal")
            right.set_xlabel(f"Predicted 2025, {model_label} (min)")
            right.set_ylabel("Observed 2025 (min)")
            right.set_title(
                "Observed vs predicted, all folds"
                if current is None and step > 0
                else "Trained without the held-out states",
                fontsize=theme.font_size - 0.5,
            )
            figure.tight_layout()
        frames.append(_frame_to_image(figure))
    return frames


def build_all(
    config: AnalysisConfig,
    source: DataSourceConfig,
    *,
    schedule: Schedule | None = None,
) -> list[Path]:
    """Build A1, A2 and A3 from the committed data; write them to figures/animations."""
    from src.clean import build_staged_data  # local import: heavy, and only needed here

    schedule = schedule or Schedule()
    matched = build_staged_data(config, source).matched
    theme = Theme()
    written: list[Path] = []

    change_sorted = np.sort(matched["change_min"].to_numpy(dtype=np.float64))
    frames = bootstrap_frames(
        change_sorted, theme, task_rng(config.seed, "animation A1"), schedule
    )
    written += write_gif(
        frames, config.animations_dir / "a1_bootstrap.gif", _durations(len(frames))
    )

    high_label, low_label = config.tier_contrast
    high = matched.loc[matched["tier_2018"].eq(high_label), "change_min"].to_numpy(
        float
    )
    low = matched.loc[matched["tier_2018"].eq(low_label), "change_min"].to_numpy(float)
    frames = permutation_frames(
        high, low, theme, task_rng(config.seed, "animation A2"), schedule
    )
    durations = _durations(len(frames))
    durations[0] = 2_000  # hold on the real labels before shuffling starts
    written += write_gif(
        frames, config.animations_dir / "a2_permutation.gif", durations
    )

    # A3 replays the report's own folds and out-of-fold predictions.
    from src.predict import (
        add_prediction_features,
        cross_validate,
        grouped_folds,
        model_specs,
    )

    features = add_prediction_features(matched, config)
    folds = grouped_folds(
        features["state"], config.n_cv_folds, task_rng(config.seed, "cv folds")
    )
    model = "M1 persistence"
    cv = cross_validate(features, {model: model_specs(config)[model]}, folds)
    frames = cv_frames(
        features["state"],
        folds,
        cv.predictions[model].to_numpy(dtype=np.float64),
        cv.target,
        theme,
        model_label="M1",
    )
    written += write_gif(
        frames,
        config.animations_dir / "a3_cross_validation.gif",
        [1_600] * (len(frames) - 1) + [4_000],
    )
    return written


def main() -> None:
    """Build every animation (``uv run python -m src.animate``)."""
    for path in build_all(AnalysisConfig(), DataSourceConfig()):
        print(f"wrote {path} ({path.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
