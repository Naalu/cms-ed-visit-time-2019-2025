"""Tests for the animation helpers, on small inputs (the real GIFs are built apart)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src.animate import (
    MAX_COLOURS,
    Schedule,
    bootstrap_draw_counts,
    bootstrap_frames,
    cv_frames,
    cv_progress,
    permutation_frames,
    permutation_labels,
    waffle_shape,
    write_gif,
)
from src.config import AnalysisConfig
from src.inference import primary_analysis
from src.plots import Theme
from src.resample import task_rng

THEME = Theme()
TINY = Schedule(single_frames=2, jump_sizes=(3,))


def test_waffle_shape_holds_every_cell() -> None:
    assert waffle_shape(3787) == (62, 62)
    assert waffle_shape(10) == (3, 4)
    for n in (1, 7, 100, 101):
        rows, columns = waffle_shape(n)
        assert rows * columns >= n and (rows - 1) * columns < n


def test_schedule_totals() -> None:
    assert TINY.cumulative() == [1, 2, 5]
    assert Schedule().cumulative()[-1] == 2_000


def test_draw_counts_are_with_replacement_and_sum_to_n() -> None:
    draws = list(bootstrap_draw_counts(50, 200, task_rng(0, "t")))
    assert all(int(c.sum()) == 50 for c in draws)
    # About (1 - 1/n)^n of units are not drawn, near e^-1 = 0.37.
    blank = np.mean([np.mean(c == 0) for c in draws])
    assert abs(blank - (1 - 1 / 50) ** 50) < 0.02


def test_permutation_labels_keep_group_sizes() -> None:
    for labels in permutation_labels(4, 6, 20, task_rng(0, "p")):
        assert labels.sum() == 4 and len(labels) == 10


def test_animation_stream_leaves_reported_results_unchanged() -> None:
    config = AnalysisConfig(n_bootstrap=200, n_permutation=200, n_mc_batches=2)
    matched = pd.DataFrame({"change_min": task_rng(0, "d").normal(15, 30, 300).round()})
    before = primary_analysis(matched, config)
    bootstrap_frames(
        np.sort(matched["change_min"].to_numpy()),
        THEME,
        task_rng(config.seed, "animation A1"),
        TINY,
    )
    after = primary_analysis(matched, config)
    assert np.array_equal(before.median.replicates, after.median.replicates)


def test_frames_and_gif_files(tmp_path: Path) -> None:
    values = np.sort(task_rng(0, "v").normal(15, 30, 40).round())
    frames = bootstrap_frames(values, THEME, task_rng(0, "a1"), TINY)
    assert len(frames) == len(TINY.cumulative())
    perm = permutation_frames(values[:15], values[15:], THEME, task_rng(0, "a2"), TINY)
    assert len(perm) == len(TINY.cumulative()) + 1  # plus the real-labels frame
    # The first call has a negative observed T (group a is the faster one);
    # swapping the groups checks a positive one.
    flipped = permutation_frames(
        values[25:], values[:25], THEME, task_rng(0, "a2"), TINY
    )
    assert len(flipped) == len(perm)
    gif, still = write_gif(frames, tmp_path / "x.gif", [100] * len(frames))
    with Image.open(gif) as image:
        assert getattr(image, "n_frames", 1) == len(frames)
        assert len(image.getpalette() or []) // 3 <= MAX_COLOURS
    with Image.open(still) as image:
        assert image.size == frames[-1].size


def test_gif_keeps_a_colour_that_only_early_frames_use(tmp_path: Path) -> None:
    # The first frame is pure red, the last pure blue: red must survive.
    frames = [
        Image.new("RGB", (8, 8), (220, 30, 30)),
        Image.new("RGB", (8, 8), (30, 30, 220)),
    ]
    gif, _ = write_gif(frames, tmp_path / "c.gif", [100, 100])
    with Image.open(gif) as image:
        image.seek(0)
        assert image.convert("RGB").getpixel((0, 0)) == (220, 30, 30)


def test_cv_frames_one_per_fold_plus_intro_and_summary() -> None:
    states = pd.Series(["AZ", "AZ", "NM", "UT", "TX", "CA", "OR", "WA"])
    folds = np.array([0, 0, 1, 1, 2, 2, 0, 1], dtype=np.int64)
    predicted = np.linspace(100.0, 200.0, 8)
    observed = predicted + np.array([5.0, -5, 10, -10, 0, 3, -3, 8])
    frames = cv_frames(states, folds, predicted, observed, THEME, model_label="M1")
    assert len(frames) == 3 + 2
    assert len({frame.size for frame in frames}) == 1


def test_write_gif_is_deterministic_and_rejects_mixed_sizes(tmp_path: Path) -> None:
    frames = [Image.new("RGB", (6, 4), (10 * i, 50, 200)) for i in range(4)]
    first, _ = write_gif(frames, tmp_path / "a.gif", [100] * 4)
    second, _ = write_gif(frames, tmp_path / "b.gif", [100] * 4)
    assert first.read_bytes() == second.read_bytes()
    with pytest.raises(ValueError, match="same size"):
        write_gif([frames[0], Image.new("RGB", (5, 4))], tmp_path / "c.gif", [100, 100])


def test_cv_progress_counts_and_mae_by_hand() -> None:
    table = pd.DataFrame(
        {
            "fold": [0, 0, 1, 1],
            "predicted": [100.0, 110.0, 120.0, 130.0],
            "observed": [104.0, 100.0, 120.0, 140.0],
        }
    )
    assert cv_progress(table, [])[0] == 0
    # Fold 0 errors: 4 and 10 -> MAE 7. Both folds: 4, 10, 0, 10 -> 6.
    assert cv_progress(table, [0]) == (2, 7.0)
    assert cv_progress(table, [0, 1]) == (4, 6.0)
