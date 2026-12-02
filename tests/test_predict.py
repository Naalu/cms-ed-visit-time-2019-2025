"""Tests for the prediction models and cross-validation helpers."""

from __future__ import annotations

from typing import ClassVar

import numpy as np
import pandas as pd
import pytest

from src.config import AnalysisConfig
from src.predict import (
    BASELINE,
    TARGET,
    CVResult,
    LeastSquaresModel,
    NationalShiftModel,
    TrainingMedianModel,
    add_prediction_features,
    cross_validate,
    decile_calibration,
    grouped_folds,
    model_specs,
    prediction_band,
    prediction_band_by_quintile,
    random_folds,
    state_bootstrap_mae_differences,
    state_bootstrap_slope,
)
from src.resample import task_rng

CONFIG = AnalysisConfig()


def _frame(n: int = 200, seed: int = 0) -> pd.DataFrame:
    rng = task_rng(seed, "predict-test")
    before = rng.uniform(80, 250, n)
    return pd.DataFrame(
        {
            BASELINE: before,
            # Known truth: 2025 = 30 + 0.9 * 2019 + noise.
            TARGET: 30 + 0.9 * before + rng.normal(0, 5, n),
            "state": rng.choice([f"S{i:02d}" for i in range(12)], n),
        }
    )


def test_baselines_predict_from_training_rows_only() -> None:
    train = pd.DataFrame(
        {BASELINE: [100.0, 120.0, 140.0], TARGET: [110.0, 125.0, 160.0]}
    )
    test = pd.DataFrame({BASELINE: [200.0], TARGET: [999.0]})
    # B0: median of 110, 125, 160 is 125. B1: changes 10, 5, 20 -> median 10.
    assert TrainingMedianModel().fit(train).predict(test).tolist() == [125.0]
    assert NationalShiftModel().fit(train).predict(test).tolist() == [210.0]


def test_least_squares_recovers_known_line_and_matches_polyfit() -> None:
    frame = _frame()
    model = LeastSquaresModel((BASELINE,)).fit(frame)
    assert model.coef_ is not None
    slope, intercept = np.polyfit(frame[BASELINE], frame[TARGET], deg=1)
    assert model.coef_ == pytest.approx([intercept, slope])
    assert model.coef_[1] == pytest.approx(0.9, abs=0.02)
    # One standardized column: condition number exactly 1.
    assert model.condition_number_ == pytest.approx(1.0)


def test_least_squares_exact_fit_with_two_features() -> None:
    x1 = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    x2 = np.array([0.0, 1.0, 0.0, 1.0, 1.0])
    frame = pd.DataFrame({"a": x1, "b": x2, TARGET: 2 + 3 * x1 - 4 * x2})
    model = LeastSquaresModel(("a", "b")).fit(frame)
    assert model.coef_ == pytest.approx([2.0, 3.0, -4.0])
    assert model.predict(frame) == pytest.approx(frame[TARGET].to_numpy())


def test_mean_fill_uses_training_mean_only() -> None:
    train = pd.DataFrame({"a": [1.0, 3.0, None], TARGET: [1.0, 3.0, 2.0]})
    test = pd.DataFrame({"a": [None], TARGET: [0.0]})
    model = LeastSquaresModel(("a",), mean_fill=("a",)).fit(train)
    # The training mean of a is 2; the test fold's own values play no part.
    assert model.fill_values_ == {"a": 2.0}
    assert model.predict(test) == pytest.approx(
        model.predict(pd.DataFrame({"a": [2.0]}))
    )


def test_missing_feature_without_fill_is_an_error() -> None:
    frame = pd.DataFrame({"a": [1.0, None, 3.0], TARGET: [1.0, 2.0, 3.0]})
    with pytest.raises(ValueError, match="missing"):
        LeastSquaresModel(("a",)).fit(frame)


def test_grouped_folds_keep_groups_whole_and_balance_rows() -> None:
    groups = pd.Series(
        list("A" * 30 + "B" * 25 + "C" * 20 + "D" * 15 + "E" * 10 + "F" * 5)
    )
    folds = grouped_folds(groups, n_folds=3, rng=task_rng(0, "folds"))
    table = pd.DataFrame({"group": groups, "fold": folds})
    # Every group sits in exactly one fold.
    assert table.groupby("group")["fold"].nunique().eq(1).all()
    # Greedy, largest first, each to the emptiest fold: A, B, C fill folds
    # 0, 1, 2 (30, 25, 20); D -> fold 2 (35); E -> fold 1 (35); F -> fold 0
    # (35).
    assert sorted(table["fold"].value_counts().tolist()) == [35, 35, 35]
    assert (
        table.loc[table["group"].eq("F"), "fold"].iloc[0]
        == table.loc[table["group"].eq("A"), "fold"].iloc[0]
    )


def test_random_folds_are_balanced() -> None:
    folds = random_folds(103, 5, task_rng(0, "rf"))
    counts = np.bincount(folds)
    assert counts.max() - counts.min() <= 1 and counts.sum() == 103


def test_cross_validation_never_trains_on_the_test_fold() -> None:
    frame = _frame(60)
    folds = np.arange(60) % 3

    class Spy:
        seen: ClassVar[list[set[int]]] = []

        def fit(self, train: pd.DataFrame) -> Spy:
            Spy.seen.append(set(train.index))
            return self

        def predict(self, test: pd.DataFrame) -> np.ndarray:
            assert not set(test.index) & Spy.seen[-1]
            return np.zeros(len(test))

    result = cross_validate(frame, {"spy": Spy}, folds)
    assert len(Spy.seen) == 3
    assert result.predictions["spy"].eq(0).all()
    assert result.to_frame().loc[0, "MAE (min)"] == pytest.approx(
        frame[TARGET].abs().mean()
    )


def test_identical_models_have_zero_mae_difference_in_every_draw() -> None:
    frame = _frame()
    cv = cross_validate(
        frame,
        {
            "M1 a": lambda: LeastSquaresModel((BASELINE,)),
            "M1 b": lambda: LeastSquaresModel((BASELINE,)),
        },
        np.arange(len(frame)) % 5,
    )
    table = state_bootstrap_mae_differences(
        cv,
        frame["state"],
        [("M1 a", "M1 b")],
        n_bootstrap=200,
        rng=task_rng(0, "s"),
        level=0.95,
    )
    row = table.iloc[0]
    assert (row["difference (min)"], row["lower"], row["upper"]) == (0.0, 0.0, 0.0)


def test_mae_difference_bootstrap_weights_states_correctly() -> None:
    # Two states; model a is off by 2 in state X (2 rows) and 0 in Y (1 row);
    # model b is perfect. With every draw = {X, Y}, the difference is 4/3.
    cv = CVResult(
        predictions=pd.DataFrame({"a m": [2.0, 2.0, 0.0], "b m": [0.0, 0.0, 0.0]}),
        target=np.zeros(3),
        folds=np.zeros(3, dtype=np.int64),
    )
    states = pd.Series(["X", "X", "Y"])
    table = state_bootstrap_mae_differences(
        cv,
        states,
        [("a m", "b m")],
        n_bootstrap=4_000,
        rng=task_rng(0, "w"),
        level=0.95,
    )
    assert table.loc[0, "difference (min)"] == pytest.approx(4 / 3)
    # Possible draws: {X,X} -> 2, {Y,Y} -> 0, {X,Y} -> 4/3; the interval spans 0 to 2.
    assert (table.loc[0, "lower"], table.loc[0, "upper"]) == (0.0, 2.0)


def test_state_bootstrap_slope_matches_polyfit_and_covers_truth() -> None:
    frame = _frame(400)
    slope, (lower, upper) = state_bootstrap_slope(
        frame, frame["state"], n_bootstrap=2_000, rng=task_rng(0, "slope"), level=0.95
    )
    assert slope == pytest.approx(np.polyfit(frame[BASELINE], frame[TARGET], 1)[0])
    assert lower < 0.9 < upper


def test_prediction_band_is_quantiles_of_observed_minus_predicted() -> None:
    cv = CVResult(
        predictions=pd.DataFrame({"m": np.zeros(10)}),
        target=np.arange(1.0, 11.0),
        folds=np.zeros(10, dtype=np.int64),
    )
    lower, upper = prediction_band(cv, "m", 0.8)
    assert (lower, upper) == pytest.approx(
        tuple(np.quantile(np.arange(1.0, 11.0), [0.1, 0.9]))
    )


def test_m2_features_and_model_specs_fit_together() -> None:
    frame = _frame(80).assign(
        op18b_2018_min=lambda f: f[BASELINE].where(np.arange(80) % 7 != 0),
        tier_2018=np.resize(
            ["low", "medium", "high", "very high", "not available", None], 80
        ),
        is_critical_access=np.arange(80) % 4 == 0,
    )
    features = add_prediction_features(frame, CONFIG)
    assert features["missing_2018"].sum() == frame["op18b_2018_min"].isna().sum()
    # "low" is the reference; a missing tier is grouped with "not available".
    assert "tier_low" not in features.columns
    assert features["tier_not_available"].sum() == 26  # 13 + 13 of 80
    for name, make in model_specs(CONFIG).items():
        predictions = make().fit(features).predict(features)
        assert np.isfinite(predictions).all(), name


def test_prediction_band_by_quintile_splits_on_the_baseline() -> None:
    # Residual (observed - predicted) equals the quintile number, so each
    # quintile's band collapses to that number.
    baseline = pd.Series(np.arange(100.0))
    target = np.repeat(np.arange(5.0), 20)
    cv = CVResult(
        predictions=pd.DataFrame({"m": np.zeros(100)}),
        target=target,
        folds=np.zeros(100, dtype=np.int64),
    )
    table = prediction_band_by_quintile(cv, "m", baseline, 0.8)
    assert table["lower (min)"].tolist() == [0.0, 1.0, 2.0, 3.0, 4.0]
    assert table["width (min)"].tolist() == [0.0] * 5


def test_decile_calibration_by_hand() -> None:
    # Predictions 1..20 in two bins; observed is predicted + 1 in the low bin
    # and predicted - 3 in the high bin.
    predicted = np.arange(1.0, 21.0)
    observed = np.where(predicted <= 10, predicted + 1, predicted - 3)
    table = decile_calibration(predicted, observed, n_bins=2)
    assert table["mean predicted"].tolist() == [5.5, 15.5]
    assert table["gap"].tolist() == [-1.0, 3.0]


def test_decile_calibration_refuses_to_merge_tied_bins() -> None:
    with pytest.raises(ValueError):
        decile_calibration(np.ones(20), np.ones(20), n_bins=10)
