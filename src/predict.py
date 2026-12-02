"""Out-of-sample prediction of a hospital's 2025 OP-18b (secondary analysis).

This is the plan's secondary, ungraded analysis (ANALYSIS_PLAN.md,
"Secondary prediction analysis"). It asks how well a hospital's 2025 value
can be predicted from its own history, and whether history plus a little
context beats simple baselines when the test hospitals come from states the
model has not seen.

Models share one small interface, ``Predictor`` (``fit`` then
``predict``), so ``cross_validate`` can treat a fitted line and a
"national shift" baseline the same way. Fitting is ordinary least squares
with ``numpy.linalg.lstsq``; nothing here needs a modelling library.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from src.config import AnalysisConfig
from src.resample import percentile_interval

FloatArray = NDArray[np.float64]
TARGET = "op18b_2025_min"
BASELINE = "op18b_2019_min"


class Predictor(Protocol):
    """Anything that can be fitted to training rows and predict test rows."""

    def fit(self, train: pd.DataFrame) -> Predictor:
        """Fit to the training rows and return the fitted model."""
        ...

    def predict(self, test: pd.DataFrame) -> FloatArray:
        """Predict the 2025 value (minutes) for each test row."""
        ...


class TrainingMedianModel:
    """B0, no history: predict the training-fold median of the 2025 values."""

    def __init__(self) -> None:
        self.median_: float | None = None

    def fit(self, train: pd.DataFrame) -> TrainingMedianModel:
        """Store the training median of the target."""
        self.median_ = float(train[TARGET].median())
        return self

    def predict(self, test: pd.DataFrame) -> FloatArray:
        """Return the stored median for every test row."""
        if self.median_ is None:
            raise RuntimeError("fit before predict")
        return np.full(len(test), self.median_)


class NationalShiftModel:
    """B1, national shift: the 2019 value plus the training median of d.

    This is persistence with the slope fixed at 1, so it allows no
    regression to the mean.
    """

    def __init__(self) -> None:
        self.shift_: float | None = None

    def fit(self, train: pd.DataFrame) -> NationalShiftModel:
        """Store the training median of the change score."""
        self.shift_ = float((train[TARGET] - train[BASELINE]).median())
        return self

    def predict(self, test: pd.DataFrame) -> FloatArray:
        """Return each test row's 2019 value plus the stored shift."""
        if self.shift_ is None:
            raise RuntimeError("fit before predict")
        return test[BASELINE].to_numpy(dtype=np.float64) + self.shift_


@dataclass
class LeastSquaresModel:
    """Least squares on named feature columns, with an intercept.

    Parameters
    ----------
    features
        Columns of the analysis frame used as regressors.
    mean_fill
        Features whose missing values are filled with the *training* mean,
        so no information leaks from the test fold.

    Attributes
    ----------
    coef_
        Intercept followed by one coefficient per feature.
    fill_values_
        Training means used to fill ``mean_fill`` columns.
    condition_number_
        Condition number of the feature columns after centering and
        scaling (the intercept is excluded). Large values mean the features
        are nearly collinear and individual coefficients are unstable.
    """

    features: tuple[str, ...]
    mean_fill: tuple[str, ...] = ()
    coef_: FloatArray | None = field(default=None, init=False)
    fill_values_: dict[str, float] = field(default_factory=dict, init=False)
    condition_number_: float = field(default=float("nan"), init=False)

    def _design(self, frame: pd.DataFrame) -> FloatArray:
        columns = frame.loc[:, list(self.features)].astype(float)
        for name, value in self.fill_values_.items():
            columns[name] = columns[name].fillna(value)
        if columns.isna().any().any():
            missing = columns.columns[columns.isna().any()].tolist()
            raise ValueError(f"missing values in features without a fill: {missing}")
        values = columns.to_numpy(dtype=np.float64)
        return np.column_stack([np.ones(len(frame)), values])

    def fit(self, train: pd.DataFrame) -> LeastSquaresModel:
        """Fit by least squares and record the condition number."""
        self.fill_values_ = {name: float(train[name].mean()) for name in self.mean_fill}
        design = self._design(train)
        target = train[TARGET].to_numpy(dtype=np.float64)
        coef, _, rank, _ = np.linalg.lstsq(design, target, rcond=None)
        if rank < design.shape[1]:
            raise ValueError("design matrix is rank deficient")
        self.coef_ = coef
        features = design[:, 1:]
        scaled = (features - features.mean(axis=0)) / features.std(axis=0)
        self.condition_number_ = float(np.linalg.cond(scaled))
        return self

    def predict(self, test: pd.DataFrame) -> FloatArray:
        """Return the fitted linear prediction for each test row."""
        if self.coef_ is None:
            raise RuntimeError("fit before predict")
        return self._design(test) @ self.coef_


def add_prediction_features(
    matched: pd.DataFrame, config: AnalysisConfig
) -> pd.DataFrame:
    """Add the indicator columns M2 uses (no training-dependent values here).

    * ``missing_2018``: 1 when the 2018 OP-18b value is missing.
    * ``tier_<level>``: one indicator per 2018 tier other than "low", the
      reference. Hospitals marked "not available" get their own indicator;
      the few with no 2018 tier at all are grouped with them.
    * ``critical_access``: 1 for critical access hospitals.
    """
    out = matched.copy()
    out["missing_2018"] = out["op18b_2018_min"].isna().astype(float)
    tier = out["tier_2018"].fillna("not available")
    for level in [*config.tier_levels[1:], "not available"]:
        out[tier_column(level)] = tier.eq(level).astype(float)
    out["critical_access"] = out["is_critical_access"].astype(float)
    return out


def tier_column(level: str) -> str:
    """Column name of the indicator for one 2018 tier level."""
    return "tier_" + level.replace(" ", "_")


def model_specs(config: AnalysisConfig) -> dict[str, Callable[[], Predictor]]:
    """Factories for the plan's four models, keyed by their report labels."""
    tier_columns = tuple(
        tier_column(level) for level in [*config.tier_levels[1:], "not available"]
    )
    m2_features = (
        BASELINE,
        "op18b_2018_min",
        "missing_2018",
        *tier_columns,
        "critical_access",
    )
    return {
        "B0 no history": TrainingMedianModel,
        "B1 national shift": NationalShiftModel,
        "M1 persistence": lambda: LeastSquaresModel((BASELINE,)),
        "M2 history and context": lambda: LeastSquaresModel(
            m2_features, mean_fill=("op18b_2018_min",)
        ),
    }


def grouped_folds(
    groups: pd.Series, n_folds: int, rng: np.random.Generator
) -> NDArray[np.int64]:
    """Assign whole groups (states) to folds, balancing the number of rows.

    Groups are taken largest first, with ties in size broken in a seeded
    random order, and each goes to the fold with the fewest rows so far.

    Returns
    -------
    numpy.ndarray
        Fold number (0 to n_folds - 1) for each row of ``groups``.
    """
    sizes = groups.value_counts()
    tie_break = pd.Series(rng.permutation(len(sizes)), index=sizes.index)
    order = sorted(sizes.index, key=lambda g: (-sizes[g], tie_break[g]))
    fold_rows = [0] * n_folds
    fold_of_group: dict[str, int] = {}
    for group in order:
        fold = int(np.argmin(fold_rows))
        fold_of_group[str(group)] = fold
        fold_rows[fold] += int(sizes[group])
    folds: NDArray[np.int64] = np.asarray(
        groups.astype(str).map(fold_of_group), dtype=np.int64
    )
    return folds


def random_folds(
    n_rows: int, n_folds: int, rng: np.random.Generator
) -> NDArray[np.int64]:
    """Ordinary k-fold assignment of rows, as balanced as possible."""
    return rng.permutation(np.arange(n_rows) % n_folds).astype(np.int64)


@dataclass(frozen=True)
class CVResult:
    """Out-of-fold predictions from cross-validation.

    Attributes
    ----------
    predictions
        One column per model, one row per hospital, each predicted by a
        model fitted without that hospital's fold.
    target
        The observed 2025 values.
    folds
        Fold number of each hospital.
    """

    predictions: pd.DataFrame
    target: FloatArray
    folds: NDArray[np.int64]

    @property
    def errors(self) -> pd.DataFrame:
        """Out-of-fold errors (prediction minus observed), minutes."""
        return self.predictions.sub(self.target, axis=0)

    def to_frame(self) -> pd.DataFrame:
        """MAE and RMSE for each model, minutes."""
        errors = self.errors
        return pd.DataFrame(
            {
                "model": errors.columns,
                "MAE (min)": errors.abs().mean().to_numpy(),
                "RMSE (min)": np.sqrt((errors**2).mean()).to_numpy(),
            }
        )


def cross_validate(
    frame: pd.DataFrame,
    models: Mapping[str, Callable[[], Predictor]],
    folds: NDArray[np.int64],
) -> CVResult:
    """Fit each model on all folds but one and predict the held-out fold."""
    predictions = pd.DataFrame(index=frame.index, columns=list(models), dtype=float)
    for fold in np.unique(folds):
        test = folds == fold
        train_rows, test_rows = frame.loc[~test], frame.loc[test]
        for name, make_model in models.items():
            fitted = make_model().fit(train_rows)
            predictions.loc[test, name] = fitted.predict(test_rows)
    return CVResult(
        predictions=predictions.reset_index(drop=True),
        target=frame[TARGET].to_numpy(dtype=np.float64),
        folds=folds,
    )


def state_bootstrap_mae_differences(
    cv: CVResult,
    states: pd.Series,
    pairs: Sequence[tuple[str, str]],
    *,
    n_bootstrap: int,
    rng: np.random.Generator,
    level: float,
) -> pd.DataFrame:
    """Intervals for MAE(a) - MAE(b), resampling states with the same draws.

    The fitted out-of-fold predictions are held fixed, so the intervals
    reflect which states (test hospitals) happen to be in the data, not
    refitting variation. Every pair uses the same state draws.
    """
    state_codes, state_index = np.unique(
        states.astype(str).to_numpy(), return_inverse=True
    )
    n_states = len(state_codes)
    abs_errors = cv.errors.abs()
    # Per-state totals make each draw a weighted sum instead of a row copy.
    rows_per_state = np.bincount(state_index, minlength=n_states).astype(np.float64)
    draws = rng.integers(0, n_states, size=(n_bootstrap, n_states))
    weights = np.stack([np.bincount(d, minlength=n_states) for d in draws]).astype(
        np.float64
    )
    denominators = weights @ rows_per_state
    results = []
    for first, second in pairs:
        difference = (abs_errors[first] - abs_errors[second]).to_numpy(dtype=np.float64)
        per_state = np.bincount(state_index, weights=difference, minlength=n_states)
        replicates = (weights @ per_state) / denominators
        lower, upper = percentile_interval(replicates, level)
        results.append(
            {
                "comparison": f"MAE({first.split()[0]}) {chr(0x2212)} "
                f"MAE({second.split()[0]})",
                "difference (min)": float(difference.mean()),
                "lower": lower,
                "upper": upper,
            }
        )
    return pd.DataFrame(results)


def state_bootstrap_slope(
    frame: pd.DataFrame,
    states: pd.Series,
    *,
    n_bootstrap: int,
    rng: np.random.Generator,
    level: float,
) -> tuple[float, tuple[float, float]]:
    """M1's slope b on all hospitals, with an interval from resampling states.

    Each draw refits M1 on the hospitals of the drawn states (with
    multiplicity), so the interval reflects between-state variation.
    """
    x = frame[BASELINE].to_numpy(dtype=np.float64)
    y = frame[TARGET].to_numpy(dtype=np.float64)
    state_codes, state_index = np.unique(
        states.astype(str).to_numpy(), return_inverse=True
    )
    n_states = len(state_codes)
    # Sufficient statistics per state: a weighted least-squares slope needs
    # only n, sum x, sum y, sum x^2 and sum xy.
    stats = np.stack(
        [
            np.bincount(state_index, weights=w, minlength=n_states)
            for w in (np.ones_like(x), x, y, x * x, x * y)
        ]
    )
    draws = rng.integers(0, n_states, size=(n_bootstrap, n_states))
    weights = np.stack([np.bincount(d, minlength=n_states) for d in draws]).astype(
        np.float64
    )
    n, sx, sy, sxx, sxy = (weights @ stats.T).T
    slopes = (n * sxy - sx * sy) / (n * sxx - sx**2)
    full_slope = float(np.polyfit(x, y, deg=1)[0])
    return full_slope, percentile_interval(slopes, level)


def prediction_band(cv: CVResult, model: str, level: float) -> tuple[float, float]:
    """Empirical interval of out-of-fold errors (observed minus predicted).

    With level 0.80, 80% of hospitals' observed 2025 values fell between
    prediction + lower and prediction + upper, out of sample.
    """
    residuals = -cv.errors[model].to_numpy(dtype=np.float64)
    alpha = 1 - level
    lower, upper = np.quantile(residuals, [alpha / 2, 1 - alpha / 2])
    return float(lower), float(upper)


def prediction_band_by_quintile(
    cv: CVResult, model: str, baseline: pd.Series, level: float
) -> pd.DataFrame:
    """Return the empirical band of ``prediction_band`` within each 2019 quintile.

    One band for all hospitals averages over very different hospitals; this
    shows how its width changes with the starting value.
    """
    residuals = -cv.errors[model].to_numpy(dtype=np.float64)
    quintile = pd.qcut(baseline.to_numpy(dtype=np.float64), 5, labels=False)
    alpha = 1 - level
    rows = []
    for group in range(5):
        lower, upper = np.quantile(
            residuals[quintile == group], [alpha / 2, 1 - alpha / 2]
        )
        rows.append(
            {
                "2019 quintile": f"Q{group + 1}",
                "lower (min)": float(lower),
                "upper (min)": float(upper),
                "width (min)": float(upper - lower),
            }
        )
    return pd.DataFrame(rows)


def decile_calibration(
    predicted: FloatArray, observed: FloatArray, n_bins: int = 10
) -> pd.DataFrame:
    """Mean prediction and mean observed value within each decile of prediction.

    Bins are quantiles of ``predicted``. Ties that would make two bin edges
    equal raise an error instead of silently merging bins, so the figure and
    the report's sentence always describe the same number of bins.

    Returns
    -------
    pandas.DataFrame
        One row per bin: ``mean predicted``, ``mean observed`` and ``gap``
        (mean predicted minus mean observed), in minutes.
    """
    bins = pd.qcut(np.asarray(predicted, dtype=np.float64), n_bins, labels=False)
    table = (
        pd.DataFrame({"predicted": predicted, "observed": observed, "bin": bins})
        .groupby("bin")[["predicted", "observed"]]
        .mean()
        .rename(columns={"predicted": "mean predicted", "observed": "mean observed"})
    )
    table["gap"] = table["mean predicted"] - table["mean observed"]
    return table.reset_index(drop=True)
