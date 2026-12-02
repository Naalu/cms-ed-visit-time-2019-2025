"""Plan-v2 extension E2: an inverse-probability-weighted sensitivity row.

Question: does the +15-minute estimate hold beyond the hospitals that kept
reporting? Among every hospital with a usable 2019 score, a logistic model
predicts which ones stayed in the matched set; each matched hospital is
weighted by the inverse of that probability, and the weighted median of d
estimates the median in a population shaped like all 2019 reporters.

The estimand assumes that whether d is observed is ignorable given the
model's covariates. The weights cannot recover hospitals that closed, nor
those that only changed CCN. Everything here, including the balance rule
that decides whether the row is interpreted at all, is fixed in
ANALYSIS_PLAN.md (plan-v2, E2).

The logistic model is fitted by Newton's method in numpy, so the project
needs no modelling library for one small, fully specified regression.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from src.config import AnalysisConfig, ExtensionConfig
from src.inference import threshold_reading
from src.resample import BootstrapResult, FloatArray, result_from_replicates, task_rng

CENSUS_REGIONS: dict[str, tuple[str, ...]] = {
    "Northeast": ("CT", "ME", "MA", "NH", "RI", "VT", "NJ", "NY", "PA"),
    "Midwest": ("IL", "IN", "MI", "OH", "WI", "IA", "KS", "MN", "MO", "NE", "ND", "SD"),
    "South": (
        "DE", "DC", "FL", "GA", "MD", "NC", "SC", "VA", "WV",
        "AL", "KY", "MS", "TN", "AR", "LA", "OK", "TX",
    ),
    "West": (
        "AZ", "CO", "ID", "MT", "NV", "NM", "UT", "WY",
        "AK", "CA", "HI", "OR", "WA",
    ),
}  # fmt: skip
"""Census Bureau regions (50 states and DC)."""

TERRITORIES: tuple[str, ...] = ("PR", "GU", "VI", "AS", "MP")
TERRITORY_REGION = "South"
"""Region used for territories (deviation from plan-v2; see ``SPARSE_LEVEL_RULE``)."""

SPARSE_LEVEL_RULE = 20
"""Deviation from plan-v2, logged in ANALYSIS_PLAN.md.

A covariate level with fewer than this many lost hospitals joins an adjacent
level. With k lost hospitals in a level, a resample draws none of them with
probability about exp(-k); that level's coefficient then diverges and the
fit fails, and over 2,000 resamples a level with k = 7 fails at least once
with probability about 0.84. Two levels fall under the rule, judged from
counts of hospitals by level and matched status before any weighted
estimate: the territories (6 reporters, 3 lost, all in Puerto Rico) join
the South, the nearest region, and the "very high" tier (7 lost) joins
"high" (16 lost).
"""

MERGED_TIERS: dict[str, str] = {
    "high": "high or very high",
    "very high": "high or very high",
}
"""2018 tiers as used in the propensity model (see ``SPARSE_LEVEL_RULE``)."""

REFERENCE_REGION = "Northeast"
REFERENCE_TIER = "low"
OTHER_TIER = "not available or missing"


class PropensityModelError(RuntimeError):
    """The logistic model could not be fitted as specified."""


def census_region(state: pd.Series) -> pd.Series:
    """Map two-letter state codes to Census regions (territories to the South).

    Raises
    ------
    ValueError
        If a code is not in ``CENSUS_REGIONS``.
    """
    lookup = {
        code: region for region, codes in CENSUS_REGIONS.items() for code in codes
    } | dict.fromkeys(TERRITORIES, TERRITORY_REGION)
    if state.isna().any():
        raise ValueError("state is missing for some hospitals")
    unknown = sorted(set(state) - lookup.keys())
    if unknown:
        raise ValueError(f"no Census region for state codes {unknown}")
    return state.map(lookup)


def propensity_covariates(
    reporters: pd.DataFrame, config: AnalysisConfig
) -> pd.DataFrame:
    """Build the plan's covariates for every hospital with a usable 2019 score.

    Columns: the 2019 value centered at these hospitals' mean, its square,
    indicators for 2018 tiers other than "low" (with "not available" and a
    missing tier as one level, and "high" and "very high" as one level),
    critical access status, and indicators for Census regions other than
    the Northeast (territories in the South).
    """
    x19 = reporters["op18b_2019_min"].astype(float)
    centered = x19 - x19.mean()
    tier = (
        reporters["tier_2018"]
        .where(reporters["tier_2018"].isin(config.tier_levels), OTHER_TIER)
        .replace(MERGED_TIERS)
    )
    region = census_region(reporters["state"])
    columns: dict[str, pd.Series] = {
        "2019 value (centered)": centered,
        "2019 value squared": centered**2,
    }
    levels = dict.fromkeys(MERGED_TIERS.get(t, t) for t in config.tier_levels)
    for level in (*levels, OTHER_TIER):
        if level != REFERENCE_TIER:
            columns[f"tier: {level}"] = tier.eq(level).astype(float)
    columns["critical access"] = reporters["is_critical_access"].astype(float)
    for name in CENSUS_REGIONS:
        if name != REFERENCE_REGION:
            columns[f"region: {name}"] = region.eq(name).astype(float)
    return pd.DataFrame(columns, index=reporters.index)


def _sigmoid(z: FloatArray) -> FloatArray:
    # 1 / (1 + exp(-z)) written with tanh, which cannot overflow.
    return np.asarray(0.5 * (1.0 + np.tanh(z / 2.0)), dtype=np.float64)


def fit_logistic(
    design: FloatArray, outcome: FloatArray, *, max_iter: int = 50, tol: float = 1e-10
) -> FloatArray:
    """Fit a logistic regression with an intercept by Newton's method.

    Parameters
    ----------
    design
        (n, p) covariate matrix, without the intercept column.
    outcome
        (n,) array of 0s and 1s.

    Returns
    -------
    numpy.ndarray
        Coefficients, intercept first.

    Raises
    ------
    PropensityModelError
        If the information matrix is singular or the fit does not converge,
        which is what separation produces (a coefficient grows without
        bound). A fitted probability near 0 or 1 for some hospitals is not
        an error in itself; ``truncated_inverse_weights`` refuses a zero
        probability for a matched hospital.
    """
    # Fit on standardized columns, so a squared term in minutes squared and
    # 0/1 indicators are on comparable scales and the information matrix is
    # well conditioned; the coefficients are converted back at the end.
    design = np.asarray(design, dtype=np.float64)
    center, scale = design.mean(axis=0), design.std(axis=0)
    if (scale == 0).any():
        raise PropensityModelError("a covariate column is constant")
    x = np.column_stack([np.ones(len(design)), (design - center) / scale])
    y = np.asarray(outcome, dtype=np.float64)
    beta = np.zeros(x.shape[1])
    for _ in range(max_iter):
        p = _sigmoid(x @ beta)
        gradient = x.T @ (y - p)
        hessian = (x * (p * (1 - p))[:, np.newaxis]).T @ x
        try:
            step = np.linalg.solve(hessian, gradient)
        except np.linalg.LinAlgError as error:
            raise PropensityModelError("singular information matrix") from error
        beta = beta + step
        if np.max(np.abs(step)) < tol:
            slopes = beta[1:] / scale
            return np.concatenate([[beta[0] - slopes @ center], slopes])
    raise PropensityModelError(f"Newton's method did not converge in {max_iter} steps")


def predict_logistic(design: FloatArray, coef: FloatArray) -> FloatArray:
    """Return fitted probabilities for ``design`` (no intercept column)."""
    return _sigmoid(coef[0] + design @ coef[1:])


def truncated_inverse_weights(
    probabilities: FloatArray, percentiles: tuple[float, float]
) -> FloatArray:
    """Return 1 / p, clipped at the given percentiles of those same weights.

    Raises
    ------
    PropensityModelError
        If a probability is zero, where the inverse weight is undefined.
    """
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if (probabilities <= 0).any():
        raise PropensityModelError("a matched hospital has fitted probability 0")
    weights = 1.0 / probabilities
    low, high = np.percentile(weights, percentiles)
    return np.clip(weights, low, high)


def weighted_median(values: FloatArray, weights: FloatArray) -> float:
    """Return the weighted median, as defined in the plan.

    The smallest value whose cumulative normalized weight reaches 0.5. If
    the cumulative weight equals 0.5 exactly at a value, the result is the
    average of that value and the next distinct one. Ties in ``values`` are
    pooled first, so the result does not depend on their order.
    """
    values = np.asarray(values, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    if len(values) == 0 or len(values) != len(weights) or (weights < 0).any():
        raise ValueError("need matching non-empty values and non-negative weights")
    distinct, inverse = np.unique(values, return_inverse=True)
    pooled = np.bincount(inverse, weights=weights)
    cumulative = np.cumsum(pooled) / pooled.sum()
    # Round off floating-point noise so an exact half is recognized.
    cumulative = np.round(cumulative, 12)
    index = int(np.searchsorted(cumulative, 0.5))
    if cumulative[index] == 0.5 and index + 1 < len(distinct):
        return float((distinct[index] + distinct[index + 1]) / 2)
    return float(distinct[index])


def kish_ess(weights: FloatArray) -> float:
    """Kish's effective sample size, (sum w)^2 / sum w^2."""
    weights = np.asarray(weights, dtype=np.float64)
    return float(weights.sum() ** 2 / (weights**2).sum())


def c_statistic(probabilities: FloatArray, outcome: FloatArray) -> float:
    """Area under the ROC curve: P(score of a 1 > score of a 0), ties count 1/2."""
    positive = np.asarray(outcome) == 1
    ranks = pd.Series(np.asarray(probabilities)).rank(method="average").to_numpy()
    n_pos, n_neg = int(positive.sum()), int((~positive).sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError("need both outcomes")
    return float((ranks[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def standardized_differences(
    covariates: pd.DataFrame, matched: NDArray[np.bool_], weights: FloatArray
) -> pd.DataFrame:
    """Standardized mean differences, matched set vs all 2019 reporters.

    The target is every hospital in ``covariates``. Each SMD divides the
    difference in means by sqrt((var_target + var_matched) / 2), using the
    unweighted variances for both columns so "before" and "after" share a
    denominator.
    """
    target = covariates
    kept = covariates.loc[matched]
    denominator = np.sqrt((target.var(ddof=1) + kept.var(ddof=1)) / 2)
    before = (kept.mean() - target.mean()) / denominator
    after = (
        kept.mul(weights, axis=0).sum() / weights.sum() - target.mean()
    ) / denominator
    return pd.DataFrame({"SMD before": before, "SMD after": after})


@dataclass(frozen=True)
class IPWResult:
    """E2's weighted median, its interval and the diagnostics that gate it.

    Attributes
    ----------
    median
        Weighted median of d with its bootstrap interval.
    n_reporters, n_matched
        Hospitals with a usable 2019 score, and those also matched.
    weights
        Truncated weights of the matched hospitals (observed data).
    balance
        SMD of every covariate before and after weighting.
    ess
        Kish effective sample size of ``weights``.
    c_statistic
        Discrimination of the propensity model.
    balanced
        True when every weighted |SMD| is at most the plan's limit and
        ESS is at least the plan's share of the matched set.
    """

    median: BootstrapResult
    n_reporters: int
    n_matched: int
    weights: FloatArray
    balance: pd.DataFrame
    ess: float
    c_statistic: float
    balanced: bool

    def weight_summary(self) -> pd.Series:
        """Minimum, quartiles, maximum and the largest weight's share."""
        quantiles = np.quantile(self.weights, [0.0, 0.25, 0.5, 0.75, 1.0])
        return pd.Series(
            {
                "minimum": quantiles[0],
                "lower quartile": quantiles[1],
                "median": quantiles[2],
                "upper quartile": quantiles[3],
                "maximum": quantiles[4],
                "largest weight's share (%)": 100
                * self.weights.max()
                / self.weights.sum(),
            }
        )

    def reading(self, primary_median: float, config: AnalysisConfig) -> str:
        """Read the row as the plan specifies, or decline to."""
        if not self.balanced:
            return "not balanced, so not interpreted"
        text = (
            f"the weighted interval {threshold_reading(self.median.interval, config)}"
        )
        if (
            abs(self.median.estimate - primary_median)
            >= config.negligible_threshold_min
        ):
            text += (
                "; the weighted median differs from the primary median by "
                f"{config.negligible_threshold_min:.0f} minutes or more"
            )
        return text


def sparse_levels(
    covariates: pd.DataFrame, matched: NDArray[np.bool_], minimum: int
) -> dict[str, int]:
    """Covariate levels with fewer than ``minimum`` lost hospitals.

    Checks every level of each categorical covariate, including the
    reference level (rows where all of that covariate's indicators are 0),
    and both levels of critical access status. ``SPARSE_LEVEL_RULE`` is the
    plan-v2 deviation that sets ``minimum``.

    Returns
    -------
    dict
        Level name to its count of lost hospitals, for each level under
        ``minimum`` (empty when every level passes).
    """
    lost = ~np.asarray(matched)
    names = [str(column) for column in covariates.columns]
    groups: list[tuple[list[str], str]] = [
        ([c for c in names if c.startswith("tier: ")], f"tier: {REFERENCE_TIER}"),
        ([c for c in names if c.startswith("region: ")], f"region: {REFERENCE_REGION}"),
        (["critical access"], "not critical access"),
    ]
    counts: dict[str, int] = {}
    for columns, reference in groups:
        indicators = covariates[columns].to_numpy(dtype=bool)
        for column, values in zip(columns, indicators.T, strict=True):
            counts[column] = int((values & lost).sum())
        counts[reference] = int((~indicators.any(axis=1) & lost).sum())
    return {level: n for level, n in counts.items() if n < minimum}


def is_balanced(
    balance: pd.DataFrame, ess: float, n_matched: int, extension: ExtensionConfig
) -> bool:
    """Apply plan-v2's rule for whether the weighted row is interpreted.

    Every covariate's weighted |SMD| must be at most the plan's limit, and
    the effective sample size at least the plan's share of the matched set.
    """
    return bool(
        (balance["SMD after"].abs() <= extension.max_weighted_smd).all()
        and ess >= extension.min_ess_fraction * n_matched
    )


def _weighted_change_median(
    reporters: pd.DataFrame,
    config: AnalysisConfig,
    extension: ExtensionConfig,
) -> tuple[float, FloatArray, FloatArray, NDArray[np.bool_], pd.DataFrame]:
    covariates = propensity_covariates(reporters, config)
    matched = reporters["change_min"].notna().to_numpy()
    coef = fit_logistic(covariates.to_numpy(dtype=np.float64), matched.astype(float))
    probabilities = predict_logistic(covariates.to_numpy(dtype=np.float64), coef)
    weights = truncated_inverse_weights(
        probabilities[matched], extension.ipw_truncation_percentiles
    )
    change = reporters.loc[matched, "change_min"].to_numpy(dtype=np.float64)
    return weighted_median(change, weights), weights, probabilities, matched, covariates


def ipw_analysis(
    hospitals: pd.DataFrame, config: AnalysisConfig, extension: ExtensionConfig
) -> IPWResult:
    """Run E2 on the graded hospital table (one row per hospital).

    The reporters are hospitals with a usable 2019 score; the matched ones
    also have a 2025 score (so a change score). Each bootstrap resample
    draws reporters with replacement, refits the model, recomputes the
    truncation points and the weighted median.
    """
    reporters = hospitals.loc[hospitals["op18b_2019_min"].notna()].reset_index(
        drop=True
    )
    estimate, weights, probabilities, matched, covariates = _weighted_change_median(
        reporters, config, extension
    )
    too_sparse = sparse_levels(covariates, matched, SPARSE_LEVEL_RULE)
    if too_sparse:
        raise PropensityModelError(
            f"levels with fewer than {SPARSE_LEVEL_RULE} lost hospitals: {too_sparse}"
        )
    rng = task_rng(config.seed, "ipw")
    n = len(reporters)
    replicates = np.empty(extension.n_ipw_bootstrap)
    for b in range(extension.n_ipw_bootstrap):
        rows = rng.integers(0, n, size=n)
        resample = reporters.iloc[rows].reset_index(drop=True)
        replicates[b] = _weighted_change_median(resample, config, extension)[0]
    median = result_from_replicates(
        "weighted median(d)",
        estimate,
        replicates,
        level=config.ci_level,
        n_batches=config.n_mc_batches,
    )
    balance = standardized_differences(covariates, matched, weights)
    ess = kish_ess(weights)
    balanced = is_balanced(balance, ess, int(matched.sum()), extension)
    return IPWResult(
        median=median,
        n_reporters=n,
        n_matched=int(matched.sum()),
        weights=weights,
        balance=balance,
        ess=ess,
        c_statistic=c_statistic(probabilities, matched.astype(float)),
        balanced=balanced,
    )
