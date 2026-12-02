"""Plan-v2 extension E1: OP-18b from 2018 to 2025 for the same hospitals.

The graded analysis compares two years. This module adds calendar 2021
and 2023 (from the plan-v2 releases) to the three graded years and follows
one panel of hospitals through all five. Everything here is specified in
ANALYSIS_PLAN.md, "Extensions after the course deadline (plan-v2)", E1:

* the panel is the primary matched set restricted to hospitals with a
  usable score in all five years;
* levels, changes from 2019 and year-to-year steps all come from one set of
  hospital-level resamples, each hospital's five years drawn together;
* two readings are fixed in advance: when the change arrived (the share
  already present by 2021) and whether visit time is still moving since
  2023.

The graded pipeline never imports this module.
"""

from __future__ import annotations

import dataclasses
import itertools
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.clean import DataRuleError, load_raw_extracts, stage_measures
from src.config import (
    EXTENSION_SNAPSHOTS,
    AnalysisConfig,
    DataSourceConfig,
    ExtensionConfig,
    SnapshotRole,
)
from src.resample import (
    BootstrapResult,
    FloatArray,
    RowStatistic,
    bootstrap_rows,
    result_from_replicates,
    task_rng,
)

YEAR_ROLES: dict[int, SnapshotRole] = {
    2018: SnapshotRole.PRE_2018,
    2019: SnapshotRole.OUTCOME_2019,
    2021: SnapshotRole.OUTCOME_2021,
    2023: SnapshotRole.OUTCOME_2023,
    2025: SnapshotRole.OUTCOME_2025,
}
"""Calendar year of OP-18b data -> the release it comes from."""

YEARS: tuple[int, ...] = tuple(YEAR_ROLES)
BASE_YEAR = 2019
EARLY_YEAR = 2021
"""E1's "when did the change arrive" reading splits the period here."""


def year_column(year: int) -> str:
    """Name of the OP-18b column for ``year`` in the trajectory table."""
    return f"op18b_{year}_min"


def staged_op18b_scores(
    config: AnalysisConfig, extension: ExtensionConfig
) -> pd.DataFrame:
    """Every OP-18b row of the five releases, with the graded value rules.

    Returns
    -------
    pandas.DataFrame
        One row per (year, CCN) listed in that year's OP-18b file, with
        ``score_min`` (NaN when unusable) and canonical ``footnote_codes``.

    Raises
    ------
    DataRuleError
        If a CCN appears more than once in one release (the graded
        pipeline enforces the same rule with a SQLite primary key).
    """
    graded, _ = load_raw_extracts(config, DataSourceConfig())
    added, _ = load_raw_extracts(
        dataclasses.replace(config, raw_dir=extension.raw_dir),
        DataSourceConfig(snapshots=EXTENSION_SNAPSHOTS),
    )
    wanted = set(YEAR_ROLES.values())
    op18b_only = {
        role: frame.loc[frame["measure_id"].eq("OP_18b")]
        for role, frame in {**graded, **added}.items()
        if role in wanted
    }
    staged = stage_measures(op18b_only, config)
    duplicated = staged.duplicated(["role", "ccn"])
    if duplicated.any():
        examples = staged.loc[duplicated, ["role", "ccn"]].head(3).to_dict("records")
        raise DataRuleError(f"a CCN appears twice in one release: {examples}")
    year_of = {role.value: year for year, role in YEAR_ROLES.items()}
    return pd.DataFrame(
        {
            "year": staged["role"].map(year_of).astype(int),
            "ccn": staged["ccn"],
            "score_min": staged["score_min"],
            "footnote_codes": staged["footnote_codes"],
        }
    ).reset_index(drop=True)


def trajectory_table(matched: pd.DataFrame, scores: pd.DataFrame) -> pd.DataFrame:
    """Add each matched hospital's five OP-18b values and its panel status.

    Parameters
    ----------
    matched
        The graded matched pairs (one row per hospital).
    scores
        Output of ``staged_op18b_scores``.

    Raises
    ------
    DataRuleError
        If the 2018, 2019 or 2025 values staged here differ from the graded
        pipeline's, which would mean the two read the data differently.
    """
    # pivot (not pivot_table) raises on a duplicate (ccn, year) instead of
    # averaging it away.
    wide = scores.pivot(index="ccn", columns="year", values="score_min")  # noqa: PD010
    wide = wide.reindex(columns=list(YEARS))
    wide.columns = [year_column(year) for year in YEARS]
    keep = ["ccn", "state", "tier_2018", "is_critical_access", "change_min"]
    graded_years = [year_column(year) for year in (2018, 2019, 2025)]
    table = matched[keep + graded_years].merge(
        wide, left_on="ccn", right_index=True, how="left", suffixes=("", "_staged")
    )
    for column in graded_years:
        if not table[column].equals(table[f"{column}_staged"]):
            raise DataRuleError(f"{column} differs from the graded pipeline")
    table = table.drop(columns=[f"{c}_staged" for c in graded_years])
    table = table[keep + [year_column(year) for year in YEARS]]
    table["in_panel"] = table[[year_column(year) for year in YEARS]].notna().all(axis=1)
    return table


def all_reporter_medians(scores: pd.DataFrame) -> pd.DataFrame:
    """Each year's median among every hospital with a usable score that year.

    This line has no panel requirement, so it shows what requiring five
    years of data does to the picture.
    """
    usable = scores.loc[scores["score_min"].notna()]
    grouped = usable.groupby("year")["score_min"]
    return pd.DataFrame(
        {"hospitals": grouped.size(), "median (min)": grouped.median()}
    ).reindex(list(YEARS))


def panel_attrition(table: pd.DataFrame, scores: pd.DataFrame) -> pd.DataFrame:
    """Count matched hospitals without a usable score, by year and reason.

    Matched hospitals are usable in 2019 and 2025 by definition, so only
    2018, 2021 and 2023 can remove a hospital from the panel. Statuses
    follow the graded attrition table: "not listed" (absent from that
    year's file) or "not available" (listed, no usable score), the latter
    split by CMS footnote codes.
    """
    rows = []
    for year in YEARS:
        if year in (BASE_YEAR, 2025):
            continue
        listed = scores.loc[scores["year"].eq(year)].set_index("ccn")
        missing = table.loc[table[year_column(year)].isna(), "ccn"]
        in_file = missing.isin(listed.index)
        rows.append(
            pd.DataFrame(
                {
                    "year": year,
                    "status": "not listed",
                    "footnote codes": "",
                    "hospitals": int((~in_file).sum()),
                },
                index=[0],
            )
        )
        codes = listed.loc[missing[in_file], "footnote_codes"].fillna("")
        for code_text, count in codes.value_counts().sort_index().items():
            rows.append(
                pd.DataFrame(
                    {
                        "year": year,
                        "status": "not available",
                        "footnote codes": code_text or "none",
                        "hospitals": int(count),
                    },
                    index=[0],
                )
            )
    out = pd.concat(rows, ignore_index=True)
    return out.loc[out["hospitals"] > 0].reset_index(drop=True)


def selection_comparison(table: pd.DataFrame, config: AnalysisConfig) -> pd.DataFrame:
    """Compare the panel with the whole matched set on the plan's traits."""

    def describe(frame: pd.DataFrame) -> dict[str, float]:
        tier = frame["tier_2018"].fillna("no 2018 record")
        out = {
            "hospitals": float(len(frame)),
            "median 2019 OP-18b (min)": float(frame[year_column(2019)].median()),
            "median change 2019 to 2025 (min)": float(frame["change_min"].median()),
            "critical access (%)": 100 * float(frame["is_critical_access"].mean()),
        }
        for level in (*config.tier_levels, "not available", "no 2018 record"):
            out[f"2018 tier {level} (%)"] = 100 * float(tier.eq(level).mean())
        return out

    return pd.DataFrame(
        {
            "matched set": describe(table),
            "five-year panel": describe(table.loc[table["in_panel"]]),
        }
    )


def early_share_reading(
    interval: tuple[float, float] | None, cutoffs: tuple[float, float]
) -> str:
    """Pre-specified reading of S, the share of the change present by 2021.

    ``None`` means S is undefined (the 2019-to-2025 median change was zero
    or negative in some resample), which reads as "cannot place".
    """
    low, high = cutoffs
    if interval is not None and interval[0] > high:
        return "most of the change had arrived by 2021"
    if interval is not None and interval[1] < low:
        return "most of the change came after 2021"
    return "the data cannot place when the change arrived"


def recent_step_reading(interval: tuple[float, float], negligible: float) -> str:
    """Pre-specified reading of the 2023-to-2025 step against the negligible band."""
    lower, upper = interval
    if -negligible <= lower and upper <= negligible:
        return "roughly flat since 2023"
    if lower > negligible:
        return "still rising"
    if upper < -negligible:
        return "falling"
    return "cannot tell"


@dataclass(frozen=True)
class TrajectoryResult:
    """E1's estimates, all from the same resamples of the panel.

    Attributes
    ----------
    n_panel
        Hospitals in the five-year panel.
    levels
        Median OP-18b in each year.
    changes
        Median of each hospital's change from 2019, for every other year.
    steps
        Median change between consecutive years, keyed (from, to).
    early_share
        S = median(2021 - 2019) / median(2025 - 2019), or None if undefined.
    early_reading, recent_reading
        The plan's two pre-specified readings.
    """

    n_panel: int
    levels: dict[int, BootstrapResult]
    changes: dict[int, BootstrapResult]
    steps: dict[tuple[int, int], BootstrapResult]
    early_share: BootstrapResult | None
    early_reading: str
    recent_reading: str

    def steps_frame(self) -> pd.DataFrame:
        """Return the steps with their intervals and the per-year rate of each."""
        records = []
        for (start, end), result in self.steps.items():
            span = end - start
            records.append(
                {
                    "from": start,
                    "to": end,
                    "years": span,
                    "median step (min)": result.estimate,
                    "lower": result.interval[0],
                    "upper": result.interval[1],
                    "per year (min)": result.estimate / span,
                    "per year lower": result.interval[0] / span,
                    "per year upper": result.interval[1] / span,
                }
            )
        return pd.DataFrame.from_records(records)

    def by_year_frame(self) -> pd.DataFrame:
        """Return the median level and median change from 2019 for each year."""
        records = []
        for year in YEARS:
            level = self.levels[year]
            change = self.changes.get(year)
            records.append(
                {
                    "year": year,
                    "median (min)": level.estimate,
                    "lower": level.interval[0],
                    "upper": level.interval[1],
                    "change from 2019 (min)": 0.0
                    if change is None
                    else change.estimate,
                    "change lower": np.nan if change is None else change.interval[0],
                    "change upper": np.nan if change is None else change.interval[1],
                }
            )
        return pd.DataFrame.from_records(records)

    def all_results(self) -> list[BootstrapResult]:
        """Return every bootstrap result, for the Monte Carlo error table."""
        results = [*self.levels.values(), *self.changes.values(), *self.steps.values()]
        if self.early_share is not None:
            results.append(self.early_share)
        return results


def _median_of_column(index: int) -> RowStatistic:
    def statistic(x: FloatArray) -> FloatArray:
        return np.median(x[:, :, index], axis=1)

    return statistic


def _median_of_difference(later: int, earlier: int) -> RowStatistic:
    def statistic(x: FloatArray) -> FloatArray:
        return np.median(x[:, :, later] - x[:, :, earlier], axis=1)

    return statistic


def trajectory_bootstrap(
    table: pd.DataFrame, config: AnalysisConfig, extension: ExtensionConfig
) -> TrajectoryResult:
    """Run E1 on the panel rows of ``table`` (see ``trajectory_table``)."""
    panel = table.loc[table["in_panel"]]
    values = panel[[year_column(year) for year in YEARS]].to_numpy(dtype=np.float64)
    position = {year: i for i, year in enumerate(YEARS)}
    pairs = list(itertools.pairwise(YEARS))
    statistics = {f"level {y}": _median_of_column(position[y]) for y in YEARS}
    statistics |= {
        f"change {y}": _median_of_difference(position[y], position[BASE_YEAR])
        for y in YEARS
        if y != BASE_YEAR
    }
    statistics |= {
        f"step {a}-{b}": _median_of_difference(position[b], position[a])
        for a, b in pairs
    }
    results = bootstrap_rows(
        values,
        statistics,
        n_bootstrap=config.n_bootstrap,
        rng=task_rng(config.seed, "trajectory"),
        level=config.ci_level,
        n_batches=config.n_mc_batches,
    )
    changes = {y: results[f"change {y}"] for y in YEARS if y != BASE_YEAR}
    early, whole = changes[EARLY_YEAR], changes[2025]
    early_share: BootstrapResult | None = None
    if whole.estimate > 0 and (whole.replicates > 0).all():
        early_share = result_from_replicates(
            f"S = median(d {EARLY_YEAR}) / median(d 2025)",
            early.estimate / whole.estimate,
            early.replicates / whole.replicates,
            level=config.ci_level,
            n_batches=config.n_mc_batches,
        )
    steps = {(a, b): results[f"step {a}-{b}"] for a, b in pairs}
    return TrajectoryResult(
        n_panel=len(panel),
        levels={y: results[f"level {y}"] for y in YEARS},
        changes=changes,
        steps=steps,
        early_share=early_share,
        early_reading=early_share_reading(
            None if early_share is None else early_share.interval,
            extension.early_share_cutoffs,
        ),
        recent_reading=recent_step_reading(
            steps[(2023, 2025)].interval, config.negligible_threshold_min
        ),
    )
