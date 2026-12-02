"""Descriptive summaries and table formatting for the report.

These functions only summarise; they make no inferential claims. Each
returns a DataFrame so the report can show it and the tests can check it.
``display_table`` is the one place that decides how tables look (no index
column, thousands separators, fixed decimals), so every table in the report
is formatted the same way.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping

import numpy as np
import pandas as pd
from pandas.io.formats.style import Styler

from src.config import AnalysisConfig

EN_DASH = "\u2013"  # shown for missing values in tables
MINUS = "\u2212"  # typographic minus for column labels
REH_TYPE = "Rural Emergency Hospital"
MATCHED_LABEL = "matched (usable both years)"
DROPPED_LABEL = "dropped (usable 2019, not 2025)"


def display_table(
    frame: pd.DataFrame,
    decimals: Mapping[str, int] | None = None,
    percent: tuple[str, ...] = (),
) -> Styler:
    """Format a table for the report: no index, thousands separators, set decimals.

    Parameters
    ----------
    frame
        Table to show.
    decimals
        Decimal places per column (default: integers get 0, floats get 1).
    percent
        Columns holding proportions in [0, 1], shown as percentages with 1
        decimal place (the plan's reporting precision).
    """
    decimals = dict(decimals or {})
    formats: dict[str, str | Callable[[object], str] | None] = {}
    for column in frame.columns:
        if column in percent:
            formats[column] = "{:.1%}"
        elif pd.api.types.is_integer_dtype(frame[column]):
            formats[column] = "{:,.0f}"
        elif pd.api.types.is_float_dtype(frame[column]):
            formats[column] = f"{{:,.{decimals.get(column, 1)}f}}"
    return frame.style.format(formats, na_rep=EN_DASH).hide(axis="index")


def attrition_summary(attrition: pd.DataFrame) -> pd.DataFrame:
    """Collapse the footnote-level attrition table to one row per status pair."""
    totals = attrition.groupby(["status_2019", "status_2025"])["n_hospitals"].sum()
    summary = totals.reset_index().sort_values(
        "n_hospitals", ascending=False, ignore_index=True
    )
    summary["share"] = summary["n_hospitals"] / summary["n_hospitals"].sum()
    return summary


def dropout_comparison(hospitals: pd.DataFrame, config: AnalysisConfig) -> pd.DataFrame:
    """Compare matched hospitals with those usable in 2019 but not in 2025.

    The dropouts' 2019 OP-18b shows the direction of selection. If they
    were slower in 2019 than the hospitals that stayed, the matched set
    under-represents slow EDs, and vice versa.

    Returns
    -------
    pandas.DataFrame
        One row per group. Columns: n, median and quartiles of 2019 OP-18b,
        share critical access, share low and very-high tier, and the number
        whose 2025 hospital type is Rural Emergency Hospital (a known reason
        a CCN leaves the main OP-18b file).
    """
    usable_2019 = hospitals["op18b_2019_min"].notna()
    usable_2025 = hospitals["op18b_2025_min"].notna()
    groups = {
        MATCHED_LABEL: usable_2019 & usable_2025,
        DROPPED_LABEL: usable_2019 & ~usable_2025,
    }
    low, very_high = "low", "very high"
    rows = []
    for label, mask in groups.items():
        subset = hospitals.loc[mask]
        baseline = subset["op18b_2019_min"]
        rows.append(
            {
                "group": label,
                "n": len(subset),
                "median 2019 (min)": baseline.median(),
                "Q1 2019": baseline.quantile(0.25),
                "Q3 2019": baseline.quantile(0.75),
                "critical access": subset["hospital_type"]
                .eq(config.critical_access_type)
                .mean(),
                "tier low": subset["tier_2018"].eq(low).mean(),
                "tier very high": subset["tier_2018"].eq(very_high).mean(),
                "now Rural Emergency Hospital": int(
                    subset["hospital_type_2025"].eq(REH_TYPE).sum()
                ),
            }
        )
    return pd.DataFrame(rows)


def baseline_gap_minutes(hospitals: pd.DataFrame, config: AnalysisConfig) -> float:
    """Median 2019 OP-18b of dropouts minus that of matched hospitals (minutes).

    Positive means the hospitals lost from the matched set were slower in
    2019 than the ones that stayed.
    """
    medians = dropout_comparison(hospitals, config).set_index("group")[
        "median 2019 (min)"
    ]
    return float(medians[DROPPED_LABEL] - medians[MATCHED_LABEL])


def year_summary(matched: pd.DataFrame) -> pd.DataFrame:
    """Median, quartiles and mean of OP-18b in each year, plus the change score."""
    columns = {
        "2019": "op18b_2019_min",
        "2025": "op18b_2025_min",
        f"change (2025 {MINUS} 2019)": "change_min",
    }
    rows = []
    for label, column in columns.items():
        values = matched[column].to_numpy(dtype=float)
        q1, median, q3 = np.quantile(values, [0.25, 0.5, 0.75])
        rows.append(
            {
                "quantity (min)": label,
                "n": len(values),
                "median": median,
                "Q1": q1,
                "Q3": q3,
                "mean": values.mean(),
                "SD": values.std(ddof=1),
            }
        )
    return pd.DataFrame(rows)


def tier_summary(matched: pd.DataFrame, config: AnalysisConfig) -> pd.DataFrame:
    """Median change and median abstraction sample size by 2018 volume tier."""
    order = [*config.tier_levels, "not available", "missing"]
    tier = matched["tier_2018"].fillna("missing")
    grouped = matched.assign(tier=tier).groupby("tier", observed=True)
    table = grouped.agg(
        n=("change_min", "size"),
        median_2019=("op18b_2019_min", "median"),
        median_2025=("op18b_2025_min", "median"),
        median_change=("change_min", "median"),
        median_sample_2025=("sample_2025", "median"),
    )
    table = table.reindex([t for t in order if t in table.index]).reset_index()
    return table.rename(
        columns={
            "tier": "2018 volume tier",
            "median_2019": "median 2019 (min)",
            "median_2025": "median 2025 (min)",
            "median_change": "median change (min)",
            "median_sample_2025": "median charts 2025",
        }
    )
