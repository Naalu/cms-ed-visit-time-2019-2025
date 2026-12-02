"""Descriptive summaries and table formatting for the report.

These functions only summarise; they make no inferential claims. Each
returns a DataFrame so the report can show it and the tests can check it.
``display_table`` is the one place that decides how tables look (no index
column, thousands separators, fixed decimals), so every table in the report
is formatted the same way.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd
from pandas.io.formats.style import Styler

from src.config import AnalysisConfig

EN_DASH = "\u2013"  # shown for missing values in tables
MINUS = "\u2212"  # typographic minus for column labels
MATCHED_LABEL = "matched (usable 2019 and 2025)"
LOST_LABEL = "lost (usable 2019 only)"
GAINED_LABEL = "gained (usable 2025 only)"
NEVER_LABEL = "never usable"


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


def not_available_codes(attrition: pd.DataFrame) -> pd.DataFrame:
    """Count footnote codes on hospital-years listed without a usable score.

    Each hospital contributes one hospital-year for 2019 and one for 2025.
    A hospital-year can carry several codes, so the shares can sum to more
    than one.

    Returns
    -------
    pandas.DataFrame
        Columns ``code``, ``hospital_years`` and ``share`` (of all
        not-available hospital-years), most common code first.
    """
    counts: dict[str, int] = {}
    total = 0
    for year in ("2019", "2025"):
        rows = attrition.loc[attrition[f"status_{year}"].eq("not available")]
        total += int(rows["n_hospitals"].sum())
        for codes, n in zip(
            rows[f"footnotes_{year}"], rows["n_hospitals"], strict=True
        ):
            for code in codes_in(pd.Series([codes])) - {"-"}:
                counts[code] = counts.get(code, 0) + int(n)
    table = pd.DataFrame(
        {"code": list(counts), "hospital_years": list(counts.values())}
    )
    table["share"] = table["hospital_years"] / total
    return table.sort_values(
        ["hospital_years", "code"], ascending=[False, True], ignore_index=True
    )


def count_type_changes(matched: pd.DataFrame) -> int:
    """Count matched hospitals whose CMS type differs between the two releases.

    Hospitals with no 2025 type on file are not counted as changes.
    """
    listed = matched["hospital_type_2025"].notna()
    return int(
        (matched["hospital_type"].ne(matched["hospital_type_2025"]) & listed).sum()
    )


def _group_masks(hospitals: pd.DataFrame) -> dict[str, pd.Series]:
    """Boolean masks for the four reporting groups, keyed by label."""
    usable_2019 = hospitals["op18b_2019_min"].notna()
    usable_2025 = hospitals["op18b_2025_min"].notna()
    return {
        MATCHED_LABEL: usable_2019 & usable_2025,
        LOST_LABEL: usable_2019 & ~usable_2025,
        GAINED_LABEL: ~usable_2019 & usable_2025,
        NEVER_LABEL: ~usable_2019 & ~usable_2025,
    }


def reporting_groups(hospitals: pd.DataFrame, config: AnalysisConfig) -> pd.DataFrame:
    """Split hospitals listed in either outcome file by when they had a usable score.

    Four groups, which partition the hospital table:

    * matched: usable in 2019 and 2025 (the analysis set);
    * lost: usable in 2019, not in 2025;
    * gained: usable in 2025, not in 2019;
    * never usable: listed, but usable in neither year.

    Returns
    -------
    pandas.DataFrame
        One row per group: n, median OP-18b in each year, share critical
        access, and share of the low and very-high volume tiers.
    """
    rows = []
    for label, mask in _group_masks(hospitals).items():
        subset = hospitals.loc[mask]
        rows.append(
            {
                "group": label,
                "n": len(subset),
                "median 2019 (min)": subset["op18b_2019_min"].median(),
                "median 2025 (min)": subset["op18b_2025_min"].median(),
                "critical access": subset["hospital_type"]
                .eq(config.critical_access_type)
                .mean(),
                "tier low": subset["tier_2018"].eq("low").mean(),
                "tier very high": subset["tier_2018"].eq("very high").mean(),
            }
        )
    return pd.DataFrame(rows)


def funnel_steps(hospitals: pd.DataFrame) -> list[tuple[str, int]]:
    """Return the attrition funnel counts (process figure P2), widest set first."""
    usable_2019 = hospitals["op18b_2019_min"].notna()
    listed_2025 = hospitals["in_file_2025"].eq(1)
    usable_2025 = hospitals["op18b_2025_min"].notna()
    return [
        ("Listed in the 2019 or 2025 file", len(hospitals)),
        ("Usable score in 2019", int(usable_2019.sum())),
        ("...and listed in the 2025 file", int((usable_2019 & listed_2025).sum())),
        ("...and usable in 2025 (matched)", int((usable_2019 & usable_2025).sum())),
    ]


def _address_key(info: pd.DataFrame) -> pd.Series:
    """Street address (letters and digits only, upper case) plus 5-digit ZIP."""
    street = info["address"].str.upper().str.replace(r"[^A-Z0-9]", "", regex=True)
    return street + "|" + info["zip_code"].str.strip().str[:5]


def link_lost_by_address(
    hospitals: pd.DataFrame,
    info_2019: pd.DataFrame,
    info_2025: pd.DataFrame,
) -> pd.DataFrame:
    """Find 'lost' hospitals that reappear in 2025 under a different CCN.

    A hospital that converts to critical access or Rural Emergency Hospital
    status gets a new CCN, so exact-CCN matching treats it as lost. This
    links each lost hospital that is absent from the 2025 OP-18b file to a
    2025 hospital with the same street address and ZIP code but a
    different CCN.

    The linkage is descriptive only. It is used to explain attrition and
    does not change the pre-specified analysis set (ANALYSIS_PLAN.md: CCNs
    are matched exactly).

    Parameters
    ----------
    hospitals
        Hospital table from ``clean.build_staged_data``.
    info_2019, info_2025
        Raw Hospital General Information extracts with standardized column
        names (``facility_id``, ``address``, ``zip_code``, ``hospital_type``).

    Returns
    -------
    pandas.DataFrame
        One row per linked pair: ``ccn`` (old), ``new_ccn``, ``new_type``,
        and ``new_ccn_usable_2025`` (whether the new CCN has a usable 2025
        score).
    """
    lost_unlisted = hospitals.loc[
        hospitals["op18b_2019_min"].notna() & hospitals["in_file_2025"].eq(0), ["ccn"]
    ]
    old = info_2019.assign(key=_address_key(info_2019))[["facility_id", "key"]]
    new = info_2025.assign(key=_address_key(info_2025))[
        ["facility_id", "key", "hospital_type"]
    ].rename(columns={"facility_id": "new_ccn", "hospital_type": "new_type"})
    linked = (
        lost_unlisted.merge(old, left_on="ccn", right_on="facility_id", how="inner")
        .merge(new, on="key", how="inner")
        .query("new_ccn != ccn")
    )
    usable_2025 = hospitals.loc[hospitals["op18b_2025_min"].notna(), "ccn"]
    linked = linked.assign(new_ccn_usable_2025=linked["new_ccn"].isin(usable_2025))
    return linked[["ccn", "new_ccn", "new_type", "new_ccn_usable_2025"]].reset_index(
        drop=True
    )


@dataclass(frozen=True)
class SelectionFacts:
    """Numbers behind the report's sentences about who is in the matched set.

    Every number in those sentences comes from here, so the text cannot drift
    away from the data.
    """

    n_matched: int
    n_lost: int
    n_gained: int
    n_never: int
    median_2019_all_usable: float
    median_2019_matched: float
    median_2019_lost: float
    median_2025_all_usable: float
    median_2025_matched: float
    median_2025_gained: float
    gained_share_critical_access: float
    lost_share_low_tier: float
    matched_share_low_tier: float
    n_lost_unlisted: int
    n_relinked: int
    n_links: int
    link_types: dict[str, int]
    n_relinked_usable_2025: int


def selection_facts(
    hospitals: pd.DataFrame, linked: pd.DataFrame, config: AnalysisConfig
) -> SelectionFacts:
    """Compute the facts the report states about selection into the matched set."""
    masks = _group_masks(hospitals)
    matched, lost, gained = masks[MATCHED_LABEL], masks[LOST_LABEL], masks[GAINED_LABEL]
    score_2019, score_2025 = hospitals["op18b_2019_min"], hospitals["op18b_2025_min"]
    low_tier = hospitals["tier_2018"].eq("low")
    critical_access = hospitals["hospital_type"].eq(config.critical_access_type)
    lost_unlisted = score_2019.notna() & hospitals["in_file_2025"].eq(0)
    usable_linked = linked.groupby("ccn")["new_ccn_usable_2025"].any()
    return SelectionFacts(
        n_matched=int(matched.sum()),
        n_lost=int(lost.sum()),
        n_gained=int(gained.sum()),
        n_never=int(masks[NEVER_LABEL].sum()),
        median_2019_all_usable=float(score_2019.median()),
        median_2019_matched=float(score_2019[matched].median()),
        median_2019_lost=float(score_2019[lost].median()),
        median_2025_all_usable=float(score_2025.median()),
        median_2025_matched=float(score_2025[matched].median()),
        median_2025_gained=float(score_2025[gained].median()),
        gained_share_critical_access=float(critical_access[gained].mean()),
        lost_share_low_tier=float(low_tier[lost].mean()),
        matched_share_low_tier=float(low_tier[matched].mean()),
        n_lost_unlisted=int(lost_unlisted.sum()),
        n_relinked=int(linked["ccn"].nunique()),
        n_links=len(linked),
        link_types={
            str(k): int(v) for k, v in linked["new_type"].value_counts().items()
        },
        n_relinked_usable_2025=int(usable_linked.sum()),
    )


def extreme_values(hospitals: pd.DataFrame, n: int = 5) -> pd.DataFrame:
    """List the largest OP-18b values in any year, without hospital identifiers.

    The plan keeps every usable score (no upper cap); this table makes the
    extreme ones visible instead of silently keeping or removing them.
    """
    in_matched = (
        hospitals["op18b_2019_min"].notna() & hospitals["op18b_2025_min"].notna()
    )
    frames = []
    for year in ("2018", "2019", "2025"):
        top = hospitals[f"op18b_{year}_min"].nlargest(n).index
        frames.append(
            pd.DataFrame(
                {
                    "year": year,
                    "OP-18b (min)": hospitals.loc[top, f"op18b_{year}_min"],
                    "footnotes": hospitals.loc[top, f"footnotes_{year}"],
                    "charts": hospitals.loc[top, f"sample_{year}"],
                    "in matched set": in_matched.loc[top],
                }
            )
        )
    table = pd.concat(frames, ignore_index=True)
    return table.sort_values(
        "OP-18b (min)", ascending=False, kind="stable", ignore_index=True
    ).head(n)


def footnote_glossary(
    codes: set[str], crosswalks: Mapping[str, pd.DataFrame]
) -> pd.DataFrame:
    """Official CMS text for each footnote code, one column per release.

    The text comes from the Footnote Crosswalk file shipped in each archive,
    so the report never paraphrases a code. Showing both releases side by
    side makes any change in a code's meaning visible.

    Parameters
    ----------
    codes
        Footnote codes to describe, as text (for example ``{"1", "19"}``).
    crosswalks
        Crosswalk extracts keyed by release date. The first column holds
        the code and the second the text, as CMS publishes them.

    Raises
    ------
    KeyError
        If a requested code is missing from every crosswalk.
    """
    table = pd.DataFrame({"code": sorted(codes, key=_code_sort_key)})
    for release, crosswalk in crosswalks.items():
        code_column, text_column = crosswalk.columns[:2]
        lookup = dict(
            zip(
                crosswalk[code_column].str.strip(),
                crosswalk[text_column],
                strict=True,
            )
        )
        table[f"CMS text ({release} release)"] = table["code"].map(lookup)
    text_columns = table.columns[1:]
    unknown = table.loc[table[text_columns].isna().all(axis=1), "code"].tolist()
    if unknown:
        raise KeyError(f"footnote codes not in any crosswalk: {unknown}")
    return table


def _code_sort_key(code: str) -> tuple[int, int | str]:
    """Sort numeric codes numerically, then any others as text."""
    return (0, int(code)) if code.isdigit() else (1, code)


def codes_in(footnote_lists: pd.Series) -> set[str]:
    """Every distinct code in a column of comma-separated code lists."""
    codes: set[str] = set()
    for text in footnote_lists.dropna():
        codes.update(code for code in str(text).split(",") if code.strip())
    return {code.strip() for code in codes}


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
