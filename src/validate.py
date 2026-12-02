"""Explicit checks of the assumptions the analysis relies on.

Each assumption from ANALYSIS_PLAN.md that the data can confirm becomes one
named check with a pass/fail result and a short detail string. The report
shows the whole table, so a reader can see what was verified, not only that
the code ran. Assumptions the data cannot confirm are listed as
limitations in the report instead.

``check_manifest`` warns instead of raising. A checksum mismatch most
likely means git changed line endings on checkout. The report should still
render so the problem is visible, and CI's checksum test fails loudly
regardless.
"""

from __future__ import annotations

import hashlib
import json
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import AnalysisConfig


@dataclass(frozen=True)
class Check:
    """One named assumption check."""

    name: str
    passed: bool
    detail: str


@dataclass(frozen=True)
class ValidationReport:
    """The outcome of every assumption check on the analysis table."""

    checks: tuple[Check, ...]

    @property
    def all_passed(self) -> bool:
        """Whether every check passed."""
        return all(check.passed for check in self.checks)

    def to_frame(self) -> pd.DataFrame:
        """Return the checks as a table for the report."""
        return pd.DataFrame(
            {
                "check": [c.name for c in self.checks],
                "result": ["pass" if c.passed else "FAIL" for c in self.checks],
                "detail": [c.detail for c in self.checks],
            }
        )

    def raise_if_failed(self) -> None:
        """Stop the analysis if any check failed (rule violations are errors).

        Raises
        ------
        AssertionError
            Listing the failed checks.
        """
        failed = [c for c in self.checks if not c.passed]
        if failed:
            lines = "; ".join(f"{c.name}: {c.detail}" for c in failed)
            raise AssertionError(f"{len(failed)} validation check(s) failed: {lines}")


def check_manifest(raw_dir: Path) -> list[str]:
    """Compare committed extracts with their recorded checksums.

    Returns
    -------
    list of str
        Names of mismatched or missing files (empty when all match). A
        ``UserWarning`` is issued for each one.
    """
    manifest = json.loads((raw_dir / "manifest.json").read_text(encoding="utf-8"))
    problems = []
    for entry in manifest["extracts"]:
        path = raw_dir / entry["extract_file"]
        if not path.exists():
            problems.append(f"{entry['extract_file']} (missing)")
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != entry["extract_sha256"]:
            problems.append(f"{entry['extract_file']} (checksum differs)")
    for problem in problems:
        warnings.warn(f"raw extract mismatch: {problem}", stacklevel=2)
    return problems


def validate_analysis_table(
    hospitals: pd.DataFrame, attrition: pd.DataFrame, config: AnalysisConfig
) -> ValidationReport:
    """Check the assumptions the analysis makes about the hospital table.

    Parameters
    ----------
    hospitals
        Output of ``clean.build_staged_data(...).hospitals`` (one row per
        hospital listed in either outcome file).
    attrition
        Output of ``sql/03_attrition.sql``. It reads the same staged table
        with a separate query, so reconciling it with ``hospitals`` catches
        join fan-out or rows lost in the pivot; it cannot catch a parsing
        error, which both queries would share.
    config
        Supplies the expected matched count, its tolerance and the tier levels.
    """
    both = hospitals["op18b_2019_min"].notna() & hospitals["op18b_2025_min"].notna()
    n_matched = int(both.sum())
    expected = config.expected_matched_hospitals
    relative_gap = abs(n_matched - expected) / expected

    score_columns = ["op18b_2018_min", "op18b_2019_min", "op18b_2025_min"]
    # Flatten the three score columns and drop missing values. (DataFrame.stack
    # keeps NaN in pandas 3, which would make the range checks fail spuriously.)
    score_values = hospitals[score_columns].to_numpy(dtype=float).ravel()
    all_scores = pd.Series(score_values[~np.isnan(score_values)])
    allowed_tiers = {*config.tier_levels, "not available"}
    observed_tiers = set(hospitals["tier_2018"].dropna())
    integer_scores = bool((all_scores == all_scores.round()).all())
    attrition_total = int(attrition["n_hospitals"].sum())
    both_numeric = attrition["status_2019"].eq("numeric") & attrition["status_2025"].eq(
        "numeric"
    )
    attrition_matched = int(attrition.loc[both_numeric, "n_hospitals"].sum())

    checks = (
        Check(
            "CCN is unique",
            bool(hospitals["ccn"].is_unique),
            f"{hospitals['ccn'].nunique():,} distinct of {len(hospitals):,} rows",
        ),
        Check(
            "Usable scores are positive",
            bool((all_scores > 0).all()),
            f"minimum {all_scores.min():.0f} min across {len(all_scores):,} values",
        ),
        Check(
            "Scores are whole minutes",
            integer_scores,
            "half-minute lattice for medians follows from this",
        ),
        Check(
            "Tier labels are known",
            observed_tiers <= allowed_tiers,
            ", ".join(sorted(observed_tiers)),
        ),
        Check(
            "Hospital type present for every hospital",
            bool(hospitals["hospital_type"].notna().all()),
            f"{int(hospitals['type_from_2025'].sum()):,} use the 2025 type (flagged)",
        ),
        Check(
            "Matched count near the feasibility estimate",
            relative_gap <= config.matched_count_tolerance,
            f"{n_matched:,} matched vs {expected:,} expected "
            f"({relative_gap:.1%} gap, tolerance "
            f"{config.matched_count_tolerance:.0%})",
        ),
        Check(
            "Change score defined exactly for matched pairs",
            bool((hospitals["change_min"].notna() == both).all()),
            f"{int(hospitals['change_min'].notna().sum()):,} change scores",
        ),
        Check(
            "Attrition table accounts for every hospital",
            attrition_total == len(hospitals),
            f"{attrition_total:,} in attrition table, {len(hospitals):,} in "
            "hospital table",
        ),
        Check(
            "Attrition numeric/numeric cell equals matched count",
            attrition_matched == n_matched,
            f"{attrition_matched:,} vs {n_matched:,}",
        ),
    )
    return ValidationReport(checks=checks)
