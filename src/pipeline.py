"""Run the data pipeline and the primary analysis without Quarto.

``uv run python -m src.pipeline`` rebuilds the analysis table from the
committed raw extracts, runs every validation check, writes
``data/processed/analysis.csv`` and prints the headline result. It is the
quickest way to check that the pipeline works on a new machine, and the
same functions the report calls do all the work, so the numbers match the
report exactly.
"""

from __future__ import annotations

import argparse
import dataclasses
from pathlib import Path

from src.clean import build_staged_data, write_analysis_table
from src.config import AnalysisConfig, DataSourceConfig
from src.inference import PrimaryResult, primary_analysis, threshold_reading
from src.validate import check_manifest, validate_analysis_table


@dataclasses.dataclass(frozen=True)
class PipelineSummary:
    """What a pipeline run produced."""

    n_hospitals: int
    n_matched: int
    manifest_problems: list[str]
    analysis_csv: Path
    primary: PrimaryResult
    reading: str

    def lines(self) -> list[str]:
        """Human-readable summary, one item per line."""
        lead = self.primary.lead
        manifest = (
            "raw extracts match their checksums"
            if not self.manifest_problems
            else "raw extracts differ from the manifest: "
            + ", ".join(self.manifest_problems)
        )
        return [
            f"Hospitals listed in either outcome file: {self.n_hospitals:,}",
            f"Matched pairs (usable in 2019 and 2025): {self.n_matched:,}",
            f"Data check: {manifest}; all validation checks passed",
            f"Wrote {self.analysis_csv}",
            f"{lead.name}: {lead.estimate:+.1f} minutes "
            f"(95% interval {lead.interval[0]:+.1f} to {lead.interval[1]:+.1f}), "
            f"{self.reading}",
        ]


def run(config: AnalysisConfig, source: DataSourceConfig) -> PipelineSummary:
    """Build, validate and analyze; raise if any validation check fails."""
    manifest_problems = check_manifest(config.raw_dir)
    staged = build_staged_data(config, source)
    validate_analysis_table(
        staged.hospitals, staged.attrition, config
    ).raise_if_failed()
    analysis_csv = write_analysis_table(
        staged.matched, config.processed_dir / "analysis.csv"
    )
    primary = primary_analysis(staged.matched, config)
    return PipelineSummary(
        n_hospitals=len(staged.hospitals),
        n_matched=len(staged.matched),
        manifest_problems=manifest_problems,
        analysis_csv=analysis_csv,
        primary=primary,
        reading=threshold_reading(primary.lead.interval, config),
    )


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point: ``uv run python -m src.pipeline``."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--bootstrap",
        type=int,
        default=AnalysisConfig().n_bootstrap,
        help="bootstrap resamples (default: the plan's 10,000)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=AnalysisConfig().processed_dir,
        help="folder for analysis.csv (default: data/processed)",
    )
    args = parser.parse_args(argv)
    config = dataclasses.replace(
        AnalysisConfig(), n_bootstrap=args.bootstrap, processed_dir=args.output
    )
    for line in run(config, DataSourceConfig()).lines():
        print(line)


if __name__ == "__main__":
    main()
