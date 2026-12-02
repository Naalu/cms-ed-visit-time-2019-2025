"""End-to-end test of the command-line pipeline on the committed data."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.pipeline import main


def test_pipeline_writes_the_analysis_table_and_prints_the_result(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    main(["--bootstrap", "1000", "--output", str(tmp_path)])
    printed = capsys.readouterr().out
    table = pd.read_csv(tmp_path / "analysis.csv", dtype={"ccn": str})
    # The matched set and its median change are fixed by the committed data
    # and do not depend on the number of resamples.
    assert len(table) == 3_787
    assert table["change_min"].median() == 15.0
    assert "Matched pairs (usable in 2019 and 2025): 3,787" in printed
    assert "median(d): +15.0 minutes" in printed
    assert "all validation checks passed" in printed
