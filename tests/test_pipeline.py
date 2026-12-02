"""End-to-end test of the command-line pipeline on the committed data."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.pipeline import main


def test_pipeline_writes_the_analysis_table_and_prints_the_result(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    status = main(["--bootstrap", "1000", "--output", str(tmp_path)])
    assert status == 0
    printed = capsys.readouterr().out
    table = pd.read_csv(tmp_path / "analysis.csv", dtype={"ccn": str})
    # The matched set and its median change are fixed by the committed data
    # and do not depend on the number of resamples.
    assert len(table) == 3_787
    assert table["change_min"].median() == 15.0
    assert "Matched pairs (usable in 2019 and 2025): 3,787" in printed
    assert "median(d): +15.0 minutes" in printed
    assert "all validation checks passed" in printed


def test_pipeline_flags_raw_extracts_that_differ_from_the_manifest(
    tmp_path: Path,
) -> None:
    import dataclasses
    import shutil

    from src.config import AnalysisConfig, DataSourceConfig
    from src.pipeline import run

    raw = tmp_path / "raw"
    shutil.copytree(AnalysisConfig().raw_dir, raw)
    # Change one letter in one hospital name: the file still parses, but its
    # checksum no longer matches the manifest.
    extract = sorted(raw.glob("hospital_general_info_*.csv"))[0]
    text = extract.read_bytes()
    assert b"HOSPITAL" in text
    extract.write_bytes(text.replace(b"HOSPITAL", b"HOSPITAl", 1))
    config = dataclasses.replace(
        AnalysisConfig(), raw_dir=raw, processed_dir=tmp_path, n_bootstrap=100
    )
    # The pipeline still runs (so the difference can be inspected), but it
    # must not report the data as verified.
    with pytest.warns(UserWarning, match="checksum differs"):
        summary = run(config, DataSourceConfig())
    assert not summary.ok
    assert any(extract.name in problem for problem in summary.manifest_problems)
    assert any("WARNING" in line for line in summary.lines())


def test_bootstrap_count_must_be_positive() -> None:
    with pytest.raises(SystemExit):
        main(["--bootstrap", "0"])
