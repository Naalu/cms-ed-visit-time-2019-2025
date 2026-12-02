"""Integrity checks on the committed raw extracts (no network access).

These run in CI on every push, so a corrupted or hand-edited raw file, or a
line-ending conversion by git, fails the build instead of changing results.
The graded extracts are also pinned to their checksums at submission, so
adding the plan-v2 releases cannot quietly rewrite the graded manifest.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
RAW_DIRS = {
    "graded": ROOT / "data" / "raw",
    "extensions": ROOT / "data" / "extensions" / "raw",
}

# SHA-256 of every graded extract as submitted (manifest at the `final` and
# `resubmitted` tags). These must never change.
GRADED_EXTRACT_SHA256 = dict(
    [
        (
            "timely_effective_care_outcome_2025_2026-11-12.csv",
            "b815b6f7cd74200cdcb1b1dddfd64ef49056e3516187ecbc121fa1855d11f6c5",
        ),
        (
            "hospital_general_info_2026-11-12.csv",
            "c8c2614bcfce6d54b4884cc0e2758cdf0415caa14ab56a00d20aa9356a6c9f03",
        ),
        (
            "footnote_crosswalk_2026-11-12.csv",
            "3c1c822f5ce58b2de4dbf35c2b5de4f37b5798aa7e41d58718e885de7d1ccc49",
        ),
        (
            "timely_effective_care_outcome_2019_2021-01-27.csv",
            "198ed708e3a59f436b631e71c712952bc9363abcad845d1ffbc6dacf9a80fc38",
        ),
        (
            "hospital_general_info_2021-01-27.csv",
            "50013d5e8be1f55002d0dff58e31dad9a9afd50909aab3d9021b91743de637c2",
        ),
        (
            "footnote_crosswalk_2021-01-27.csv",
            "5af0063b238c2bcb7a1219db27a8b25a61131ec3663cb21ea4cb77ecf0f4c5f3",
        ),
        (
            "timely_effective_care_pre_2018_2019-10-31.csv",
            "3b313114a8eb5f87d1b3590b0e420af86753e66d485b664ca68f4296eff72430",
        ),
        (
            "timely_effective_care_tier_2018_2020-01-04.csv",
            "a8086a7ffa4891c7559fbfff7bcad23d1b7cee8e6365922dae12c458515df02f",
        ),
    ]
)


def _manifest(raw_dir: Path) -> dict[str, Any]:
    manifest: dict[str, Any] = json.loads(
        (raw_dir / "manifest.json").read_text(encoding="utf-8")
    )
    return manifest


ENTRIES = [
    (name, entry)
    for name, raw_dir in RAW_DIRS.items()
    for entry in _manifest(raw_dir)["extracts"]
]


@pytest.mark.parametrize(
    ("which", "entry"), ENTRIES, ids=[e["extract_file"] for _, e in ENTRIES]
)
def test_extract_checksum_matches_manifest(
    which: str, entry: dict[str, object]
) -> None:
    path = RAW_DIRS[which] / str(entry["extract_file"])
    assert hashlib.sha256(path.read_bytes()).hexdigest() == entry["extract_sha256"]


@pytest.mark.parametrize("which", RAW_DIRS)
def test_every_extract_on_disk_is_in_its_manifest(which: str) -> None:
    raw_dir = RAW_DIRS[which]
    listed = {e["extract_file"] for e in _manifest(raw_dir)["extracts"]}
    on_disk = {p.name for p in raw_dir.glob("*.csv")}
    assert on_disk == listed


def test_graded_manifest_is_unchanged_since_submission() -> None:
    entries = _manifest(RAW_DIRS["graded"])["extracts"]
    recorded = {e["extract_file"]: e["extract_sha256"] for e in entries}
    assert recorded == GRADED_EXTRACT_SHA256
