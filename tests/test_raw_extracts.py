"""Integrity checks on the committed raw extracts (no network access).

These run in CI on every push, so a corrupted or hand-edited raw file, or a
line-ending conversion by git, fails the build instead of changing results.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
MANIFEST = json.loads((RAW_DIR / "manifest.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("entry", MANIFEST["extracts"], ids=lambda e: e["extract_file"])
def test_extract_checksum_matches_manifest(entry: dict[str, object]) -> None:
    path = RAW_DIR / str(entry["extract_file"])
    assert hashlib.sha256(path.read_bytes()).hexdigest() == entry["extract_sha256"]


def test_every_extract_in_data_raw_is_in_the_manifest() -> None:
    listed = {e["extract_file"] for e in MANIFEST["extracts"]}
    on_disk = {p.name for p in RAW_DIR.glob("*.csv")}
    assert on_disk == listed
