"""Check that a fresh render reproduced the committed figures and table.

Run after ``quarto render`` in CI. A PNG counts as reproduced when its
decoded pixels equal the committed file's pixels: the compressed bytes can
legitimately differ between machines (Pillow's zlib-ng chooses different
code paths on different CPUs) while the image is identical. The analysis
table is compared byte for byte. Exit status is 1 if anything differs.
"""

from __future__ import annotations

import io
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def committed_bytes(path: Path) -> bytes:
    """Return the file's contents as committed at HEAD."""
    return subprocess.run(
        ["git", "show", f"HEAD:{path.as_posix()}"],
        check=True,
        capture_output=True,
    ).stdout


def same_pixels(path: Path) -> tuple[bool, str]:
    """Compare a rendered PNG with the committed one, pixel by pixel."""
    with Image.open(io.BytesIO(committed_bytes(path))) as old_image:
        old = np.asarray(old_image.convert("RGBA"))
    with Image.open(path) as new_image:
        new = np.asarray(new_image.convert("RGBA"))
    if old.shape != new.shape:
        return False, f"size {old.shape[:2]} -> {new.shape[:2]}"
    changed = np.any(old != new, axis=-1)
    if not changed.any():
        return True, "pixels identical"
    largest = int(np.abs(old.astype(int) - new.astype(int)).max())
    return False, f"{changed.mean():.3%} of pixels differ (largest change {largest})"


def main() -> int:
    """Check every committed PNG in figures/ (and figures/extensions/) and the table."""
    failures = 0
    figures = Path("figures")
    for path in sorted([*figures.glob("*.png"), *figures.glob("extensions/*.png")]):
        try:
            ok, detail = same_pixels(path)
        except subprocess.CalledProcessError:
            ok, detail = False, "not committed at HEAD"
        failures += not ok
        print(f"{'ok  ' if ok else 'DIFF'} {path}: {detail}")
    table = Path("data/processed/analysis.csv")
    table_ok = table.read_bytes() == committed_bytes(table)
    failures += not table_ok
    print(f"{'ok  ' if table_ok else 'DIFF'} {table}: byte comparison")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
