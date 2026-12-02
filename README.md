# Treated-and-released ED visit time at CMS-reporting hospitals, 2019 vs 2025

> **Work in progress.** Final project for STA 556 (Northern Arizona University, Fall 2026). The headline result, figures, and rendered report will appear here once the analysis runs.

**Question.** Among hospitals that publicly reported CMS measure OP-18b for both calendar 2019 and calendar 2025, how much did a hospital's median emergency-department time for treated-and-released patients change?

The analysis was pre-specified before any outcome was computed: see [`ANALYSIS_PLAN.md`](ANALYSIS_PLAN.md) and the git tag `plan-v1`.

## Data

Public CMS Provider Data Catalog hospital archives (U.S. public domain). No patient-level data.

## Reproduce

```bash
uv sync
uv run python -m src.acquire        # optional: re-download and verify raw extracts
uv run quarto render report/analysis.qmd
```

A pip-only path (`pip install -r requirements.txt`) is also supported.

---

Karl (Chris) Reger · Python, SQLite, pandas, NumPy, matplotlib, Quarto
