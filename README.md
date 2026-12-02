# Treated-and-released ED visit time at CMS-reporting hospitals, 2019 vs 2025

Final project for STA 556 (Data Science Workflows, Northern Arizona University, Fall 2026).

**Question.** Among hospitals that publicly reported CMS measure OP-18b for both calendar 2019 and calendar 2025, how much did a hospital's median emergency-department time for treated-and-released patients change?

**Status.** The data pipeline, attrition analysis and descriptive figures are done. The bootstrap estimate and the headline number go here once that section of the report is written. The analysis was pre-specified before any change score was computed: see [`ANALYSIS_PLAN.md`](ANALYSIS_PLAN.md) and the git tag [`plan-v1`](https://github.com/Naalu/cms-ed-visit-time-2019-2025/tree/plan-v1).

**Report:** [`docs/report/analysis.html`](docs/report/analysis.html) (one self-contained file; download it and open it in a browser, or view it on GitHub Pages once Pages is turned on for the `docs/` folder).

## Data

Four fixed releases of the CMS Provider Data Catalog hospital archive (U.S. government work, public domain). There is no patient-level information. The live CMS dataset is overwritten every quarter, so only archived releases are used.

| Release | Used for |
|---|---|
| 2026-11-12 | OP-18b for calendar 2025, hospital information, footnote text |
| 2021-01-27 | OP-18b for calendar 2019, hospital information, footnote text |
| 2019-10-31 | OP-18b for calendar 2018 (pre-period sensitivity check) |
| 2020-01-04 | ED volume tier for 2018 |

## How the data become the analysis table

```mermaid
flowchart LR
    A["CMS archive zips<br/>(4 releases)"] -->|"src/acquire.py<br/>verify windows + SHA-256"| B["data/raw/<br/>row extracts + manifest.json"]
    B -->|"src/clean.py<br/>parse CCN, scores,<br/>footnotes, tiers"| C[("SQLite<br/>(in memory)")]
    C -->|"sql/02_pivot_join.sql"| D["One row per hospital"]
    C -->|"sql/03_attrition.sql"| E["Attrition table"]
    D -->|"src/validate.py"| F["Matched pairs<br/>(analysis set)"]
    F --> G["Bootstrap, permutation,<br/>prediction"]
    G --> H["Report + figures"]
```

- **Raw data.** `src/acquire.py` downloads each archive zip, checks that the OP-18b collection window inside it is the one the plan expects, and writes the OP-18b and ED-volume rows (every column, every value as published) to `data/raw/`. `data/raw/manifest.json` records each archive's URL and SHA-256 and the checksum of every extract. These extracts are committed, so rendering the report never touches the network.
- **Cleaning.** Value rules live in Python (`src/clean.py`): a CCN must be exactly six digits or capital letters and is never padded; a score is usable only if it is a finite number above zero, and anything else keeps its reason ("Not Available", and so on); footnotes become sorted code lists. Each rule has its own test.
- **Joins.** The long table (one row per release, measure and hospital) is loaded into an in-memory SQLite database with primary keys, so a duplicate hospital within a release stops the pipeline. One SQL query pivots it to one row per hospital and joins the volume tier and hospital type.
- **Missing data.** The analysis uses hospitals with a usable score in both 2019 and 2025 (3,787 of 4,964 listed in either file). Nothing is imputed. A separate SQL query counts every hospital by its status in each year, and the report reconciles that count with the analysis table and compares the hospitals that dropped out with the ones that stayed.
- **Checks.** `src/validate.py` turns each assumption (unique CCNs, positive whole-minute scores, known tier labels, attrition totals) into a named pass/fail check. The report will not render if one fails.

## Reproduce

From the repository root, with [uv](https://docs.astral.sh/uv/) and [Quarto](https://quarto.org/) installed:

```bash
uv sync
uv run quarto render
```

This renders `report/analysis.qmd` to `docs/report/analysis.html` and also writes `figures/*.png` and `data/processed/analysis.csv`. It takes about 15 seconds with Python 3.12.3 and Quarto 1.11.9. Without uv: `pip install -r requirements.txt`, then `quarto render`.

To check the committed extracts against CMS again (this downloads about 70 MB of archives into `data/cache/`, which is not committed):

```bash
uv run python -m src.acquire            # verify only; refuses to overwrite anything that differs
uv run python -m src.acquire --update   # rewrite the extracts and manifest
```

## Repository layout

| Path | Contents |
|---|---|
| `ANALYSIS_PLAN.md` | Pre-specified estimand, rules and methods (tag `plan-v1`) |
| `data/raw/` | Committed CMS extracts and `manifest.json` |
| `data/processed/` | `analysis.csv`, one row per matched hospital (written by the render) |
| `sql/` | Staging schema, pivot/join, attrition |
| `src/` | `config`, `acquire`, `clean`, `validate`, `describe`, `plots` |
| `tests/` | pytest suite, one file per module |
| `report/` | Quarto source |
| `docs/` | Rendered report |
| `figures/` | PNG figures written by the render |

## Tests and CI

`uv run pytest` runs the test suite (under 10 seconds). Expected values in the tests are worked out by hand from small synthetic tables, not copied from the code's output. GitHub Actions runs Ruff (lint and format), mypy and pytest on every push.

---

Karl (Chris) Reger · Python, SQLite, pandas, NumPy, matplotlib, Quarto · public CMS data, no patient-level data
