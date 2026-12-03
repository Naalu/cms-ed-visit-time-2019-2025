# Treated-and-released ED visit time at CMS-reporting hospitals, 2019 vs 2025

[![CI](https://github.com/Naalu/cms-ed-visit-time-2019-2025/actions/workflows/ci.yml/badge.svg)](https://github.com/Naalu/cms-ed-visit-time-2019-2025/actions/workflows/ci.yml)

> **Graded work and later additions.** This repository is my STA 556 final project (Data Science Workflows, Northern Arizona University, Fall 2026). The submission is preserved exactly at the git tag [`resubmitted`](https://github.com/Naalu/cms-ed-visit-time-2019-2025/tree/resubmitted), and everything from here down to "After the course" describes it. The section "After the course" and the files it lists were added after submission. CI fails if the graded report source, analysis table, figures, animations or raw data differ from the `resubmitted` tag.

**At the 3,787 hospitals that reported CMS measure OP-18b in both 2019 and 2025, the typical hospital's median emergency-department visit for patients treated and sent home was 15.0 minutes longer in 2025 than in 2019 (95% bootstrap interval 14.0 to 16.0), about 11.2% of its 2019 time.**

![Median change in OP-18b with 95% bootstrap intervals, overall and by 2018 ED volume tier](figures/r3_change_by_tier.png)

- **Size.** Well past a 5-minute change treated as negligible, and right at a 15-minute benchmark for a meaningful operational change. Both thresholds were fixed before any change was computed.
- **Breadth.** 64.6% of hospitals got slower by more than 5 minutes. Low-volume EDs changed least (median +10.0 minutes, against +19.0 to +21.0 in the other tiers).
- **Checks.** Resampling whole states instead of hospitals widens the interval to 12.0 to 17.5 minutes, with the same reading. The same pipeline gives +2.0 minutes for the single year from 2018 to 2019. Two time points cannot say whether the 2019 to 2025 change came gradually or all at once.
- **Benchmark, not a ranking.** A hospital's expected 2025 time is about 21.6 + 0.96 × its 2019 time. Out of sample, 80% of hospitals landed within −32.8 to +37.3 minutes of that value, and the band for the slowest fifth of hospitals is about twice as wide as for the fastest. That is close enough for a rough reference on one hospital, and too wide to rank hospitals.
- **Limits.** These are hospitals that kept reporting, the data say nothing about why times changed, and OP-18b leaves out admitted patients and the boarding that affects them.

**Report:** [read it online](https://naalu.github.io/cms-ed-visit-time-2019-2025/report/analysis.html), or open [`docs/report/analysis.html`](docs/report/analysis.html), one self-contained file that also works offline. The analysis was pre-specified before any change score was computed: see [`ANALYSIS_PLAN.md`](ANALYSIS_PLAN.md), the git tag [`plan-v1`](https://github.com/Naalu/cms-ed-visit-time-2019-2025/tree/plan-v1), and the plan's log of deviations.

## After the course: 2018 to 2025

Four post-grade extensions, pre-specified at the [`plan-v2`](https://github.com/Naalu/cms-ed-visit-time-2019-2025/tree/plan-v2) tag and kept apart from the graded analysis, which CI checks is unchanged. They are on their own page: [read it online](https://naalu.github.io/cms-ed-visit-time-2019-2025/report/extensions.html), or open [`docs/report/extensions.html`](docs/report/extensions.html).

![Median OP-18b each year from 2018 to 2025 in the five-year panel and among all reporting hospitals, and the panel's median change from 2019](figures/extensions/e1_trajectory.png)

- **When the change arrived.** In the 3,646 matched hospitals with data in all five years, the median change from 2019 was +14.0 minutes by 2021 and +15.0 by 2025, so most of it had arrived by 2021. The step from 2023 to 2025 (−2.0 minutes, interval −2.0 to −1.0) lies inside the negligible band.
- **Beyond the hospitals that kept reporting.** Weighting the matched set toward all 4,069 hospitals that reported in 2019 gives the same estimate, +15.0 minutes (14.0 to 16.0).
- **The interval method.** In a simulation, the percentile bootstrap and the sign-test interval behaved alike. On the whole-minute scores both cover the median more often than 95% of the time.
- **New releases.** `uv run python -m src.acquire --list-new` lists newer CMS releases without downloading anything; analyzing one would need a new tagged plan section first.

**Added after submission** (none of it is used by the graded report):

- `report/extensions.qmd`, rendered to `docs/report/extensions.html`
- `src/trajectory.py`, `src/ipw.py`, `src/coverage.py` and `src/extension_plots.py`, with their tests
- new functions in `src/acquire.py` (`--extensions`, `--list-new`), `src/config.py` (`EXTENSION_SNAPSHOTS`, `ExtensionConfig`) and `src/resample.py` (`bootstrap_rows`, `result_from_replicates`)
- `data/extensions/` (the 2021 and 2023 extracts and the simulation output) and `figures/extensions/`
- the plan-v2 section at the end of `ANALYSIS_PLAN.md`, the "Post-grade extensions" section of `DESIGN.md`, and the CI step that guards the graded files

## Reproduce

From the repository root, with [uv](https://docs.astral.sh/uv/) installed:

```bash
uv sync
uv run --group render quarto render
```

The second line installs Quarto 1.11.9 from PyPI into the project environment (the `render` dependency group, pinned in `uv.lock` with the Jupyter packages it uses), so no separate Quarto install is needed. The render reads only committed files, takes about 30 seconds, and writes `docs/report/analysis.html`, `figures/*.png` and `data/processed/analysis.csv`. Every random step uses seed 20261210 through named streams, so re-rendering reproduces every number, table and figure; CI re-renders on every push and checks that the figures match the committed ones pixel for pixel and the analysis table byte for byte. Without uv: `pip install -r requirements.txt`, then `quarto render`.

To run the pipeline and the primary analysis without Quarto (about two seconds; prints the headline and writes `data/processed/analysis.csv`):

```bash
uv run python -m src.pipeline
```

The three animations are built separately, since they take a minute and never change unless the code does: `uv run python -m src.animate`.

To check the committed extracts against CMS again (this downloads about 70 MB of archives into `data/cache/`, which is not committed):

```bash
uv run python -m src.acquire            # verify only; refuses to overwrite anything that differs
uv run python -m src.acquire --update   # rewrite the extracts and manifest
```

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
flowchart TB
    A["CMS archive zips<br/>(4 releases)"] -->|"src/acquire.py<br/>verify windows + SHA-256"| B["data/raw/<br/>row extracts + manifest.json"]
    B -->|"src/clean.py<br/>parse CCN, scores,<br/>footnotes, tiers"| C[("SQLite<br/>(in memory)")]
    C -->|"sql/02_pivot_join.sql"| D["One row per hospital"]
    C -->|"sql/03_attrition.sql"| E["Attrition table"]
    D -->|"src/validate.py"| F["Matched pairs<br/>(analysis set)"]
    E -->|"reconciled in validate"| F
    F --> G["Bootstrap, permutation,<br/>prediction"]
    G --> H["Report + figures"]
```

- **Raw data.** `src/acquire.py` downloads each archive zip, checks that the OP-18b collection window inside it is the one the plan expects, and writes the OP-18b and ED-volume rows (every column, every value as published) to `data/raw/`, with the hospital-information and footnote files copied whole. `data/raw/manifest.json` records each archive's URL and SHA-256 and the checksum of every extract.
- **Cleaning.** Value rules live in Python (`src/clean.py`): a CCN must be exactly six digits or capital letters and is never padded; a score is usable only if it is a finite number above zero, and anything else keeps its reason ("Not Available", and so on); footnotes become sorted code lists. Each rule has its own test.
- **Joins.** The long table (one row per release, measure and hospital) is loaded into an in-memory SQLite database with primary keys, so a duplicate hospital within a release stops the pipeline. One SQL query pivots it to one row per hospital and joins the volume tier and hospital type.
- **Missing data.** The analysis uses hospitals with a usable score in both 2019 and 2025 (3,787 of 4,964 listed in either file). Nothing is imputed. A separate SQL query counts every hospital by its status in each year; the report reconciles that count with the analysis table and compares the hospitals that left and joined with the ones that stayed.
- **Checks.** `src/validate.py` turns each assumption (unique CCNs, positive whole-minute scores, known tier labels, attrition totals) into a named pass/fail check. The report will not render if one fails.

## Methods in one paragraph

The estimand is the median of each hospital's own change, d = 2025 − 2019. Its interval comes from a paired bootstrap (10,000 resamples of hospitals, percentile interval, Monte Carlo error from 10 batches), cross-checked with a distribution-free sign-test interval. One pre-specified contrast, very-high- vs low-volume EDs, gets a within-tier bootstrap interval and a permutation test. Sensitivity rows drop critical access hospitals, shortened collection periods and small chart samples, and rerun the pipeline on 2018 to 2019. A secondary, ungraded section predicts 2025 from history with state-grouped cross-validation. Section 5.5 of the report explains each choice against the alternatives.

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="https://raw.githubusercontent.com/Naalu/cms-ed-visit-time-2019-2025/main/figures/animations/a1_bootstrap.png">
  <img src="figures/animations/a1_bootstrap.gif" alt="Animation of the bootstrap: a grid of hospitals shaded by how often each is drawn in one resample, beside a histogram of resample medians building up around 15 minutes." width="720">
</picture>

*The bootstrap in motion: each resample draws 3,787 hospitals with replacement (about 37% are not picked at all), and each frame adds one or more resample medians to the histogram. The report also animates the permutation test and the cross-validation.*

## Repository layout

| Path | Contents |
|---|---|
| `ANALYSIS_PLAN.md` | Pre-specified estimand, rules and methods (tag `plan-v1`), the post-grade extensions (tag `plan-v2`), and a log of deviations for each |
| `DESIGN.md` | Stage contracts, module split, random streams, technology choices and trade-offs |
| `data/raw/` | Committed CMS extracts and `manifest.json` |
| `data/processed/` | `analysis.csv`, one row per matched hospital (written by the render) |
| `data/extensions/` | The 2021 and 2023 extracts with their own manifest, and the E3 simulation output |
| `sql/` | Staging schema, pivot/join, attrition |
| `src/` | `config`, `acquire`, `clean`, `validate`, `describe`, `resample`, `inference`, `predict`, `plots`, `animate`, `pipeline`; for the extensions, `trajectory`, `ipw`, `coverage`, `extension_plots` |
| `tests/` | pytest suite, one file per module |
| `report/` | Quarto source: `analysis.qmd` (graded) and `extensions.qmd` |
| `docs/` | Rendered pages |
| `figures/` | PNG figures written by the render; `figures/animations/` holds the three GIFs (built with `uv run python -m src.animate`, not at render) and a still of each |

## Tests and CI

`uv run pytest` runs about 270 tests in about 15 seconds. Expected values are worked out by hand or from theory before the code runs against them: exact enumeration for the permutation test, the closed-form plug-in SE for the bootstrap, exact binomial tables for the sign-test interval, and small hand-built hospital tables for every data rule. GitHub Actions runs Ruff (lint and format), mypy and pytest on every push, then renders the report from scratch and fails if any figure or the analysis table changes.

## How this project was built

I built this project with Claude, Anthropic's AI assistant, used as an agent with file, shell, and web access. Claude carried out much of the hands-on work: researching candidate datasets, drafting the analysis plan, writing code, tests, and figures, and drafting the report text. I set the direction and made the decisions: the scope and question, the practical thresholds, the analysis plan (fixed before any results were computed), and the project's working standards. Claude also ran independent AI reviews of the code and report at several checkpoints, which caught and helped correct several errors. I reviewed all code, documentation, and the report before pushing to GitHub, and I am responsible for the submission. The commits are under my name, and the commit history was produced in two long working sessions.

## License

The code is released under the [MIT License](LICENSE). The CMS data in `data/` are a U.S. government work in the public domain and are not covered by the license.

---

Karl (Chris) Reger · Python, SQLite, pandas, NumPy, matplotlib, Quarto · public CMS data, no patient-level data
