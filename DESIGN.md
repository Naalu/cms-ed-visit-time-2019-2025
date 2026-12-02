# Design notes

This file explains how the code is organized and why, and which tools were chosen over which alternatives. The statistical choices are argued in the report (section 5.5, "Why these methods"); this file is about the software.

## Shape of the pipeline

```
CMS archive zips ─ acquire ─▶ data/raw/*.csv + manifest.json
                                   │
                         clean (Python value rules)
                                   │
                    SQLite in memory (sql/01_stage.sql)
                     │                         │
        sql/02_pivot_join.sql          sql/03_attrition.sql
        one row per hospital           counts by status in each year
                     │                         │
                     └──── validate (named checks; render stops on failure)
                                   │
          describe · inference (resample) · predict · plots
                                   │
                          report/analysis.qmd ─▶ docs/report/analysis.html
```

`pipeline` runs the same path from the raw extracts through `validate` and the primary analysis from the command line, without Quarto; `animate` builds the three GIFs from the matched pairs once, and the report embeds the committed files.

Each stage has a fixed contract:

| Stage | Input | Output | Guarantee |
|---|---|---|---|
| `acquire` | Archive listing and zips from data.cms.gov | `data/raw/*.csv`, `manifest.json` | Collection windows match the plan; extracts are byte-identical on re-run, or the run refuses to overwrite them |
| `clean` | Raw extracts, read as text | `measure_values`, `hospital_info` tables | CCNs are exactly six characters; every unusable score keeps its reason; footnotes are sorted code lists |
| SQL | Staged tables with primary keys | Hospital table, attrition table | One row per CCN; a duplicate CCN within a release is a constraint error, not a silent overwrite |
| `validate` | Hospital and attrition tables | `ValidationReport` | Every named check passes, or the report does not render |
| `inference` | Matched pairs and `AnalysisConfig` | Frozen result objects | Same seed, same numbers, regardless of the order analyses run in |
| `plots` | Result objects and a `Theme` | matplotlib `Figure` | No computation that the tables do not also use |

## Modules

| Module | Job | Main pieces |
|---|---|---|
| `config` | Every setting in one place | `AnalysisConfig`, `DataSourceConfig`, `SnapshotSpec` (frozen dataclasses) |
| `acquire` | Download, verify and extract the four CMS releases | `CmsArchiveClient`, `extract_snapshot`, `acquire_all` |
| `clean` | Value rules, SQLite staging, the analysis table | `parse_score`, `standardize_ccn`, `build_staged_data`, `StagedData` |
| `validate` | Assumption checks the data can confirm | `validate_analysis_table` → `ValidationReport` |
| `describe` | Descriptive tables and the facts behind the report's sentences | `reporting_groups`, `selection_facts`, `link_lost_by_address`, `display_table` |
| `resample` | Generic bootstrap and permutation machinery | `bootstrap`, `bootstrap_difference`, `permutation_test`, `task_rng`, `BootstrapResult` |
| `inference` | The plan's analyses: who enters each one, and how it is read | `primary_analysis`, `tier_contrast`, `sensitivity_rows`, `threshold_reading` |
| `predict` | Secondary, ungraded prediction analysis | `Predictor` protocol, `LeastSquaresModel`, two baselines, `grouped_folds`, `cross_validate` → `CVResult` |
| `plots` | One function per figure, one shared theme | `Theme`, `plot_*`, `save_figure` |
| `animate` | The three teaching GIFs, built once and committed | `bootstrap_frames`, `permutation_frames`, `cv_frames`, `write_gif` |
| `pipeline` | Command-line run of the pipeline and primary analysis, without Quarto | `run` → `PipelineSummary`, `main` |

### Post-grade extensions (plan-v2)

These modules serve `report/extensions.qmd` only; the graded report imports none of them. The 2021 and 2023 releases are configured in `EXTENSION_SNAPSHOTS` with their own roles and live in `data/extensions/raw/` with their own manifest, so the graded pipeline never reads them and the graded manifest is never rewritten. CI fails if the graded report source, analysis table, figures, animations or raw data differ from the `resubmitted` tag.

| Module | Job | Main pieces |
|---|---|---|
| `trajectory` | E1: the five-year panel and its trajectory | `staged_op18b_scores`, `trajectory_table`, `trajectory_bootstrap` → `TrajectoryResult`, the two readings |
| `ipw` | E2: inverse-probability-weighted median with balance checks | `fit_logistic` (Newton's method), `weighted_median`, `ipw_analysis` → `IPWResult` |
| `coverage` | E3: coverage simulation, run once and committed | `simulate_intervals`, `summarize_coverage`, `clopper_pearson`, `main` |
| `extension_plots` | The extension page's figures, in the graded theme | `plot_trajectory`, `plot_balance`, `plot_coverage` |

`acquire --extensions` and `acquire --list-new` (E4) extend the existing command, and `resample.bootstrap_rows` resamples hospitals with several values each (a hospital's five years stay together).

`resample` knows nothing about hospitals and `inference` knows nothing about resampling internals. That split keeps the statistics testable against textbook answers (exact enumeration, closed-form standard errors) and keeps the population rules (which hospitals enter the tier contrast, what row C drops) in one place where they can be tested on small hand-made tables.

## Classes and functions

The rule: a class when there is state, or when a bundle of values always travels together; a plain function for every transformation and statistic.

- **Frozen dataclasses for settings and results.** `AnalysisConfig` replaces module-level constants, so a test can run the real code with B = 400 instead of 10,000 by passing a different config. `BootstrapResult`, `PermutationResult`, `PrimaryResult` and `ValidationReport` bundle an estimate with its replicates, interval and Monte Carlo summary; tables and figures read the same object, so each number is computed once.
- **Classes with behaviour where state is real.** `CmsArchiveClient` holds an HTTP session, a base URL and a cache directory, which its listing, download and verification methods share. The prediction models (`LeastSquaresModel`, `TrainingMedianModel`, `NationalShiftModel`) are fitted objects: fitting creates coefficients, fill values and a condition number. They share a `typing.Protocol`, `Predictor`, so `cross_validate` accepts any of them.
- **Everything else is a function.** Cleaning and statistics have no state; wrapping them in classes would add ceremony and make them harder to test.

## Randomness

Every random step takes its own `numpy.random.Generator`. `resample.task_rng(seed, task)` builds it from `SeedSequence(seed, spawn_key=(crc32(task),))`, so a stream depends only on the project seed and the task's name. Adding an analysis, reordering the report, or rendering an animation cannot change a reported number. A test checks that using one stream leaves another unchanged.

## Offline, reproducible render

- The report reads only committed files. The network is touched only by `python -m src.acquire`, which verifies the committed extracts against CMS and refuses to overwrite anything that differs unless run with `--update`.
- Raw extracts are checked against `manifest.json` checksums on every render (a warning, so the report still shows the problem) and in CI (a failing test).
- `.gitattributes` marks `data/raw/**` as `-text`, so git never converts its line endings and a Windows checkout cannot break the checksums.
- The HTML is self-contained (`embed-resources: true`, MathML, Mermaid bundled), so it opens from any folder with no internet connection.

## Why the code is not an installed package

The report imports `from src.<module> import ...` with `execute-dir: project`, the course convention. Making `src/` an installable package would need `pip install -e .` in every environment, including the pip-only path a grader might use, and would add packaging metadata that does nothing for a single analysis. The cost is that scripts must run from the repository root, which the README says.

## Technology choices

| Choice | Alternatives | Why | Trade-off accepted |
|---|---|---|---|
| Archived CMS releases as the only source | Live CMS API | Permanent URLs, so every re-run sees the same data | Not "live"; the live dataset's metadata is recorded in the manifest only |
| CSV extracts committed to git | Parquet; no raw data in the repo | Readable and diffable, about 13 MB, and the raw data are preserved | Types are re-applied on read (everything is read as text first) |
| SQLite in memory | DuckDB; pandas merges only | Standard library, readable SQL for the pivot and attrition, and primary keys enforce uniqueness | DuckDB would be faster, which does not matter at 5,000 rows |
| uv with a lockfile, plus exported `requirements.txt` | pip only; conda | Exact, fast environments; CI installs with `--locked` | Two install paths to keep working |
| Quarto | Jupyter notebook | Computed inline values, one offline HTML file, GitHub Pages from `docs/` | Needs a Quarto install; the committed HTML is the fallback |
| matplotlib | seaborn; Plotly; Altair | Full control, PNGs for the README, one theme for every figure | No interactivity, which the question does not need |
| Mermaid for the pipeline diagram | A drawn image | Plain text in git; renders on GitHub and in Quarto | Limited styling |
| NumPy `lstsq` for the prediction models | statsmodels; scikit-learn; gradient boosting | Transparent, in course scope, and gives the condition number directly | No built-in standard errors (the state bootstrap covers that). Boosting was rejected: about 3,800 rows, a handful of features, and the question is persistence, not maximum accuracy |
| Ruff, mypy, pytest, GitHub Actions | No checks; tox or nox | Standard tools; lint, types and tests run on every push, and CI also renders the report and checks the figures are unchanged | Every module in `src/` passes mypy in strict mode; tests are checked with the standard settings, since strict typing of fixtures adds noise without catching bugs |

## Testing approach

Expected values in tests are worked out by hand or from theory before the code runs against them: exact enumeration of all 70 relabellings for the permutation test at n = 8, the closed-form plug-in SE for the bootstrap mean, binomial tables for the sign-test interval, hand-built hospital tables for every population rule. A test changes only when the test itself is shown to be wrong, and the commit message says why.
