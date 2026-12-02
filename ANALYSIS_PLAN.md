# Analysis plan (pre-specified)

**Status.** This plan is fixed at git tag `plan-v1`, committed on 2026-12-02. No change score had been computed and no model had been fit at that point. Before tagging, the data were examined only for file names, column names, collection windows, row counts, counts of numeric values, and category labels. Any later departure from this plan is listed under "Deviations" at the end of this file and in the report.

**Author:** Karl (Chris) Reger. **Course:** STA 556, Fall 2026.

## Question and estimand

**Primary question.** Among hospitals that publicly reported CMS measure OP-18b for both calendar 2019 and calendar 2025, how much did a hospital's median emergency-department time for treated-and-released patients change?

**Estimand.** For hospital *i*, the change score is d_i = OP18b_i(2025) − OP18b_i(2019), in minutes.
- The target is the median of d in the process that generated these hospitals' changes. The matched hospitals are treated as a sample from that process.
- It is unweighted and measured at the hospital level, not the patient level.
- **Lead statistic: median(d)**, with mean(d) reported beside it. If the 10,000 bootstrap medians of d for the full matched sample take fewer than 5 distinct values, the mean leads and the median is reported beside it. This rule applies only to the primary estimate, not to T or to the sensitivity rows.
- The median relative change, median(d_i / OP18b_i(2019)), is reported as a descriptive figure only.

**Population.** Hospitals with a numeric OP-18b score in both the 2021-01-27 release (calendar 2019) and the 2026-11-12 release (calendar 2025). This is a complete-pairs analysis with no imputation. Attrition is reported by footnote code. Dropouts are compared with stayers on 2019 OP-18b, baseline volume tier, and hospital type.

## Data

All data come from CMS Provider Data Catalog hospital archive snapshots (U.S. public domain).

| Role | Release | OP-18b window | ED volume (EDV) window |
|---|---|---|---|
| 2025 outcome | 2026-11-12 | 2025-01-01 to 2025-12-31 | 2024 |
| 2019 outcome | 2021-01-27 | 2019-01-01 to 2019-12-31 | 2019 |
| 2018 values | 2019-10-31 | 2018-01-01 to 2018-12-31 | 2017 |
| Baseline volume tier | 2020-01-04 | 2018-04-01 to 2019-03-31 | **2018 (used)** |

**Rules for keys, scores, and footnotes**

- **Hospital key.** The unit is the hospital, identified by its CMS Certification Number (CCN).
  - CCNs are read as strings and kept at 6 characters, so leading zeros and letters are preserved.
  - If a CCN has more than one OP-18b row in a release, the pipeline stops with an error.
  - CCNs are matched exactly. Mergers and renumbering are not handled.
- **Numeric score.** A score counts as numeric if, after trimming whitespace, it parses as a finite number, whatever its footnote says.
  - A numeric score of 0 or less is invalid and treated as missing.
  - There is no upper cap. The five largest |d_i| values are reported without hospital names.
- **Footnotes.** The footnote field is split on commas into a set of integer codes. A hospital "has code 3" if 3 is in that set.
- **Hospital type.** Type, including critical access status, comes from the 2021-01-27 Hospital General Information file.
  - If a CCN is missing from that file, its 2026-11-12 type is used and the hospital is flagged.
  - Type changes after 2019 are counted but otherwise ignored.
- **Tier labels.** Labels are compared without regard to case.

## Practical thresholds

There is no established minimal important difference for ED length of stay. Both thresholds below were fixed before any change score was computed.

- **±5 minutes: negligible.** This is about 4% of the 2018–19 hospital median.
- **15 minutes: operational benchmark.** This is the conservative end of the pooled physician-in-triage effect, −21.9 min (95% CI −28.4 to −15.4; Devia Jaramillo et al., *BMC Emerg Med* 2025;25:25). It also falls within the range of risk-adjusted structural differences in OP-18b (Sun et al., *Ann Emerg Med* 2016;67:509–516).

The conclusion states where the interval lies relative to both thresholds.

## Primary analysis

**Paired bootstrap.** Resample hospitals with replacement, B = 10,000. Each hospital's two years are always resampled together.

**Estimates.** Report the 95% percentile interval and the bootstrap SE for median(d) and for mean(d).
- A median of an even number of values is the mean of the two middle values (`numpy.median`).
- Interval endpoints are `numpy.quantile(..., method="inverted_cdf")` at 0.025 and 0.975, so each endpoint is a value that actually occurred in the bootstrap.

**Monte Carlo error.** The 10,000 replicates are split into 10 consecutive blocks of 1,000.
- The Monte Carlo SE of the bootstrap SE is sd(10 block SEs) / √10.
- Each block's interval uses the same quantile method. For each endpoint, the report gives the number of blocks that reproduce it exactly.

**Code check.** The plug-in bootstrap SE of the mean is s·√((n−1)/n)/√n. The check passes if |SE_boot(mean) − s·√((n−1)/n)/√n| ÷ (s/√n) < 0.03.

**Seed.** 20261210. Independent random streams are spawned per task with `numpy.random.SeedSequence`.

## Secondary contrast (one, pre-specified)

**Statistic.** T = median(d | very-high-volume ED) − median(d | low-volume ED), in minutes, using the 2018 volume tier.

**Population.** Matched hospitals whose 2018 tier is "low" or "very high." Hospitals marked "not available," or missing from the 2020-01-04 release, are left out of the contrast and counted in the report.

**Bootstrap interval, reported first.** A 95% interval for T, computed by resampling within each tier at that tier's own size.

**Permutation test.**
- Tier labels are shuffled within the contrast subset, B = 10,000, so tier sizes stay fixed.
- Two-sided: a permuted T* counts as extreme if |T*| ≥ |T_obs| − 1e-9, which allows for the half-minute lattice.
- p = (1 + number extreme) / (B + 1).
- Null hypothesis: the two tiers have identical distributions of d. A small p can reflect a difference in spread as well as in location, so the claim about medians rests on the bootstrap interval.

**Other comparisons.** Row A repeats the bootstrap interval for T without critical access hospitals. It also reports a permutation p-value, labelled as a descriptive sensitivity result. No other p-values are pre-specified. Comparisons by ownership, hospital type, and state are exploratory and reported with intervals only.

## Sensitivity analyses (primary estimate recomputed)

| Row | Change | Status |
|---|---|---|
| A | Exclude critical access hospitals; recompute T as described above | Required |
| B | Pre-period comparison: the same pipeline applied to 2018 → 2019. Uses all hospitals numeric in both the 2019-10-31 and 2021-01-27 releases, whatever their 2025 status, and is also reported for the subset in the primary matched set. Covers one year and is not a null period | Required |
| C | Exclude hospitals with footnote code 3 in either year | If time allows |
| D | Require `sample` ≥ 100 in both years | If time allows |

## Secondary prediction analysis (may be deferred; not the graded method)

**Target.** OP18b(2025). With the 2019 value as a regressor, this is equivalent to predicting d.

**Models.**
- **B0:** the training-fold median of OP18b(2025).
- **B1:** OP18b(2019) plus the training-fold median of d.
- **M1:** least squares, a + b·OP18b(2019).
- **M2:** M1 plus:
  - OP18b(2018), with missing values filled by the training-fold mean, and an indicator for a missing 2018 value;
  - indicators for each 2018 tier level except "low" (the reference), with "not available" as its own level;
  - a critical access indicator.

**Evaluation.**
- 5-fold cross-validation grouped by state. States are assigned greedily, largest first and in seeded order, to balance hospital counts across folds. Out-of-fold errors are pooled.
- Ordinary 5-fold cross-validation is run once for comparison.
- MAE is the primary metric; RMSE is also reported. Both are in minutes.
- 95% intervals for MAE(B1) − MAE(M1), MAE(M1) − MAE(M2), and the slope b come from resampling states, with the same draws used for every model. Fitted models are held fixed, so these intervals reflect test-sample variation only.

**Reporting.**
- The README benchmark is M1's prediction with an empirical 80% out-of-fold interval.
- The report gives M2's condition number, computed on centered and scaled columns.

**Limits.** The predictions make no causal claim and are not used to rank hospitals. The slope b is attenuated by measurement noise in the 2019 value, so corr(2018, 2019) is reported as a rough reliability.

## Reporting precision

| Quantity | Precision |
|---|---|
| Minutes | 1 decimal place |
| Proportions | 1 decimal place, as percentages |
| Bootstrap SEs | 2 decimal places |
| p-values | 4 decimal places; written as p < 0.0001 when below that |

## Deviations

Everything above this heading is unchanged since the tag `plan-v1`. Changes and clarifications made afterwards are logged here, with the reason. None of them changes the primary estimand, the matched set, or a pre-specified method.

**Clarifications** (cases the plan did not cover)

1. **Hospitals with no 2018 tier in the prediction model (M2).** The plan gives "not available" its own tier indicator but does not say what to do with hospitals absent from the 2020-01-04 release (3 matched hospitals). They are grouped with "not available".
2. **Monte Carlo error of the mean's interval endpoints.** The plan's "number of batches that reproduce an endpoint exactly" is meaningful on the median's half-minute lattice but is always zero for the continuous mean. The report gives the mean's endpoint Monte Carlo SEs, sd(batch endpoints) / √10, instead.
3. **Threshold bands for the descriptive table.** A change of exactly ±15 minutes is counted in the "15 or more" band on both sides.

**Additions** (reported beside the plan's analyses, not in place of them)

1. A distribution-free sign-test (order-statistic) interval for median(d), as a cross-check on the bootstrap interval.
2. A descriptive address-and-ZIP linkage of lost hospitals to CCNs that appeared after 2019, to explain attrition. The analysis set still matches on CCN exactly.
3. Exploratory bootstrap intervals for median(d) within each 2018 tier, shown in the communication figure, with no p-values.
4. A table of the largest scores in any year, beside the plan's five largest |d_i|.
5. A bootstrap of median(d) that resamples whole states, to put a number on the clustering caveat. It widens the interval but does not change its reading against the thresholds.
6. In the prediction analysis, an interval for MAE(B0) − MAE(B1) beside the two the plan lists, and an 80% band within each 2019 quintile beside the overall band.
7. Three teaching animations (bootstrap, permutation test and cross-validation). The first two use their own random streams and the third replays the report's folds, so none can change a reported number.
8. Two appendix figures for the prediction analysis: the cross-validation folds on a state tile map, and calibration by decile of prediction with residuals against fitted values. Section 6 of the report gives the largest decile calibration gap for each model.

**Clarification on the slope interval.** The plan says fitted models are held fixed for the state-resampled intervals. That holds for the MAE differences. An interval for the slope b needs a refit on each draw of states, so the slope interval refits M1 on every draw.

**Corrected during the analysis** (the report now follows the plan)

1. An early draft applied the mean-leads rule to sensitivity row B. The plan applies it to the primary estimate only, so row B reports the median, with the mean beside it.
2. An early draft omitted the median relative change. It is now reported as a descriptive figure.

## Extensions after the course deadline (plan-v2)

This section was written and tagged `plan-v2` before any of the analyses below was run. Everything above it, the graded analysis, is unchanged. These extensions are exploratory additions for the portfolio; none of them changes the primary estimate or its reading.

**What was looked at before tagging.** Only the OP-18b and EDV collection windows and row counts of candidate CMS releases, to choose the releases for E1. No scores from those releases were read. The windows found:

| Release | OP-18b window | EDV window | Rows per measure |
|---|---|---|---|
| 2021-07-21 | 2019-10-01 to 2020-09-30 | 2019 | 4,729 |
| 2021-10-27 | 2020-07-01 to 2020-12-31 | 2019 | 4,718 |
| 2022-07-06 | 2020-10-01 to 2021-09-30 | 2020 | 4,706 |
| **2022-10-06** | **2021-01-01 to 2021-12-31** | 2020 | 4,708 |
| 2023-01-06 | 2021-04-01 to 2022-03-31 | 2021 | 4,711 |
| 2024-07-31 | 2022-10-01 to 2023-09-30 | 2022 | 4,657 |
| **2024-10-30** | **2023-01-01 to 2023-12-31** | 2022 | 4,647 |

### E1. Trajectory, 2018 to 2025

**Question.** Did the 2019-to-2025 change arrive early or late, and is visit time still rising, flat, or falling since 2023? The graded analysis has two time points and cannot tell.

**Data.** Two more releases, acquired and verified the same way as the others: 2022-10-06 (OP-18b for calendar 2021) and 2024-10-30 (calendar 2023). Each is the only release in the archive whose OP-18b window is that full calendar year; the releases around them report rolling twelve-month windows. Calendar 2020 is skipped: no release reports it as a full year (the 2021-10-27 release covers July to December 2020, after CMS's exemption of the first half). With the existing releases this gives calendar 2018, 2019, 2021, 2023 and 2025. The same value rules, footnote handling and CCN matching as the graded analysis apply. The EDV rows of the new releases are extracted and window-checked like the others but not used.

**Population.** Hospitals in the primary matched set with a usable score in all five years (the "panel"). Hospitals that converted to Rural Emergency Hospitals are not in the matched set (they have no 2025 OP-18b), so they cannot enter the panel. Reported beside the panel so selection is visible: its size; its 2019 median, 2018 tier mix and critical access share next to the matched set's; its 2019-to-2025 median change next to the primary estimate; and a second, clearly labelled line giving each year's median among every hospital with a usable score in that year's release. A panel attrition table counts, for each year, matched hospitals with no usable score, by footnote code.

**Estimates.** All from one set of 10,000 hospital-level resamples of the panel (stream "trajectory"), each resample keeping a hospital's five years together, so the intervals for levels, changes and steps describe the same draws. Intervals are 95% percentile intervals and pointwise. For each year: the median OP-18b, and the median of each hospital's change from 2019. For each consecutive pair of years: the median step, and the step divided by the number of years it spans (1, 2, 2 and 2). Medians of differences do not add up, so the steps will not sum to the 2019-to-2025 change, and the report says so. The figure uses a true time axis.

**Pre-specified readings.**

- *When the change arrived.* S = median(2021 − 2019) / median(2025 − 2019) in the panel, with its interval from the same resamples. If the interval lies above 2/3: "most of the change had arrived by 2021". Below 1/3: "most of the change came after 2021". Otherwise: "the data cannot place when the change arrived". If the denominator is zero or negative in any resample, S is reported as undefined and the third reading applies.
- *Since 2023.* The 2023-to-2025 step's interval read against the plan's 5-minute negligible band: entirely within ±5, "roughly flat since 2023"; entirely above +5, "still rising"; entirely below −5, "falling"; otherwise "cannot tell". The band was set for the six-year change; using it for a two-year step is a choice stated here, not a new threshold.

**Caveats stated with the results.** 2021 includes pandemic effects. A change between 2019 and 2021 cannot be dated within that two-year gap. Any change to OP-18b's definition between 2018 and 2025 listed in CMS's specification manuals is noted beside the figure.

### E2. Inverse-probability-weighted sensitivity row

**Question.** Does the +15-minute estimate hold beyond the hospitals that kept reporting?

**Estimand.** The median of d in a population with the covariate distribution of every hospital with a usable 2019 score, assuming that whether d is observed is ignorable given those covariates. Hospitals that closed have no d to recover, and some "lost" hospitals only changed CCN; the weights cannot address either.

**Method.**

- Among hospitals with a usable 2019 score (matched or lost), fit a logistic regression for being matched on: the 2019 value (centered) and its square; 2018 tier indicators ("low" as reference, "not available" and a missing tier as one level, as in M2); critical access status; and census region (the four Census Bureau regions, from state; Puerto Rico and other territories as a fifth level). Fitted by Newton's method in numpy, tested against a hand-checked example.
- Weight each matched hospital by 1 / fitted probability, truncated at the 1st and 99th percentiles of the matched hospitals' weights.
- Weighted median: the smallest d whose cumulative normalized weight reaches 0.5; if the cumulative weight equals 0.5 exactly at a value, the average of that value and the next distinct one.
- Interval: 2,000 resamples (stream "ipw") of all 2019 reporters, matched and lost; each resample refits the model, recomputes the truncation points and the weighted median. 95% percentile interval. 2,000 instead of 10,000 because each resample refits the model; the Monte Carlo error is reported so the effect of that choice is visible.

**Diagnostics reported.** Weight minimum, quartiles and maximum; the largest weight's share of the total; Kish effective sample size (ESS); the model's c-statistic; and the standardized mean difference (SMD) of every covariate between the matched set and all 2019 reporters, before and after weighting.

**Decision rule.** If any weighted |SMD| exceeds 0.1, or ESS is below half the matched set, the row is reported as "not balanced" and not interpreted. Otherwise the weighted median and its interval are read with the same threshold rule as the primary estimate. If the weighted median differs from the primary median by 5 minutes or more, that is reported as a sensitivity finding. In every case the primary estimate stands.

### E3. Coverage of the interval methods (simulation)

**Question.** On data shaped like these, how often do the percentile bootstrap and the sign-test interval for the median cover the true median, and how do they miss?

**Design.**

- Two populations, each treated as known:
  - P0: the 3,787 observed change scores. These lie on an integer lattice with many ties at the median, which can inflate coverage.
  - P1: each score plus U(−0.5, 0.5) noise, drawn once (stream "coverage population"), which removes the ties.
- From each population, 1,000 samples of 3,787 with replacement (stream "coverage"). In each sample, compute both intervals at 95%: the percentile bootstrap with B = 2,000 inner resamples, and the sign-test interval as in the graded analysis. An interval covers when lower ≤ population median ≤ upper.

**Reported for each method and population.**

- Coverage, with an exact binomial 95% interval.
- Misses below and above, separately.
- Mean width.
- The share of intervals with an endpoint exactly at the population median.

The two methods are compared on the same samples: the counts of samples covered by one method and not the other.

**Limits stated with the results.**

- With 1,000 samples, the Monte Carlo SE of a coverage near 95% is about 0.7 points, so only large differences can be seen.
- B = 2,000 makes each sample's percentile endpoints noisier than the report's 10,000.
- This independent-draws design cannot evaluate the state-clustered interval.

**How it runs.** As a separate command (`python -m src.coverage`), like the animations: its output table is committed, and the extensions page reads it. The render never recomputes it, and CI does not run it. The run time is recorded with the output.

### E4. Command to list newer CMS releases

`python -m src.acquire --list-new` lists the archive releases newer than the newest release the project uses, with their dates. It reads only the archive listing and does not download or change any data. It is tested against a mocked listing. A new release never triggers re-analysis: analyzing one requires a new, tagged plan section first.

### Keeping the graded analysis separate

- Work happens on a branch and is merged to `main` only after the course grade is posted.
- The new releases are configured in their own snapshot list with their own roles, so the graded pipeline never reads them. A test checks that the checksums of the four original extracts in the manifest are unchanged.
- Results go on a separate page, `report/extensions.qmd`, rendered to `docs/report/extensions.html`. It opens with a banner: "Post-grade extensions, pre-specified at the plan-v2 tag; not part of the graded submission."
- New figures go in `figures/extensions/`.
- A CI step fails if `report/analysis.qmd`, `data/processed/analysis.csv` or any graded figure differs from the `resubmitted` tag.
- The README links the new page under its own heading, below the graded headline.

### Rules for every extension

- Every extension is reported, whatever its result.
- Every resampling quantity reports Monte Carlo error from 10 batches, as in the graded analysis.
- The random streams are named here: "trajectory", "ipw", "coverage population" and "coverage".
- If an extension cannot be run as specified (for example, a release fails its window check or the propensity model does not converge), the page says so and what was done instead, and the change is logged as a deviation.

### Considered and not done

- **Errors-in-variables slope with 2018 as the instrument.** M1 is a prediction benchmark, for which the attenuated slope is the right one. Adjacent years share transient shocks, which pulls the IV slope toward OLS, while a persistent hospital component pushes it the other way. The net bias has no known sign, so the slope would not be a corrected estimate.
- **BCa interval for the median.** The five order statistics around the median of the 3,787 changes are all 15, so every leave-one-out median is 15. The jackknife acceleration is then 0/0 and the interval is undefined.
- **A scheduled GitHub Action to watch for releases.** CMS posts about four releases a year, and only one carries a new calendar year; the listing alone cannot tell which. A monthly issue would be noise most months, and GitHub disables scheduled workflows on repositories with no activity for 60 days. E4's command does the same check on demand.

### What will not change

The primary estimate, its interval and its reading; the matched set; the thresholds; every graded section's method.

### Deviations from plan-v2

1. **E2, sparse covariate levels merged (decided before any weighted estimate).** In the propensity model, a level with fewer than 20 lost hospitals joins an adjacent level. With k lost hospitals in a level, a resample contains none of them with probability about exp(−k); the level's coefficient then diverges and the fit fails. Over 2,000 resamples, a level with k = 7 fails at least once with probability about 0.84. Two levels were affected, judged from counts of hospitals by level and matched status only:
   - the territories (6 reporters, all in Puerto Rico; 3 matched, 3 lost) join the South, the nearest region;
   - the "very high" 2018 tier (687 reporters, 7 lost) joins "high" (611 reporters, 16 lost).

   After merging, the smallest count of lost hospitals in any level is 23.

2. **E3, two checks added after the results.** The simulated coverage on the jittered population came out below 95% for both methods. The sign test's coverage on a finite population can be computed exactly from two binomial probabilities, so the extensions page reports it beside the simulation for both populations (95.44% on the jittered population). A fresh simulation of the sign test alone (100,000 samples, stream "coverage sign check", `python -m src.coverage --sign-check 100000`) agrees with the exact value. Before it, a quick scratch check of 20,000 samples, not committed, gave 95.2%. The pre-specified simulation and its reported results are unchanged.

3. **E1, the specification-manual check was only partly done.** The plan promised to note any change to OP-18b's definition listed in CMS's specification manuals for 2018 to 2025. The page compares the measure's description in all five files and cites the measure steward's 2018 NQF submission (both from the graded report) and the CMS rule that removes OP-18 from 2028. The release notes of each manual version were not reviewed, and the page says so.

4. **E2, one diagnostic added after the results.** The page recomputes the squared 2019 value's weighted imbalance without the one 1,344-minute lost hospital, to explain why weighting barely moves that term. No estimate changes.
