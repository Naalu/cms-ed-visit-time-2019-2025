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
