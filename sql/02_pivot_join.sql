-- 02_pivot_join.sql: long-to-wide pivot and joins -> one row per hospital.
--
-- Input:  measure_values (one row per release x measure x hospital) and
--         hospital_info (one row per release x hospital).
-- Output: one row per CCN that appears in the 2019 or 2025 OP-18b file,
--         with each year's OP-18b value, footnotes and sample size side by
--         side, the 2018 OP-18b value, the 2018 volume tier, and hospital
--         attributes. No rows are dropped here; the matched-pair filter is
--         applied later, in Python, so attrition can be counted.
--
-- Hospital type comes from the 2019-outcome release (2021-01-27). If a CCN
-- is missing there, the 2025-outcome release is used and type_from_2025 = 1
-- (rule in ANALYSIS_PLAN.md, "Rules for keys, scores and footnotes").

WITH op18b AS (
    -- Conditional aggregation pivots the three OP-18b releases into columns.
    -- MAX() is safe: the primary key guarantees at most one row per
    -- (role, measure, ccn), so each CASE picks out a single value.
    SELECT
        ccn,
        MAX(CASE WHEN role = 'outcome_2019' THEN 1 ELSE 0 END)  AS in_file_2019,
        MAX(CASE WHEN role = 'outcome_2025' THEN 1 ELSE 0 END)  AS in_file_2025,
        MAX(CASE WHEN role = 'outcome_2019' THEN score_min END)      AS op18b_2019_min,
        MAX(CASE WHEN role = 'outcome_2025' THEN score_min END)      AS op18b_2025_min,
        MAX(CASE WHEN role = 'pre_2018'     THEN score_min END)      AS op18b_2018_min,
        MAX(CASE WHEN role = 'outcome_2019' THEN invalid_reason END) AS invalid_reason_2019,
        MAX(CASE WHEN role = 'outcome_2025' THEN invalid_reason END) AS invalid_reason_2025,
        MAX(CASE WHEN role = 'outcome_2019' THEN footnote_codes END) AS footnotes_2019,
        MAX(CASE WHEN role = 'outcome_2025' THEN footnote_codes END) AS footnotes_2025,
        MAX(CASE WHEN role = 'pre_2018'     THEN footnote_codes END) AS footnotes_2018,
        MAX(CASE WHEN role = 'outcome_2019' THEN sample_size END)    AS sample_2019,
        MAX(CASE WHEN role = 'outcome_2025' THEN sample_size END)    AS sample_2025,
        MAX(CASE WHEN role = 'pre_2018'     THEN sample_size END)    AS sample_2018
    FROM measure_values
    WHERE measure_id = 'OP_18b'
    GROUP BY ccn
),
tier_2018 AS (
    SELECT ccn, tier AS tier_2018
    FROM measure_values
    WHERE measure_id = 'EDV' AND role = 'tier_2018'
)
SELECT
    o.*,
    t.tier_2018,
    COALESCE(i19.hospital_type, i25.hospital_type)           AS hospital_type,
    COALESCE(i19.hospital_ownership, i25.hospital_ownership) AS hospital_ownership,
    COALESCE(i19.state, i25.state)                           AS state,
    CASE WHEN i19.ccn IS NULL AND i25.ccn IS NOT NULL THEN 1 ELSE 0 END
                                                             AS type_from_2025,
    i25.hospital_type                                        AS hospital_type_2025
FROM op18b AS o
LEFT JOIN tier_2018 AS t USING (ccn)
LEFT JOIN hospital_info AS i19 ON i19.ccn = o.ccn AND i19.role = 'outcome_2019'
LEFT JOIN hospital_info AS i25 ON i25.ccn = o.ccn AND i25.role = 'outcome_2025'
WHERE o.in_file_2019 = 1 OR o.in_file_2025 = 1
ORDER BY o.ccn;
