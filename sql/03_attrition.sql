-- 03_attrition.sql: how hospitals in either outcome file became matched pairs.
--
-- Each hospital listed in the 2019 or 2025 OP-18b file gets one status per
-- year:
--   'numeric'         usable score
--   'not available'   listed, but no usable score (see footnotes)
--   'not listed'      absent from that year's file
-- The result counts hospitals by (status_2019, status_2025) and by the
-- footnote codes behind each 'not available', which is the attrition table
-- shown in the report.

WITH op18b AS (
    SELECT
        ccn,
        MAX(CASE WHEN role = 'outcome_2019' THEN 1 ELSE 0 END) AS in_2019,
        MAX(CASE WHEN role = 'outcome_2025' THEN 1 ELSE 0 END) AS in_2025,
        MAX(CASE WHEN role = 'outcome_2019' THEN score_min END)      AS s2019,
        MAX(CASE WHEN role = 'outcome_2025' THEN score_min END)      AS s2025,
        MAX(CASE WHEN role = 'outcome_2019' THEN footnote_codes END) AS fn2019,
        MAX(CASE WHEN role = 'outcome_2025' THEN footnote_codes END) AS fn2025
    FROM measure_values
    WHERE measure_id = 'OP_18b' AND role IN ('outcome_2019', 'outcome_2025')
    GROUP BY ccn
),
status AS (
    SELECT
        ccn,
        CASE WHEN in_2019 = 0 THEN 'not listed'
             WHEN s2019 IS NULL THEN 'not available'
             ELSE 'numeric' END AS status_2019,
        CASE WHEN in_2025 = 0 THEN 'not listed'
             WHEN s2025 IS NULL THEN 'not available'
             ELSE 'numeric' END AS status_2025,
        CASE WHEN in_2019 = 1 AND s2019 IS NULL THEN fn2019 END AS footnotes_2019,
        CASE WHEN in_2025 = 1 AND s2025 IS NULL THEN fn2025 END AS footnotes_2025
    FROM op18b
)
SELECT
    status_2019,
    status_2025,
    COALESCE(NULLIF(footnotes_2019, ''), '-') AS footnotes_2019,
    COALESCE(NULLIF(footnotes_2025, ''), '-') AS footnotes_2025,
    COUNT(*) AS n_hospitals
FROM status
GROUP BY status_2019, status_2025, footnotes_2019, footnotes_2025
ORDER BY
    (status_2019 = 'numeric' AND status_2025 = 'numeric') DESC,
    n_hospitals DESC;
