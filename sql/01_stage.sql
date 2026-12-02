-- 01_stage.sql: schema for the in-memory staging database.
--
-- Division of labour: Python (src/clean.py) parses and validates individual
-- values (CCN format, numeric scores, footnote codes, tier labels) because
-- those rules need exact control; SQL does the reshaping, joining and
-- counting, which are easier to read and check as set operations.
--
-- Primary keys enforce the plan's rule that a CCN may appear at most once
-- per measure per release: a duplicate makes the INSERT fail.

CREATE TABLE measure_values (
    role            TEXT NOT NULL,   -- SnapshotRole value, e.g. 'outcome_2019'
    ccn             TEXT NOT NULL CHECK (length(ccn) = 6),
    measure_id      TEXT NOT NULL CHECK (measure_id IN ('OP_18b', 'EDV')),
    score_text      TEXT NOT NULL,   -- value exactly as published
    score_min       REAL,            -- OP_18b minutes; NULL when not usable
    invalid_reason  TEXT,            -- why score_min is NULL (OP_18b only)
    tier            TEXT,            -- normalised EDV label (EDV only)
    sample_size     INTEGER,         -- abstracted cases; NULL when not reported
    footnote_codes  TEXT NOT NULL,   -- canonical sorted codes, e.g. '1,3' or ''
    PRIMARY KEY (role, measure_id, ccn)
);

CREATE TABLE hospital_info (
    role                TEXT NOT NULL,   -- release the attributes come from
    ccn                 TEXT NOT NULL CHECK (length(ccn) = 6),
    hospital_type       TEXT NOT NULL,
    hospital_ownership  TEXT NOT NULL,
    state               TEXT NOT NULL,
    emergency_services  TEXT NOT NULL,
    PRIMARY KEY (role, ccn)
);
