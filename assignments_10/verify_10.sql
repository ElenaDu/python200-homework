-- Step 6: Verify with SQL
-- Query 1: Dates with no enrichment

SELECT weather_raw.date
FROM weather_raw
LEFT JOIN weather_enriched
    ON weather_raw.date = weather_enriched.date
WHERE weather_enriched.date IS NULL
ORDER BY weather_raw.date;

-- BEFORE running transform_10.py:
-- Query 1 
-- Rows returned: 365
-- First date: 2023-01-01
-- Last date: 2023-12-31

-- Query 1 AFTER transform:
-- Rows returned: 0

-- Query 2: Count good vs. not-good running days

SELECT
    good_for_running,
    COUNT(*) AS total_days
FROM weather_enriched
GROUP BY good_for_running
ORDER BY good_for_running;

-- Results after transform:
-- False (not good): 193
-- True (good): 172
-- Total: 365

-- Step 6 Reflection:
--
-- Query 1 returned 365 rows before running transform_10.py because none of the weather_raw records had been enriched.
-- After the transform finished, Query 1 returned 0 rows.
-- This shows that incremental processing successfully identified and processed all records that had not yet been enriched.
-- 
-- Query 2 returned 172 good days and 193 not-good days.
-- This matches the Python result from Step 5, which also showed 172 good days out of 365 total records.
