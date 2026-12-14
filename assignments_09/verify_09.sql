-- Query 1: Row count and date range

SELECT
    COUNT(*) AS total_rows,
    MIN(date) AS earliest_date,
    MAX(date) AS latest_date
FROM weather_raw;

-- Result:
-- total_rows | earliest_date | latest_date
-- 366        | 2023-01-01    | 2026-12-11


-- Query 2: Count rows with missing weather values

SELECT COUNT(*) AS rows_with_missing_values
FROM weather_raw
WHERE temperature_2m_max IS NULL
   OR temperature_2m_min IS NULL
   OR precipitation_sum IS NULL
   OR wind_speed_10m_max IS NULL;

-- Result:
-- rows_with_missing_values
-- 0

-- Final observations:
-- The SQL results match the Python verification from Step 4.
-- The table contains 366 rows instead of 365 because I inserted
-- one additional test record during the warmup exercise.
-- The latest date is 2026-12-11 because of that test record.
-- All 365 weather records for 2023 are present.
-- There are no missing values in the four weather columns.

