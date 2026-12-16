-- Query 1: Raw table summary

SELECT
    COUNT(*) AS total_rows,
    MAX(loaded_at) AS most_recent_loaded_at
FROM weather_raw;

-- Result:
-- total_rows: 365
-- most_recent_loaded_at: 2026-12-12 19:24:30.407859+00

-- Query 2: Enriched table summary

SELECT
    COUNT(*) AS total_rows,
    MAX(enriched_at) AS most_recent_enriched_at,
    ROUND(
        (SELECT COUNT(*)
         FROM weather_enriched
         WHERE good_for_running = true
        ) * 100.0 / COUNT(*),
        1
    ) AS good_running_percentage
FROM weather_enriched;

-- Result:
-- total_rows: 365
-- most_recent_enriched_at: 2026-12-15 02:51:39.93943+00
-- good_running_percentage: 47.1

-- Reflection:
--
-- The most recent loaded_at timestamp is December 12, even though the pipeline ran again on December 15.
-- This is because loaded_at uses DEFAULT now(), which sets the timestamp when a row is inserted.
-- The upsert updated existing rows but did not change their loaded_at values.
-- 
-- The most recent enriched_at timestamp is December 15. The transform task skipped all 365 records because they were
-- already enriched, so no new enrichment timestamps were created.
--
-- 47.1% of days were classified as good for running. This seems reasonable for Georgetown, Texas, because weather conditions
-- change throughout the year, and not every day is suitable for running.
