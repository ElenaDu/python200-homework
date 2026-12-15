# --- Prefect Orchestration ---

# Q1

# A @task is one small piece of work in a pipeline, such as getting data from an API or saving data to a database.
# 
# A @flow organizes and runs tasks in the correct order. It manages the whole pipeline.
# 
# I would not use @task for a simple Celsius-to-Fahrenheit conversion.
# It is just a basic calculation that works in memory and does not need to access an API, database, or other external resource.
# A regular Python function is enough.


# Q2

from prefect import task

@task(retries=3, retry_delay_seconds=30)
def call_api():
    pass


# Q3
#
# I would open the Prefect UI, click on the pipeline run, and then click on the failed transform task.
# I would open the Logs tab to see what went wrong.
# I would look for the error message, exception traceback, and details about what caused the task to fail.
# For example, it could be an API error, a problem with the ML model, or a database issue.
# The logs would help me find the problem and understand why load_enriched did not run.


# Production Patterns
# Q1

# raise_for_status() checks whether an API request was successful.
# If the API returns an error, such as a 500 status code, it raises an exception.
# This is better than just printing an error because the pipeline will know that something went wrong.
# With raise_for_status(), Prefect marks the task as Failed and downstream tasks will not run.
# If we only print an error, the task may continue running, and downstream tasks may receive bad or missing data.

# Q2

# Upsert protects us from creating duplicate records when we run the pipeline again.
# If a date already exists, upsert updates the existing row instead of inserting another one.
# If we used plain insert, the pipeline could try to insert dates that are already in the database.
# This could cause duplicate records or database errors.
# Using upsert makes it safer to run the pipeline again after fixing a problem.

# Q3
from prefect.logging import get_run_logger

@task
def load_enriched(enrichment_records: list) -> None:
    logger = get_run_logger()
    logger.info(f"Upserting {len(enrichment_records)} enrichment records")


# Q4

# The incremental processing check looks at the dates that are already saved in weather_enriched and skips those records.
# This helps make the pipeline idempotent, which means that running it multiple times does not repeat the same work.
# If we removed this check, the ML and LLM steps would run on all 365 records every time.
# This would cost more money because we would make unnecessary LLM API calls. 
# It would also take more time to finish the pipeline.
# It could also cause unnecessary updates to existing data.
# The incremental check helps avoid repeated work and keeps the pipeline more efficient.
