# --- Supabase Connection ---

# Q1
# The two pieces of information supabase-py needs to connect to a Supabase project are the Project URL and the API key (anon key).
# 
# The Project URL identifies the Supabase project and can be found in the Supabase Dashboard or under Project Settings -> Configuration.
# The anon key identifies and authenticates the application.
# It can also be found in the Supabase Dashboard or under Project Settings -> API.

# These credentials should never be hardcoded in a Python script because the script might be shared or uploaded to a public GitHub repository.
# Someone could access the credentials and potentially access the database.

# Instead, they should be stored in a .env file and loaded using python-dotenv.
# The .env file should be included in .gitignore so that it is not committed to GitHub.


# Q2

import os
from dotenv import load_dotenv
from supabase import create_client


def get_client():

    load_dotenv()

    supabase_url = os.getenv("SUPABASE_URL")
    supabase_key = os.getenv("SUPABASE_KEY")

    if not supabase_url:
        raise ValueError("SUPABASE_URL is missing from the .env file.")

    if not supabase_key:
        raise ValueError("SUPABASE_KEY is missing from the .env file.")

    # Create and return the Supabase client
    return create_client(supabase_url, supabase_key)


# Q3
# Row Level Security (RLS) is a security feature in Supabase that controls which rows users can access in a database table.
# 
# We disabled RLS on our weather_raw and weather_enriched tables for this course to allow our Python scripts to read and write
# data without having to create access policies.
#
# In a real-world application, RLS should remain enabled when working with sensitive or private information.
# For example, in a banking application, RLS would ensure that customers can only access their own account information and transactions,
# and cannot see another customer's data.

# --- Supabase-py CRUD ---

# Q1

from datetime import date


def insert_test_record(supabase):
    today = date.today().isoformat()

    record = {
        "date": today,
        "temperature_2m_max": 25.0,
        "temperature_2m_min": 14.0,
        "precipitation_sum": 2.5,
        "wind_speed_10m_max": 18.0
    }

    response = supabase.table("weather_raw").insert(record).execute()

    print("Test record inserted successfully!")
    print(response.data)

# If we run this function twice on the same day, the second attempt will fail because a record with today's date already
# exists in the table. The date column is the primary key.
#
# To make the function safe to run multiple times, we can use upsert() instead of insert().
# Upsert inserts a new record or updates the existing record if the date already exists.
# 
# The call would be:
# supabase.table("weather_raw").upsert(
#     record, on_conflict="date"
# ).execute()


# Q2

def get_records_by_date_range(supabase, start, end):
    response = (
        supabase.table("weather_raw")
        .select("*")
        .gte("date", start)
        .lte("date", end)
        .execute()
    )

    return response.data

if __name__ == "__main__":
    supabase = get_client()

    records = get_records_by_date_range(
        supabase,
        "2026-12-11",
        "2026-12-11"
    )

    print(records)


# Q3 
#
# The difference between insert() and upsert() is how they handle records that already exist in the database.
# 
# insert() adds a new record. If a record with the same primary key already exists, the operation fails with a duplicate key error.
# upsert() adds a new record if it does not exist, or updates the existing record if the primary key already exists.
# 
# Example of insert():
# I would use insert() when adding a completely new weather record that I know does not already exist in the weather_raw table.
# 
# Example of upsert():
# I would use upsert() when loading weather data from an API.
# If a record for a particular date already exists, upsert() updates it instead of causing a duplicate key error.

def safe_upsert(supabase, records):
    response = (
        supabase.table("weather_raw")
        .upsert(records, on_conflict="date")
        .execute()
    )

    print(f"Number of rows affected: {len(response.data)}")

    return response.data


# --- Idempotency ---
# Q1

# Idempotency is important in a data pipeline because scripts can fail, lose connection, or be interrupted while processing data.
# If we restart the pipeline, we want it to produce the same result without creating duplicate records or corrupting existing data.

# For example, imagine a pipeline that downloads weather data for an entire year and inserts it into the weather_raw table.
# If the script crashes halfway through, some records will already have been inserted.
# When we restart the script, it may try to insert those same records again, causing duplicate key errors because the date column is the primary key.
# 
# Using upsert() instead of insert() makes the pipeline idempotent.
# Existing records are updated, and missing records are inserted.
# This allows the pipeline to be safely restarted without creating duplicate records.
