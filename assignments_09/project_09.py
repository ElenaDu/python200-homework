# --- Project 09: Extract + Load Pipeline ---
# https://go.screenpal.com/watch/cOl2e3naBlR

import requests
import os
from dotenv import load_dotenv
from supabase import create_client


# --- Step 1: Extract ---

def extract_weather_data():

    url = "https://archive-api.open-meteo.com/v1/archive"

    params = {
        "latitude": 30.63,
        "longitude": -97.68,
        "start_date": "2023-01-01",
        "end_date": "2023-12-31",
        "daily": [
            "temperature_2m_max",
            "temperature_2m_min",
            "precipitation_sum",
            "wind_speed_10m_max"
        ],
        "timezone": "America/Chicago"
    }

    response = requests.get(url, params=params)
    response.raise_for_status()
    data = response.json()

    # Print a summary of the response
    print("Weather data successfully retrieved!")
    print(f"Location: {data['latitude']}, {data['longitude']}")
    print(f"Timezone: {data['timezone']}")
    print(f"Number of records: {len(data['daily']['time'])}")
    print(
        f"Date range: {data['daily']['time'][0]} "
        f"to {data['daily']['time'][-1]}"
    )
    print(f"Daily variables: {list(data['daily'].keys())}")

    return data


# Step 2: Transform

def transform_weather_data(data):
    daily = data["daily"]

    records = []

    for i in range(len(daily["time"])):
        record = {
            "date": daily["time"][i],
            "temperature_2m_max": daily["temperature_2m_max"][i],
            "temperature_2m_min": daily["temperature_2m_min"][i],
            "precipitation_sum": daily["precipitation_sum"][i],
            "wind_speed_10m_max": daily["wind_speed_10m_max"][i]
        }

        records.append(record)

    print("First record:")
    print(records[0])

    print("Last record:")
    print(records[-1])

    # A full year of 2023 has 365 days, so we expect 365 records.
    # We received 365 records. If the numbers differ, possible reasons include missing API data, an incorrect date range, or missing dates.
    print(f"Expected records: 365")
    print(f"Actual records: {len(records)}")

    return records


# Step 3: Load

def load_weather_data(supabase, records):
    response = (
        supabase.table("weather_raw")
        .upsert(records, on_conflict="date")
        .execute()
    )

    print(f"Successfully upserted {len(response.data)} rows into weather_raw.")

    return response.data

def get_client():
    load_dotenv()

    supabase_url = os.getenv("SUPABASE_URL")
    supabase_key = os.getenv("SUPABASE_KEY")

    if not supabase_url:
        raise ValueError("SUPABASE_URL is missing from the .env file.")

    if not supabase_key:
        raise ValueError("SUPABASE_KEY is missing from the .env file.")

    return create_client(supabase_url, supabase_key)

# Running the pipeline multiple times does not increase the total number of rows in the table.
# Upsert updates existing records based on the date primary key instead of creating duplicates.
# This demonstrates idempotency.


# Step 4: Verify

def verify_weather_data(supabase):
    # 1. Get the total number of rows
    count_response = (
        supabase.table("weather_raw")
        .select("date", count="exact")
        .execute()
    )

    print(f"Total rows in weather_raw: {count_response.count}")

    # 2. Get the earliest and latest dates
    earliest_response = (
        supabase.table("weather_raw")
        .select("date")
        .order("date")
        .limit(1)
        .execute()
    )

    print(f"Earliest date: {earliest_response.data[0]['date']}")

    latest_response = (
        supabase.table("weather_raw")
        .select("date")
        .order("date", desc=True)
        .limit(1)
        .execute()
    )

    print(f"Latest date: {latest_response.data[0]['date']}")

    # 3. Get the July 4, 2023 record
    july_4_response = (
        supabase.table("weather_raw")
        .select("*")
        .eq("date", "2023-07-04")
        .execute()
    )

    if july_4_response.data:
        print("July 4, 2023 record:")
        print(july_4_response.data[0])

    else:
        print("July 4 is missing. Finding the nearest date...")

        from datetime import datetime

        all_records = (
            supabase.table("weather_raw")
            .select("*")
            .execute()
        ).data

        target_date = datetime.strptime("2023-07-04", "%Y-%m-%d")

        nearest_record = min(
            all_records,
            key=lambda record: abs(
                datetime.strptime(record["date"], "%Y-%m-%d") - target_date
            )
        )

        print("Nearest date record:")
        print(nearest_record)



if __name__ == "__main__":
    supabase = get_client()

    weather_data = extract_weather_data()
    weather_records = transform_weather_data(weather_data)

    load_weather_data(supabase, weather_records)
    verify_weather_data(supabase)
