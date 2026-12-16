
# Video presentation: https://go.screenpal.com/watch/cOlDnina5lS

import os
from pathlib import Path

import requests
from dotenv import load_dotenv
from openai import OpenAI
from supabase import create_client
from prefect import task, flow

from weather_model.classifier import WeatherClassifier


load_dotenv(Path(__file__).resolve().parent / ".env")

supabase = create_client(
    os.environ["SUPABASE_URL"],
    os.environ["SUPABASE_KEY"]
)

openai_client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

MODEL_PATH = Path(__file__).resolve().parent / "models" / "weather_classifier.pkl"

LATITUDE = 30.6333
LONGITUDE = -97.6779

SYSTEM_PROMPT = (
    "You are writing a one-sentence running recommendation for a daily "
    "weather summary app. You will receive weather conditions and a "
    "machine learning prediction. Write exactly one sentence that is "
    "direct, practical, and specific to the weather conditions."
)


# TASK 1: EXTRACT WEATHER DATA
@task(retries=2, retry_delay_seconds=10)
def extract() -> list:
    url = "https://archive-api.open-meteo.com/v1/archive"

    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "start_date": "2023-01-01",
        "end_date": "2023-12-31",
        "daily": [
            "temperature_2m_max",
            "temperature_2m_min",
            "precipitation_sum",
            "wind_speed_10m_max",
        ],
        "timezone": "America/Chicago",
    }

    response = requests.get(url, params=params)
    response.raise_for_status()

    daily = response.json()["daily"]

    records = [
        {
            "date": daily["time"][i],
            "temperature_2m_max": daily["temperature_2m_max"][i],
            "temperature_2m_min": daily["temperature_2m_min"][i],
            "precipitation_sum": daily["precipitation_sum"][i],
            "wind_speed_10m_max": daily["wind_speed_10m_max"][i],
        }
        for i in range(len(daily["time"]))
    ]

    print(f"Extracted {len(records)} weather records from Open-Meteo")
    return records


# TASK 2: LOAD RAW DATA
@task(retries=2, retry_delay_seconds=5)
def load_raw(records: list) -> None:
    response = (
        supabase.table("weather_raw")
        .upsert(records, on_conflict="date")
        .execute()
    )

    print(f"Upserted {len(response.data)} rows into weather_raw")


# TASK 3: TRANSFORM DATA WITH ML AND LLM
@task
def transform(raw_records: list) -> list:

    # Check which dates have already been enriched
    already_done = {
        row["date"]
        for row in (
            supabase.table("weather_enriched")
            .select("date")
            .execute()
            .data
        )
    }

    to_process = [
        record for record in raw_records
        if record["date"] not in already_done
    ]

    print(
        f"Records to transform: {len(to_process)} "
        f"(skipping {len(already_done)} already enriched)"
    )

    if not to_process:
        print("All records are already enriched.")
        return []

    # Load the trained classifier
    classifier = WeatherClassifier(str(MODEL_PATH))

    # Get ML predictions
    predictions = classifier.predict(to_process)

    enrichment_records = []

    # Enrich each prediction using OpenAI
    for i, prediction in enumerate(predictions):
        raw = to_process[i]

        good_for_running = prediction.label == "good"

        user_message = (
            f"Date: {raw['date']}\n"
            f"High temperature: {raw['temperature_2m_max']}°C\n"
            f"Low temperature: {raw['temperature_2m_min']}°C\n"
            f"Precipitation: {raw['precipitation_sum']} mm\n"
            f"Maximum wind speed: {raw['wind_speed_10m_max']} km/h\n"
            f"ML prediction: {prediction.label}\n"
            f"Confidence: {prediction.probability:.0%}"
        )

        try:
            response = openai_client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_message},
                ],
                max_tokens=100,
            )

            summary = (
                response.choices[0].message.content.strip()
                or "Recommendation unavailable."
            )

        except Exception as e:
            print(f"LLM error for {raw['date']}: {e}")
            summary = "Recommendation unavailable."

        enrichment_records.append(
            {
                "date": raw["date"],
                "good_for_running": good_for_running,
                "confidence": round(prediction.probability, 4),
                "llm_summary": summary,
            }
        )

        if (i + 1) % 50 == 0:
            print(f"LLM enriched {i + 1} / {len(to_process)} records")

    print(f"Transform complete: {len(enrichment_records)} records")
    return enrichment_records


# TASK 4: LOAD ENRICHED DATA
@task(retries=2, retry_delay_seconds=5)
def load_enriched(enrichment_records: list) -> None:

    if not enrichment_records:
        print("No new enrichment records to load.")
        return

    response = (
        supabase.table("weather_enriched")
        .upsert(enrichment_records, on_conflict="date")
        .execute()
    )

    print(
        f"Upserted {len(response.data)} rows into weather_enriched"
    )


# MAIN PREFECT FLOW
@flow(log_prints=True)
def etl_pipeline():

    raw_records = extract()

    load_raw(raw_records)

    enrichment_records = transform(raw_records)

    load_enriched(enrichment_records)

    print("Pipeline completed successfully!")


if __name__ == "__main__":
    etl_pipeline()
