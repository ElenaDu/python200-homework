# video link: https://go.screenpal.com/watch/cOloFenaCYG
# --- Project: The Double-Transform Pipeline ---

import os
from pathlib import Path

from dotenv import load_dotenv
from supabase import create_client
from openai import OpenAI
from prefect import task, flow

from classifier import WeatherClassifier


# Load environment variables
load_dotenv()

# Connect to Supabase and OpenAI
supabase = create_client(
    os.getenv("SUPABASE_URL"),
    os.getenv("SUPABASE_KEY")
)

client = OpenAI()

BASE_DIR = Path(__file__).resolve().parent


# System prompt for the LLM
SYSTEM_PROMPT = """
You are a helpful weather assistant.
Write exactly one short, practical sentence recommending
whether the person should go running today.
Use the weather conditions and the machine learning prediction.
Keep the recommendation clear and friendly.
"""


def create_user_message(day):
    return f"""
Weather for {day['date']}:

Maximum temperature: {day['temperature_2m_max']}°C
Minimum temperature: {day['temperature_2m_min']}°C
Precipitation: {day['precipitation_sum']} mm
Maximum wind speed: {day['wind_speed_10m_max']} km/h

ML prediction: {day['prediction_label']}
ML confidence: {day['prediction_probability']:.2%}

Give one practical sentence recommending whether to run.
"""


# TASK 1: READ
@task
def read_data():
    raw_response = (
        supabase.table("weather_raw")
        .select("*")
        .execute()
    )

    raw_rows = raw_response.data

    enriched_response = (
        supabase.table("weather_enriched")
        .select("date")
        .execute()
    )

    already_done = {
        row["date"] for row in enriched_response.data
    }

    to_process = [
        row for row in raw_rows
        if row["date"] not in already_done
    ]

    print(f"Total raw records: {len(raw_rows)}")
    print(f"Already enriched: {len(already_done)}")
    print(f"Records to process: {len(to_process)}")

    return to_process


# TASK 2: CLASSIFY
@task
def classify_data(to_process):
    classifier = WeatherClassifier(
        BASE_DIR / "models" / "weather_classifier.pkl"
    )

    predictions = classifier.predict(to_process)

    classified_records = []

    for day, prediction in zip(to_process, predictions):
        classified_records.append({
            **day,
            "good_for_running": prediction.label == "good",
            "confidence": round(prediction.probability, 4),
            "prediction_label": prediction.label,
            "prediction_probability": prediction.probability
        })

    good_days = sum(
        record["good_for_running"]
        for record in classified_records
    )

    confidences = [
        record["confidence"]
        for record in classified_records
    ]

    print(f"Good days: {good_days}")
    print(f"Skip days: {len(classified_records) - good_days}")

    if confidences:
        print(
            f"Confidence range: "
            f"{min(confidences):.4f} - {max(confidences):.4f}"
        )
    else:
        print("No new predictions to process.")

    return classified_records


# TASK 3: ENRICH
@task
def enrich_data(classified_records):
    enriched_records = []

    for index, day in enumerate(classified_records, start=1):
        try:
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": create_user_message(day)
                    }
                ],
                temperature=0.7
            )

            summary = response.choices[0].message.content.strip()

        except Exception as error:
            print(f"API error for {day['date']}: {error}")
            summary = "Recommendation unavailable."

        enriched_records.append({
            "date": day["date"],
            "good_for_running": day["good_for_running"],
            "confidence": day["confidence"],
            "llm_summary": summary
        })

        if index % 50 == 0:
            print(
                f"Processed {index} of "
                f"{len(classified_records)} records"
            )

    return enriched_records


# TASK 4: LOAD
@task
def load_data(enriched_records):
    if not enriched_records:
        print("No new records to load.")
        return

    response = (
        supabase.table("weather_enriched")
        .upsert(enriched_records, on_conflict="date")
        .execute()
    )

    print(f"Successfully loaded {len(response.data)} records.")


# PREFECT FLOW
@flow(log_prints=True)
def weather_pipeline():
    to_process = read_data()
    classified_records = classify_data(to_process)
    enriched_records = enrich_data(classified_records)
    load_data(enriched_records)


# STEP 5: VERIFY
def verify_data():
    verify_response = (
        supabase.table("weather_enriched")
        .select("date, good_for_running, confidence, llm_summary")
        .order("date")
        .execute()
    )

    verified_records = verify_response.data

    print(f"\nTotal enriched records: {len(verified_records)}")

    print("\nFive sample records:")
    for record in verified_records[:5]:
        print(record)

    good_days = sum(
        1 for record in verified_records
        if record["good_for_running"]
    )

    print(f"\nGood days for running: {good_days}")


# Run the pipeline
if __name__ == "__main__":
    weather_pipeline()
    verify_data()


# Reflection on LLM summaries:
# The summaries generally match the ML predictions. For example,
# January 1 is classified as good with 100% confidence, and the LLM
# recommends going for a run. January 2 is classified as skip with
# 0% confidence, and the LLM recommends skipping the run due to
# possible rain and strong winds.
#
# The summaries are useful, but they can sometimes be too general.
# The LLM may not mention every weather feature or may make assumptions
# about conditions. This can happen because it generates natural
# language based on the information in the prompt rather than
# independently checking the actual weather.



# Step 8: Reflection
#
# My ML classifier was trained using weather data from Georgetown, Texas, and my current weather dataset is also from Georgetown.
# Because the training data and new data come from the same city, I expect the predictions to be reasonably accurate.
# However, weather patterns can still change, so the model may not always make perfect predictions.
# 
# The LLM recommendations are additive. The classifier makes the original good-or-skip prediction, and the LLM uses that prediction
# together with the weather features to explain the recommendation.
# The LLM does not change the good_for_running value in the database.
# This keeps the ML prediction separate from the natural-language explanation.
# 
# If I processed 50,000 records, my main concerns would be API cost and processing time.
# Making an individual LLM API call for every record could become expensive and slow.
# I could reduce the cost and time by processing records in batches, using concurrency where
# appropriate, and continuing to process only new records instead of processing the entire dataset again.


