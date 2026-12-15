
# --- Project - The Double-Transform Pipeline ---

import os
from dotenv import load_dotenv
from supabase import create_client
from classifier import WeatherClassifier
from pathlib import Path
from openai import OpenAI

load_dotenv()

# Connect to Supabase
supabase = create_client(
    os.getenv("SUPABASE_URL"),
    os.getenv("SUPABASE_KEY")
)

# Fetch all records from weather_raw
raw_response = (
    supabase.table("weather_raw")
    .select("*")
    .execute()
)

raw_rows = raw_response.data

# Fetch dates already present in weather_enriched
enriched_response = (
    supabase.table("weather_enriched")
    .select("date")
    .execute()
)

already_done = {
    row["date"] for row in enriched_response.data
}

# Find records that have not been processed yet
to_process = [
    row for row in raw_rows
    if row["date"] not in already_done
]

# Print summary
print(f"Total raw records: {len(raw_rows)}")
print(f"Already enriched: {len(already_done)}")
print(f"Records to process: {len(to_process)}")



# Step 2: ML Transform
BASE_DIR = Path(__file__).resolve().parent
classifier = WeatherClassifier(BASE_DIR / "models" / "weather_classifier.pkl")

predictions = classifier.predict(to_process)

enriched_records = []

for day, prediction in zip(to_process, predictions):
    enriched_records.append({
        "date": day["date"],
        "good_for_running": prediction.label == "good",
        "confidence": round(prediction.probability, 4)
    })

good_days = sum(
    record["good_for_running"] for record in enriched_records
)

confidences = [record["confidence"] for record in enriched_records]

print(f"Good days: {good_days}")
print(f"Skip days: {len(enriched_records) - good_days}")
if confidences:
    print(f"Confidence range: {min(confidences):.4f} - {max(confidences):.4f}")
else:
    print("No new predictions to process.")

# Step 2 results:
# Good days: 172
# Skip days: 193
# Confidence range: 0.0000 - 1.0000

# Step 3: LLM Transform

client = OpenAI()

SYSTEM_PROMPT = """
You are a helpful weather assistant.
Write exactly one short, practical sentence recommending
whether the person should go running today.
Use the weather conditions and the machine learning prediction.
Keep the recommendation clear and friendly.
"""


def create_user_message(day, prediction):
    return f"""
Weather for {day['date']}:

Maximum temperature: {day['temperature_2m_max']}°C
Minimum temperature: {day['temperature_2m_min']}°C
Precipitation: {day['precipitation_sum']} mm
Maximum wind speed: {day['wind_speed_10m_max']} km/h

ML prediction: {prediction.label}
ML confidence: {prediction.probability:.2%}

Give one practical sentence recommending whether to run.
"""


for index, (day, prediction, record) in enumerate(
    zip(to_process, predictions, enriched_records),
    start=1
):
    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": create_user_message(day, prediction)
                }
            ],
            temperature=0.7
        )

        record["llm_summary"] = (
            response.choices[0].message.content.strip()
        )

    except Exception as error:
        print(f"API error for {day['date']}: {error}")
        record["llm_summary"] = "Recommendation unavailable."

    if index % 50 == 0:
        print(f"Processed {index} of {len(to_process)} records")

# Step 4: Load data into weather_enriched

if enriched_records:
    response = (
        supabase.table("weather_enriched")
        .upsert(enriched_records, on_conflict="date")
        .execute()
    )

    print(f"Successfully loaded {len(response.data)} records.")
else:
    print("No new records to load.")

# Step 5: Verify the enriched data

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

# Reflection on LLM summaries:
# The summaries generally match the ML predictions. For example, January 1 is classified as good with 100% confidence, and the LLM
# recommends going for a run. January 2 is classified as skip with 0% confidence, and the LLM recommends skipping the run due to
# possible rain and strong winds.
#
# The summaries are useful, but they can sometimes be too general.
# The LLM may not mention every weather feature or may make assumptions about conditions.
# This can happen because it generates natural language based on the information in the prompt rather than
# independently checking the actual weather.