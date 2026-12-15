
# --- ML vs. LLM in Pipelines ---
#
# Q1
#
# In this week's pipeline, the ML model and the LLM have different jobs.
# The ML model looks at four weather conditions: high temperature, low temperature, precipitation, and wind speed.    
#  It uses this information to predict whether a day is good or not good for running.
#  It also gives a confidence score to show how sure it is about its prediction.

# The ML model is good at this job because it was trained using weather data and can quickly make predictions from numbers.
# 
# The LLM has a different job. It takes the weather information and the ML prediction and turns them into 
# a short recommendation that people can easily understand.
# If we switched their jobs, the results would not be as good. 
# The LLM might be slower and less consistent when making the good/skip prediction.
# The ML model cannot write sentences or explain the weather because it was designed to make predictions, not generate language.

# Both tools work better together because the ML model makes the prediction and the LLM explains it in simple words.



# Q2
#
# 1. Converting a date string like "2023-07-04" to day-of-week:
# I would use deterministic code because Python can easily convert a date into the correct day of the week.
# 
# 2. Classifying a job posting as entry-level, mid-level, or senior based on freeform text:
# I would use an LLM because it can read and understand the job description and determine the experience level.
# 
# 3. Predicting customer churn using 15 numeric features and a labeled training dataset:
# I would use a trained ML model because it can learn patterns from the existing data and make predictions.
#
# 4. Normalizing inconsistent city names like "NYC", "New York City", and "New York, NY":
# I would use an LLM because it can understand different ways of writing the same city name and identify that
# they all refer to New York City.
#
# 5. Summing a column of revenue figures:
# I would use deterministic code because adding numbers is a simple calculation that Python can do accurately.


# Q3

# Incremental processing means checking which records have already been processed and only working on new records
# that have not been added to the weather_enriched table yet.
#
# It is important for this pipeline because it prevents us from running the ML model and calling the LLM again for
# records that have already been processed.
#
# If the script processed all 365 records every time it ran, it would make unnecessary OpenAI API calls, which would
# increase the cost and make the pipeline take longer.
# It could also create duplicate or overwrite existing data if records were inserted incorrectly.
# Using incremental processing helps save time and money and keeps the data organized and up to date.


# --- Prompt Design ---
#
# Q1
# Alternative system prompt:
#
# SYSTEM_PROMPT = (
#     "You are writing a running recommendation for a daily weather summary app. "
#     "You will receive the weather conditions for one day and a machine learning prediction "
#     "about whether the day is good for running. "
#     "Write exactly two sentences. The first sentence should state whether it is a good day to run or not. "
#     "The second sentence should explain why based on the weather "
#     "conditions, such as temperature, rain, and wind. "
#     "Keep it direct and easy to understand. Do not use bullet points or headers."
# )
#
# To allow two sentences instead of one, I would need to change the validation logic so it accepts exactly two
# sentences instead of rejecting responses with more than one sentence. 
# I would also check that the response is not empty and contains both sentences before saving it.


# Q2

import time

def call_with_retry(client, messages, max_retries=3):
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=messages,
                max_tokens=100
            )
            return response

        except Exception as e:
            print(f"Attempt {attempt + 1} failed: {e}")

            if attempt < max_retries - 1:
                time.sleep(2)

    print("All retry attempts failed.")
    return None


# In a production pipeline, I would use this function when calling an external API like OpenAI.
# Sometimes the API might fail because of a temporary network problem or server issue. 
# Retrying gives the pipeline another chance to complete the request instead of stopping right away.
# This helps make the pipeline more reliable. If all attempts fail, returning None lets the pipeline handle the error
# without crashing.

