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