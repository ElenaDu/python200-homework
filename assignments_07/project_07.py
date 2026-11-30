# --- Mini-Project — World Happiness Agent ---

# This project builds a CodeAgent that analyzes the World Happiness dataset using predefined tools and generated Python code.

import os
from pathlib import Path

import pandas as pd
from scipy.stats import pearsonr
from dotenv import load_dotenv

from smolagents import CodeAgent, OpenAIServerModel, tool


# Project configuration
PROJECT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PROJECT_DIR.parent
DATA_DIR = PROJECT_DIR / "happiness_project"
OUTPUT_DIR = PROJECT_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

os.environ["MPLBACKEND"] = "Agg"

load_dotenv(PROJECT_ROOT / ".env")

api_key = os.getenv("OPENAI_API_KEY")

if not api_key:
    raise ValueError("OPENAI_API_KEY was not found in the .env file.")

df = None

COLUMN_NAMES = {
    "Country": "country",
    "Country name": "country",
    "Country or region": "country",
    "Region": "region",
    "Regional indicator": "region",
    "Happiness score": "happiness_score",
    "Happiness Score": "happiness_score",
    "Happiness.Score": "happiness_score",
    "Score": "happiness_score",
    "Ladder score": "happiness_score",
    "GDP per capita": "gdp_per_capita",
    "Economy (GDP per Capita)": "gdp_per_capita",
    "Economy..GDP.per.Capita.": "gdp_per_capita",
    "Logged GDP per capita": "gdp_per_capita",
}

# Task 1: Define the four smolagents tools

# Tool 1: Load and combine the yearly World Happiness CSV files.
@tool
def load_happiness_data() -> dict:
    """Load and combine the yearly World Happiness CSV files.

    Reads all yearly CSV files from the happiness_project directory.
    Handles semicolon separators and comma decimal points, normalizes
    important column names, and adds a year column.

    Returns:
        A dictionary containing the DataFrame shape and column names,
        or an error message if the files cannot be loaded.
    """
    global df

    try:
        frames = []

        for path in sorted(DATA_DIR.glob("world_happiness_*.csv")):
            year_df = pd.read_csv(path, sep=";", decimal=",")
            year_df = year_df.rename(columns=COLUMN_NAMES)
            year_df["year"] = int(path.stem.split("_")[-1])
            frames.append(year_df)

        if not frames:
            return {
                "error": f"No yearly CSV files found in {DATA_DIR}."
            }
        df = pd.concat(frames, ignore_index=True)
        for column in ["happiness_score", "gdp_per_capita"]:
            if column in df.columns:
                df[column] = pd.to_numeric(df[column], errors="coerce")

        return {
            "shape": df.shape,
            "columns": df.columns.tolist(),
        }

    except Exception as error:
        df = None
        return {"error": str(error)}


# Tool 2: Return descriptive statistics for one column.
@tool
def summarize_column(column: str) -> dict:
    """Return descriptive statistics for a single dataset column.

    Uses pandas describe() to calculate count, mean, standard
    deviation, minimum, maximum, and percentiles.

    Args:
        column: The name of the column to summarize.

    Returns:
        A dictionary containing descriptive statistics,
        or an error message if the data or column is unavailable.
    """
    if df is None:
        return {"error": "No data is loaded. Load the dataset first."}

    if column not in df.columns:
        return {"error": f"Column '{column}' was not found."}

    try:
        return df[column].describe().to_dict()

    except Exception as error:
        return {"error": str(error)}


# Tool 3: Calculate the Pearson correlation between two columns.
@tool
def compute_correlation(col1: str, col2: str) -> dict:
    """Compute the Pearson correlation coefficient and p-value.

    Calculates the Pearson correlation between two numeric columns
    using observations that have valid values in both columns.

    Args:
        col1: Name of the first numeric column.
        col2: Name of the second numeric column.

    Returns:
        A dictionary containing col1, col2, pearson_r, and p_value,
        rounded to four decimal places, or an error message.
    """
    if df is None:
        return {"error": "No data is loaded. Load the dataset first."}

    if col1 not in df.columns:
        return {"error": f"Column '{col1}' was not found."}

    if col2 not in df.columns:
        return {"error": f"Column '{col2}' was not found."}

    try:
        data = df[[col1, col2]].apply(pd.to_numeric, errors="coerce")
        data = data.dropna()

        if len(data) < 2:
            return {"error": "At least two valid observations are required."}

        # Calculate Pearson's correlation coefficient and p-value.
        pearson_r, p_value = pearsonr(data[col1], data[col2])

        return {
            "col1": col1,
            "col2": col2,
            "pearson_r": round(float(pearson_r), 4),
            "p_value": round(float(p_value), 4),
        }

    except Exception as error:
        return {"error": str(error)}


# Tool 4: Return the top N countries for a selected column and year.
@tool
def get_top_n_countries(
    column: str,
    year: int,
    n: int = 5
) -> list[dict] | dict:
    """Return the top N countries ranked by a column for a specific year.

    Filters the dataset to the requested year and sorts the selected
    column in descending order.

    Args:
        column: The numeric column used to rank countries.
        year: The year to filter the dataset by.
        n: Number of countries to return. Defaults to 5.

    Returns:
        A list of dictionaries containing country names and their
        values, or an error dictionary if the request is invalid.
    """
    if df is None:
        return {"error": "No data is loaded. Load the dataset first."}

    if column not in df.columns:
        return {"error": f"Column '{column}' was not found."}

    if "country" not in df.columns or "year" not in df.columns:
        return {"error": "The required country or year column is missing."}

    if n < 1:
        return {"error": "n must be at least 1."}

    try:
        year_df = df[df["year"] == year]

        if year_df.empty:
            return {"error": f"No data was found for {year}."}

        top_countries = (
            year_df[["country", column]]
            .dropna(subset=[column])
            .sort_values(by=column, ascending=False)
            .head(n)
        )

        return top_countries.to_dict(orient="records")

    except Exception as error:
        return {"error": str(error)}


# Task 2: Build the Agent

# Register the four tools that the agent can use.
TOOLS = [
    load_happiness_data,
    summarize_column,
    compute_correlation,
    get_top_n_countries,
]

model = OpenAIServerModel(
    api_key=api_key,
    model_id="gpt-4o-mini",
)

# Define the agent's role and instructions.
SYSTEM_PROMPT = f"""
You are a data analyst assistant for the World Happiness dataset.

Use the available tools for loading data, summarizing columns,
computing correlations, and ranking countries.

Write Python code directly only when the tools are not sufficient,
for example, when creating custom plots or calculating something
the tools do not cover.

The dataset is located in: {DATA_DIR}
The active DataFrame is available as df when provided.
Save requested plots in: {OUTPUT_DIR}

For plots, use the non-interactive Matplotlib Agg backend.
Save plots using plt.savefig() and close figures afterward.

Be concise and student-friendly in your responses.
"""

agent = CodeAgent(
    tools=TOOLS,
    model=model,
    instructions=SYSTEM_PROMPT,
    additional_authorized_imports=[
        "pandas",
        "matplotlib",
        "matplotlib.pyplot",
        "scipy.stats",
    ],
    max_steps=8,
)

# Task 3: Run Guided Queries

queries = [
    "Load the happiness data and tell me its shape and column names.",

    "Summarize the happiness_score column.",

    "What is the correlation between gdp_per_capita and happiness_score? Is it statistically significant?",

    "Show me the top 5 happiest countries in 2020.",

    (
        "Plot happiness_score over the years as a line chart, "
        "with one line per region. Save the plot to "
        f"{OUTPUT_DIR / 'happiness_by_region.png'}."
    ),
]

for index, query in enumerate(queries):

    print(f"\n--- Query {index + 1}: {query} ---")

    if index == 0:
        response = agent.run(query, reset=False)

    else:
        response = agent.run(
            query,
            reset=False,
            additional_args={
                "df": df,
                "output_dir": str(OUTPUT_DIR),
            },
        )

    print(response)

plot_path = OUTPUT_DIR / "happiness_by_region.png"

if plot_path.exists():
    print(f"\nPlot successfully saved: {plot_path}")
else:
    print(f"\nWARNING: Plot was not found at {plot_path}")