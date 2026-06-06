"""
Insight Generator Module using Groq API
"""

import os
import json
import pandas as pd
from groq import Groq
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Resolve absolute path to data/processed directory as a robust default
_current_dir = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUTPUT_DIR = os.path.abspath(os.path.join(_current_dir, "..", "..", "data", "processed"))


def generate_summaries(df):
    """
    Generate string summaries of the complaints data for the LLM prompt.
    """
    complaint_summary = (
        df["complaint_category"]
        .value_counts()
        .reset_index()
    )
    complaint_summary.columns = [
        "category",
        "count"
    ]
    complaint_summary["percentage"] = (
        complaint_summary["count"]
        /
        complaint_summary["count"].sum()
        * 100
    ).round(2)

    platform_summary = (
        df.groupby(
            [
                "app_name",
                "complaint_category"
            ]
        )
        .size()
        .reset_index(name="count")
    )

    platform_percentage = pd.crosstab(
        df["app_name"],
        df["complaint_category"],
        normalize="index"
    ).round(4) * 100

    complaint_text = complaint_summary.to_string(index=False)
    platform_text = platform_summary.to_string(index=False)
    platform_percentage_text = platform_percentage.to_string()

    return complaint_text, platform_text, platform_percentage_text


def generate_insights(complaint_text, platform_text, platform_percentage_text, api_key=None, model="llama-3.3-70b-versatile", temperature=0.2):
    """
    Call Groq API to generate business insights based on complaint data summaries.
    """
    if not api_key:
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError(
                "Groq API Key not found. Please make sure GROQ_API_KEY is defined in your environment or .env file."
            )

    client = Groq(api_key=api_key)

    prompt = f"""
You are a senior business analyst specializing in e-commerce platforms.

Analyze the complaint data below.

==================================================
COMPLAINT CATEGORY DISTRIBUTION
==================================================

{complaint_text}

==================================================
PLATFORM COMPARISON (ABSOLUTE COUNT)
==================================================

{platform_text}

==================================================
PLATFORM COMPLAINT PERCENTAGE (%)
==================================================

{platform_percentage_text}

Tasks:

1. Identify the top complaint categories.
2. Quantify their business impact.
3. Explain possible root causes.
4. Compare Shopee and Tokopedia.
5. Identify strengths and weaknesses of each platform.
6. Highlight complaint categories where one platform significantly outperforms or underperforms the other.
7. Generate 5 key business insights.
8. Generate 5 actionable recommendations.
9. Prioritize recommendations based on urgency and impact.

Use the data provided as the primary source.

Return the result in markdown format using this structure:

# Executive Summary

# Top Complaint Categories

# Root Cause Analysis

# Platform Comparison

# Key Business Insights

# Recommendations

# Priority Actions
"""

    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=temperature
    )

    insight_text = response.choices[0].message.content
    return insight_text


def run_insight_pipeline(df_or_path, output_dir=DEFAULT_OUTPUT_DIR, api_key=None, model="llama-3.3-70b-versatile", temperature=0.2):
    """
    Run the full insight generation pipeline from data loading to saving results.
    """
    # 1. Load DataFrame
    if isinstance(df_or_path, str):
        df = pd.read_csv(df_or_path)
    elif isinstance(df_or_path, pd.DataFrame):
        df = df_or_path
    else:
        raise TypeError("df_or_path must be a file path string or a pandas DataFrame")

    # 2. Generate Summaries
    complaint_text, platform_text, platform_percentage_text = generate_summaries(df)

    # 3. Generate Insights
    insight_text = generate_insights(
        complaint_text=complaint_text,
        platform_text=platform_text,
        platform_percentage_text=platform_percentage_text,
        api_key=api_key,
        model=model,
        temperature=temperature
    )

    # 4. Save to files if output_dir is provided
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

        md_path = os.path.join(output_dir, "business_insights.md")
        with open(md_path, "w", encoding="utf-8") as f:
            f.write(insight_text)

        json_path = os.path.join(output_dir, "business_insights.json")
        output_data = {"generated_insight": insight_text}
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(output_data, f, ensure_ascii=False, indent=4)

        print(f"Insights saved successfully to {md_path} and {json_path}")

    return insight_text
