"""
Stage 0b: collect news from the MarketAux API.
Requires MARKETAUX_API_KEY in a .env file at the project root.

Marketaux News Collector
------------------------

This script collects financial news articles for selected tickers using the
Marketaux API and saves them to a CSV file.

Key Features:
- Resumes from last saved checkpoint if the script crashes
- Saves progress frequently to prevent data loss
- Avoids duplicate articles
- Includes debugging print statements
- Stores article URL for future scraping

Companies currently tracked:
INTC - Intel
NVDA - Nvidia
META - Meta Platforms
"""

import os
import requests
import pandas as pd
import time
import json
from pathlib import Path
from datetime import datetime, timedelta
from dotenv import load_dotenv

# ---------------------------------------------------------
# LOAD ENVIRONMENT VARIABLES
# ---------------------------------------------------------

# Loads API key stored in a .env file
load_dotenv(Path(__file__).resolve().parents[1] / ".env")

API_KEY = os.getenv("MARKETAUX_API_KEY")

if not API_KEY:
    raise ValueError("ERROR: MARKETAUX_API_KEY not found in .env file")

# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

symbols = "INTC,NVDA,META"
ticker_list = ["INTC", "NVDA", "META"]

BASE_URL = "https://api.marketaux.com/v1/news/all"

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data/raw/news/source"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PROGRESS_FILE = OUT_DIR / "progress.json"
# The study used the saved collection tech_news_2021_2025.csv; a re-run writes tech_news.csv
# next to it so the saved file is never overwritten.
OUTPUT_FILE = OUT_DIR / "tech_news.csv"

SAVE_EVERY_N_ARTICLES = 500

# ---------------------------------------------------------
# LOAD PROGRESS CHECKPOINT
# ---------------------------------------------------------

if os.path.exists(PROGRESS_FILE):

    print("DEBUG: Progress file found. Loading checkpoint...")

    with open(PROGRESS_FILE, "r") as f:
        progress = json.load(f)

    page = progress.get("page", 1)

    print(f"DEBUG: Resuming from page {page}")

else:

    print("DEBUG: No checkpoint found. Starting from beginning.")
    page = 1

# ---------------------------------------------------------
# LOAD EXISTING DATA
# ---------------------------------------------------------

if os.path.exists(OUTPUT_FILE):

    print("DEBUG: Existing dataset found. Loading to avoid duplicates...")

    df_existing = pd.read_csv(OUTPUT_FILE)

    saved_ids = set(df_existing["article_id"].astype(str))

    print(f"DEBUG: {len(saved_ids)} existing articles loaded")

else:

    print("DEBUG: No existing dataset found.")

    df_existing = pd.DataFrame()
    saved_ids = set()

# Temporary storage buffer
data_buffer = []

# ---------------------------------------------------------
# MAIN DATA COLLECTION LOOP
# ---------------------------------------------------------
limit = 99 # max articles per request
while True:

        # -----------------------------
        # API REQUEST PARAMETERS
        # -----------------------------

        params = {
            "api_token": API_KEY,
            "symbols": symbols,
            "limit": limit,
            "page": page,
            "language": "en"
        }
        print(f"DEBUG: Requesting page {page}")

        # -----------------------------
        # API REQUEST
        # -----------------------------

        try:

            response = requests.get(BASE_URL, params=params)

        except Exception as e:

            print("ERROR: Network request failed:", e)
            print("DEBUG: Waiting 15 seconds before retry...")
            time.sleep(15)
            continue

        # -----------------------------
        # RESPONSE VALIDATION
        # -----------------------------

        if response.status_code != 200:

            print("ERROR: API returned status code:", response.status_code)
            print("DEBUG: Response text:", response.text)

            print("DEBUG: Waiting 30 seconds before retry...")
            time.sleep(30)
            continue

        json_data = response.json()

        articles = json_data.get("data", [])

        print(f"DEBUG: Retrieved {len(articles)} articles")

        # If no articles returned → end pagination
        if not articles:

            print("DEBUG: No articles found. Moving to next day.")
            break

        # -----------------------------
        # PROCESS ARTICLES
        # -----------------------------

        for article in articles:

            article_id = article.get("uuid")

            # Skip duplicates
            if article_id in saved_ids:
                continue

            entities = article.get("entities", [])

            for entity in entities:

                ticker = entity.get("symbol")

                if ticker in ticker_list:

                    data_buffer.append({
                        "article_id": article_id,
                        "ticker": ticker,
                        "published_at": article.get("published_at"),
                        "headline": article.get("title"),
                        "content": article.get("description"),
                        "source": article.get("source"),
                        "url": article.get("url")   # IMPORTANT: article link
                    })

                    saved_ids.add(article_id)

        # -----------------------------
        # PERIODIC DATA SAVE
        # -----------------------------

        if len(data_buffer) >= SAVE_EVERY_N_ARTICLES:

            print("DEBUG: Saving checkpoint to CSV...")

            df_chunk = pd.DataFrame(data_buffer)

            df_existing = pd.concat([df_existing, df_chunk])

            df_existing.to_csv(OUTPUT_FILE, index=False)

            print(f"DEBUG: Total saved articles = {len(df_existing)}")

            data_buffer = []

        # -----------------------------
        # SAVE PROGRESS CHECKPOINT
        # -----------------------------
        # Next page
        page += 1
        with open(PROGRESS_FILE, "w") as f:

            json.dump({
                "page": page
            }, f)

        # If fewer than max results returned, last page reached
        if len(articles) < limit:

            print("DEBUG: Last page reached for this day.")
            break

        # Respect API rate limits
        time.sleep(0.25)

# ---------------------------------------------------------
# FINAL SAVE
# ---------------------------------------------------------

if data_buffer:

    print("DEBUG: Final save of remaining articles...")

    df_chunk = pd.DataFrame(data_buffer)

    df_existing = pd.concat([df_existing, df_chunk])

    df_existing.to_csv(OUTPUT_FILE, index=False)

print("\nSUCCESS: Dataset collection completed.")
print(f"Total articles saved: {len(df_existing)}")