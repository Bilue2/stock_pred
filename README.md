# Stock Market Direction Prediction

This project builds a research pipeline for predicting next-day market
direction for Intel (INTC), NVIDIA (NVDA), and Meta Platforms (META). It
combines historical market data with news sentiment scored using FinBERT.
Market inputs also include the S&P 500 and VIX series.

## Setup

Use Python and run these commands from the project root in PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

For news collection and FinBERT scoring, install the additional dependencies:

```powershell
python -m pip install -r requirements-acquisition.txt
```

News collection requires a MarketAux API key. Create a `.env` file in the
project root containing:

```text
MARKETAUX_API_KEY=your_api_key
```

Do not commit `.env` or other credentials. FinBERT downloads the
`ProsusAI/finbert` model the first time it is run.

## Input data

The market-data builder expects these source files under
`data/raw/market/source/`:

- `INTC_FINRA_adjusted.csv`
- `NVDA_FINRA_adjusted.csv`
- `META_FINRA_adjusted.csv`
- `SP500_FRED.csv`
- `VIXCLS_FRED.csv`

Sentiment scoring expects the curated MarketAux article file
`data/raw/news/source/tech_news_2021_2025.csv`. The news-collection script
currently writes new downloads to `data/raw/news/source/tech_news.csv`; place
or copy the desired collection at the scoring script's expected filename
before running sentiment scoring.

## Build and model pipeline

Run commands from the project root, in order:

```powershell
python scripts/00_build_market_data.py
python scripts/00c_score_sentiment.py
python scripts/01_aggregate_sentiment.py
python scripts/02_sentiment_features.py
python scripts/03_reshape_market_data.py
python scripts/04_merge_datasets.py
python scripts/05_handle_missing_sentiment.py
python scripts/06_prepare_features.py
python scripts/07_split_and_scale.py
python scripts/08_tune_hyperparameter.py
python scripts/09_train_logistic.py
python scripts/09_train_xgboost.py
```

If collecting news again, run `python scripts/00b_collect_news.py` after
setting up `.env`, then make the collected file available at the curated
filename above. If sentiment scores already exist in
`data/raw/news/news_sentiment.csv`, skip `00c_score_sentiment.py`.

The pipeline creates intermediate and processed CSVs under `data/interim/`
and `data/processed/`. The train/test split is chronological, with dates before
2024-12-01 used for training and dates on or after that date used for testing.
The tuning script uses training data only; the final training scripts evaluate
on the held-out test data.

## Project layout

- `scripts/` — data preparation, feature engineering, model training, and
  analysis scripts.
- `data/raw/` — source and scored market/news data.
- `data/interim/` — merged and aggregated intermediate datasets.
- `data/processed/` — model features and train/test splits.
- `reports/` — model tuning results and figures.

