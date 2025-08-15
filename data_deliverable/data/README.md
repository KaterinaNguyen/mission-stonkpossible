# Data Specification

## Overview
This repository contains three datasets:

1. **Yahoo Finance Stock Data** (`yahoo_finance_data.csv`)
2. **Reddit Sentiment Data** for five companies (`reddit_apple_sentiment.csv`, `reddit_cocacola_sentiment.csv`, `reddit_nvidia_sentiment.csv`, `reddit_teslamotor_sentiment.csv`, `reddit_walmart_sentiment.csv`)
3. **Yahoo Finance News Sentiment** (`sample_yahoo_finance_news_sentiment.csv`) — collected to explore additional sentiment signals but not guaranteed for use in final analysis.

All data covers the period from **June 1, 2024 through December 31, 2024**. This six‑month window was chosen to capture key macroeconomic and political contexts — including presidential election cycles, trade tariffs, and other major market drivers — which are expected to influence both social media activity and stock price volatility. We will focus on using 1. and 2. in our analysis, and use 3. if we see a space to use it.

Each row represents a single day of stock trading or a single Reddit post mentioning a company.

### Primary Keys & Cross‑References
- **Join key (composite)**: `(Ticker, Date)` across all datasets
- Each dataset is stored as CSV and expected to load into Pandas with default delimiters.

## Assumptions
- `Ticker` values are uppercase stock tickers matching Yahoo Finance symbols.
- `Date` values use ISO8601 format (`YYYY-MM-DD`) and refer to UTC date boundaries.


## Data Format & Storage
- CSV files encoded UTF-8
- Missing numeric values (if any) and any numeric fields that cannot be parsed will be coerced to `NaN`.

## Attribute Specification

### Yahoo Finance Stock Data

- **ticker** (String)
  - Default: ""
  - Range: TSLA, AAPL, KO, WMT, NVDA
  - Distribution: Uniform across sample
  - Unique: No
  - Duplicate detection: Composite primary key (Ticker + Date)
  - Required: Yes
  - Analysis use: Join key; grouping variable
  - Sensitive: No

- **date** (Date)
  - Default: NaT
  - Range: June 1, 2024 – December 31, 2024
  - Distribution: Even daily frequency
  - Unique: No
  - Duplicate detection: Composite primary key (Ticker + Date)
  - Required: Yes
  - Analysis use: Time-series index; cronlogical alignment
  - Sensitive: No

- **close** (Float)
  - Default: NaN
  - Range: $0.00 – ~$1,000
  - Distribution: Right-skewed; mean = 153.44 because we have many highly valued companies
  - Unique: No
  - Required: Yes
  - Analysis use: Target variable (closing price)
  - Sensitive: No

- **volume** (Integer)
  - Default: NaN
  - Range: 0 – 1,000,000,000
  - Distribution: Highly right-skewed; mean = 82,919,199 because we have many high market-cap companies
  - Unique: No
  - Required: Yes
  - Analysis use: Predictor (liquidity proxy); the volume of a country can indicate how many times it has been purchased or sold in a day.
  - Sensitive: No

### Reddit Sentiment Data (per-company CSV)

- **ticker** (String)
  - Default: ""
  - Range: Single ticker per file (TSLA, AAPL, KO, WMT, NVDA)
  - Distribution: Kind of abitrary, depending on particuclar concentrated posting days
  - Unique: No
  - Duplicate detection: Composite primary key (Ticker + Date + Title)
  - Required: Yes
  - Analysis use: Join key with stock data
  - Sensitive: No

- **date** (Date)
  - Default: NaT
  - Range: June 1, 2024 – December 31, 2024
  - Distribution: Kind of abitrary, depending on particuclar concentrated posting days
  - Unique: No
  - Duplicate detection: Composite primary key (Ticker + Date + Title)
  - Required: Yes
  - Analysis use: Cronological alignment with stock data
  - Sensitive: No

- **title** (String)
  - Default: ""
  - Range: 0 to 5000 characters
  - Distribution: Highly unique text values
  - Unique: Yes
  - Duplicate detection: Exact match on Title
  - Required: Yes
  - Analysis use: Source of sentiment, with text analysis potential
  - Sensitive: No

- **sentiment_score** (Float)
  - Default: 0.0
  - Range: -1.0 – 1.0
  - Distribution: normal or poissson, centered near zero
  - Unique: No
  - Required: Yes
  - Analysis use: Predictor variable (sentiment signal)
  - Sensitive: No

## Handling Sensitive Information
No personally identifiable information (PII) is collected. All Reddit data are public posts and user IDs are not stored.