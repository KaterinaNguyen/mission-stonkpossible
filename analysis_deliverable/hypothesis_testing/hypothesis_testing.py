import pandas as pd
import glob
from scipy.stats import ttest_ind, chi2_contingency

# Load yahoo finance data
price_df = pd.read_csv("data_deliverable/data/yahoo_data/yahoo_finance_data.csv")

# Rename column for standardization across datasets
price_df = price_df.rename(columns={"symbol": "ticker"})
price_df["date"] = pd.to_datetime(price_df["date"])

# Load and combine reddit sentiment files
sentiment_files = glob.glob("data_deliverable/data/reddit_sentiment/reddit_*_sentiment.csv")

sentiment_dfs = []
for file in sentiment_files:
    df = pd.read_csv(file)

    # Standardize column names to lowercase to match yahoo finance dataset
    df.rename(columns={
        'Ticker': 'ticker',
        'Date': 'date',
        'Title': 'title',
        'Sentiment Score': 'sentiment'
    }, inplace=True)

    df["date"] = pd.to_datetime(df["date"])
    sentiment_dfs.append(df)

sentiment_df = pd.concat(sentiment_dfs, ignore_index=True)

def classify_sentiment(score):
    if score > 0.05:
        return "positive"
    elif score < -0.05:
        return "negative"
    else:
        return "neutral"

sentiment_df["sentiment"] = sentiment_df["sentiment"].apply(classify_sentiment)

# Map each ticker to its industry and add an "industry" column to the df
industry_map = {
    'AAPL': 'tech',
    'TSLA': 'tech',
    'NVDA': 'tech',
    'KO': 'consumer_goods',
    'WMT': 'consumer_goods'
}

sentiment_df['industry'] = sentiment_df['ticker'].map(industry_map)

# Create a reddit_volume column by counting how many posts each ticker had per day
reddit_volume_df = sentiment_df.groupby(['ticker', 'date']).size().reset_index(name='reddit_volume')

# Merge sentiment and price data on ticker and date
merged_df = pd.merge(sentiment_df, price_df, on=["ticker", "date"], how="inner")

# Merge reddit_volume into merged_df
merged_df = pd.merge(merged_df, reddit_volume_df, on=['ticker', 'date'], how='left')

# Compute features to conduct hypothesis tests later on in the code

# Sort by ticker and date
merged_df = merged_df.sort_values(by=["ticker", "date"])

# Daily return, which serves as a proxy for volatility which is what we need
merged_df["prev_close"] = merged_df.groupby("ticker")["close"].shift(1)
merged_df["daily_return"] = (merged_df["close"] - merged_df["prev_close"]) / merged_df["prev_close"]
merged_df["volatility"] = merged_df["daily_return"].abs()

# Next-day price change direction
merged_df["next_close"] = merged_df.groupby("ticker")["close"].shift(-1)
merged_df["price_change_next_day"] = (merged_df["next_close"] - merged_df["close"]) > 0
merged_df["price_change_next_day"] = merged_df["price_change_next_day"].map({True: "up", False: "down"})

# % price change for industry test
merged_df["price_change"] = (merged_df["next_close"] - merged_df["close"]) / merged_df["close"]

# Hypothesis 1: Reddit Volume vs. Stock Volatility
top_25 = merged_df["reddit_volume"].quantile(0.75)
bottom_25 = merged_df["reddit_volume"].quantile(0.25)

high_reddit_volume = merged_df[merged_df["reddit_volume"] >= top_25]["volatility"].dropna()
low_reddit_volume = merged_df[merged_df["reddit_volume"] <= bottom_25]["volatility"].dropna()

t1_stat, t1_p = ttest_ind(high_reddit_volume, low_reddit_volume)

# Hypothesis 2: Sentiment vs. Stock Price Direction
df_sent = merged_df.dropna(subset=["sentiment", "price_change_next_day"])
contingency = pd.crosstab(df_sent["sentiment"], df_sent["price_change_next_day"])
chi2_stat, chi2_p, _, _ = chi2_contingency(contingency)

# Hypothesis 3: Industry Differences in Negative Sentiment Impact
positive = merged_df[merged_df["sentiment"] == "negative"]
tech = positive[positive["industry"] == "tech"]["price_change"].dropna()
consumer = positive[positive["industry"] == "consumer_goods"]["price_change"].dropna()

t3_stat, t3_p = ttest_ind(tech, consumer)

# Print results
print("Hypothesis 1: Reddit Volume vs. Stock Volatility")
print(f"t-statistic = {t1_stat:.4f}, p-value = {t1_p:.4f}")

print("\nHypothesis 2: Sentiment vs. Stock Price Direction")
print(f"chi2-statistic = {chi2_stat:.4f}, p-value = {chi2_p:.4f}")
print("Contingency Table:")
print(contingency)

print("\nHypothesis 3: Industry Differences in Negative Sentiment Impact")
print(f"t-statistic = {t3_stat:.4f}, p-value = {t3_p:.4f}")
