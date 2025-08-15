import os
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import glob

output_dir = "analysis_deliverable/visualizations"
os.makedirs(output_dir, exist_ok=True)

# Visualization 1: Summary Bar Plot of All Three Hypothesis Test Results
summary_data = {
    "Hypothesis": [
        "H1: Reddit Volume vs. Stock Volatility",
        "H2: Sentiment vs. Stock Price Direction",
        "H3: Industry vs. Negative Sentiment Impact on Price"
    ],
    # Test statistic and p-value obtained from analysis deliverable earlier
    "Test Statistic": [-9.2890, 1.5768, -1.3442],
    "p-value": [0.0000, 0.4546, 0.1794],
    "Significant?": ["Yes", "No", "No"]
}

summary_df = pd.DataFrame(summary_data)

plt.figure(figsize=(12, 10))
barplot = sns.barplot(x="Hypothesis", y="Test Statistic", hue="Hypothesis", data=summary_df, palette="colorblind", edgecolor="black", legend=False)

for i, row in summary_df.iterrows():
    offset = -0.7 if row["Test Statistic"] > 0 else 0.7
    vertical_align = 'bottom' if row["Test Statistic"] > 0 else 'top'
    plt.text(i, row["Test Statistic"] + offset,
             f'p={row["p-value"]:.4f}\nSignificant: {row["Significant?"]}',
             ha='center', va=vertical_align, fontsize=10, color='black', fontweight='bold')

plt.axhline(0, color='black', linestyle='--')
plt.title("Summary of Hypothesis Test Results", fontsize=14, fontweight='bold')
plt.ylabel("Test Statistic", fontweight='bold')
plt.xlabel("Hypothesis", fontweight='bold')
plt.tight_layout()
plt.savefig(f"{output_dir}/hypothesis_tests_summary_bar_plot.png")
plt.show()


# Visualization 2: Box Plot for Hypothesis 1: Reddit Volume vs. Stock Volatility
price_df = pd.read_csv("data_deliverable/data/yahoo_data/yahoo_finance_data.csv")
price_df = price_df.rename(columns={"symbol": "ticker"})
price_df["date"] = pd.to_datetime(price_df["date"])

sentiment_files = glob.glob("data_deliverable/data/reddit_sentiment/reddit_*_sentiment.csv")
sentiment_dfs = []
for file in sentiment_files:
    df = pd.read_csv(file)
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

industry_map = {
    'AAPL': 'tech', 'TSLA': 'tech', 'NVDA': 'tech',
    'KO': 'consumer_goods', 'WMT': 'consumer_goods'
}
sentiment_df['industry'] = sentiment_df['ticker'].map(industry_map)

reddit_volume_df = sentiment_df.groupby(['ticker', 'date']).size().reset_index(name='reddit_volume')
merged_df = pd.merge(sentiment_df, price_df, on=["ticker", "date"], how="inner")
merged_df = pd.merge(merged_df, reddit_volume_df, on=['ticker', 'date'], how='left')
merged_df = merged_df.sort_values(by=["ticker", "date"])
merged_df["prev_close"] = merged_df.groupby("ticker")["close"].shift(1)
merged_df["daily_return"] = (merged_df["close"] - merged_df["prev_close"]) / merged_df["prev_close"]
merged_df["volatility"] = merged_df["daily_return"].abs()


top_33 = merged_df["reddit_volume"].quantile(0.75)
bottom_33 = merged_df["reddit_volume"].quantile(0.25)

volume_group = []
for vol in merged_df["reddit_volume"]:
    if pd.isna(vol):
        volume_group.append(None)
    elif vol <= bottom_33:
        volume_group.append("Low")
    elif vol >= top_33:
        volume_group.append("High")
    else:
        volume_group.append(None)
merged_df["Volume Group"] = volume_group
df_vol = merged_df[merged_df["Volume Group"].isin(["Low", "High"])][["Volume Group", "volatility"]].dropna()

plt.figure(figsize=(8, 6))
sns.boxplot(x="Volume Group", y="volatility", hue="Volume Group", data=df_vol, palette="colorblind", legend=False)
plt.title("Hypothesis 1: Reddit Volume vs. Stock Volatility", fontweight='bold')
plt.xlabel("Reddit Volume Group", fontweight='bold')
plt.ylabel("Volatility (Absolute Daily Return)", fontweight='bold')
plt.tight_layout()
plt.savefig(f"{output_dir}/hypothesis1_boxplot.png")
plt.show()

# Visualization 3: Radar Plot for Cluster Characteristics (based on K-Means Clustering)
# Values taken from output in K-Means Clustering 
cluster_means = pd.DataFrame({
    'Sentiment Score': [0.069, 0.009, 0.076],
    'mention_count': [2.521, 3.803, 13.348],
    'engagement_level': [0.434, 0.437, 1.747],
    'volume': [2.908753e+08, 3.615709e+07, 5.986034e+07],
    'next_day_return': [0.349, 0.139, 0.279],
    'volatility': [2.453, 1.148, 2.504]
}, index=[0, 1, 2])

def plot_radar_chart(cluster_means):
    features = list(cluster_means.columns)
    num_features = len(features)
    angles = np.linspace(0, 2 * np.pi, num_features, endpoint=False).tolist()
    angles += angles[:1]

    # Normalize feature values across clusters for better comparison
    normalized_data = (cluster_means - cluster_means.min()) / (cluster_means.max() - cluster_means.min())

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    for idx, row in normalized_data.iterrows():
        values = row.tolist()
        values += values[:1]
        ax.plot(angles, values, label=f'Cluster {idx}')
        ax.fill(angles, values, alpha=0.1)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(features, fontsize=10)

    ax.set_yticks([0.25, 0.5, 0.75])
    ax.set_yticklabels(["0.25", "0.5", "0.75"], fontsize=8)
    ax.set_title("Cluster Feature Radar Chart", size=14, pad=20)
    ax.legend(loc='upper left', bbox_to_anchor=(1.1, 1.1))

    plt.tight_layout()
    plt.savefig(f"{output_dir}/radar_plot_clusters.png")
    plt.show()

plot_radar_chart(cluster_means)