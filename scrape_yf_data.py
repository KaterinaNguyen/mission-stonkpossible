from yahooquery import Ticker
import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from datetime import datetime
import yfinance as yf

# initialize the pre-trained sentiment model: VADER, for media sentiment analysis
analyzer = SentimentIntensityAnalyzer()

# list of tickers for stock data we want to scrape
companies = ["TSLA", "AAPL", "KO", "WMT", "NVDA"]

# date range to scrape data
start_date = "2024-06-01"
end_date = "2024-12-31"

# scrape stock price data over 6 months
data = {}
for ticker in companies:
    stock = Ticker(ticker)
    history = stock.history(start=start_date, end=end_date, interval="1d")
    history.reset_index(inplace=True) # convert date to be a regular column
    data[ticker] = history

df_stock = pd.concat(data, names=["Ticker"])

# keep only relevant columns - symbol, date, close, volume
df_cleaned = df_stock[["symbol", "date", "close", "volume"]]

df_cleaned.to_csv("yahoo_finance_data.csv", index=False)

df_sample = df_cleaned.sample(n=100, random_state=42)
df_sample.to_csv("sample_stock_data.csv", index=False)

##########################################################################################
##### PORTION BELOW THIS IS UNCONFIRMED TO BE INCLUDED IN FINAL DELIVERABLE. #############
# WE WERE ONLY ABLE TO SCRAPE VERY RECENT NEWS DATA FOR SENTIMENT ANALYSIS FROM YFINANCE #
##########################################################################################

# scrape news headlines and perform sentiment analysis
news_data = []
for ticker in companies:
    stock = yf.Ticker(ticker)
    news_items = stock.news

    if news_items:
        for news in news_items:
            content = news.get("content", {})
            title = content.get("title", "")
            summary = content.get("summary", "")
            date = content.get("pubDate", "")
            date = datetime.strptime(date, "%Y-%m-%dT%H:%M:%SZ").date()

            news_text = f"{title} {summary}"
            
            # get compound score from VADER, which summarizes the sentiment of the news
            # scores close to 4 indicate strong positive sentiment
            # scores close to -4 indicate strong negative sentiment
            # scores close to 0 indicate neutral sentiment
            sentiment_score = analyzer.polarity_scores(news_text)["compound"]

            news_data.append({
                "Ticker": ticker,
                "Date": date,
                "Title": title,
                "Sentiment Score": sentiment_score
            })
            
df_news = pd.DataFrame(news_data)
df_news["Date"] = pd.to_datetime(df_news["Date"])
df_news.to_csv("yahoo_finance_news_sentiment.csv", index=False)