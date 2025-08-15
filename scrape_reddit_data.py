import os
import csv
import time
import praw
import pandas as pd
import datetime
import re
from tqdm import tqdm
from dotenv import load_dotenv
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

load_dotenv()

analyzer = SentimentIntensityAnalyzer()

companies = {
    "TSLA": "teslamotors",
    "AAPL": "apple",
    "KO": "cocacola",
    "WMT": "walmart",
    "NVDA": "nvidia"
}

# Date range (June 2024 - December 2024) for scraped data
start_date = "2024-06-01"
end_date = "2024-12-31"
converted_start_date = datetime.datetime.strptime(start_date, "%Y-%m-%d")
converted_end_date = datetime.datetime.strptime(end_date, "%Y-%m-%d")

# Set up Reddit API
reddit = praw.Reddit(
    client_id=os.getenv('REDDIT_CLIENT_ID'),
    client_secret=os.getenv('REDDIT_CLIENT_SECRET'),
    user_agent=os.getenv('REDDIT_USER_AGENT', 'sentiment_analysis_script v1.0')
)

def format_text(text):
    formatted_text = re.sub(r'\s+', ' ', text)
    formatted_text = formatted_text.strip()
    return formatted_text

def get_sentiment_value(text):
    sentiment = analyzer.polarity_scores(text)
    return sentiment['compound']

# Web-scrape filtered posts by date range from subreddit for each respective company
def scrape_subreddit_posts(subreddit_name, ticker):    
    subreddit_comp = reddit.subreddit(subreddit_name)
    valid_posts = []
    for sort_method in ['new', 'hot', 'top']:        
        try:
            if sort_method == 'top':
                posts = subreddit_comp.top(time_filter='year', limit=1000)
            else:
                posts = getattr(subreddit_comp, sort_method)(limit=1000)
            
            # Process each post
            for post in posts:
                post_date = datetime.datetime.fromtimestamp(post.created_utc)
                if converted_start_date <= post_date <= converted_end_date:
                    clean_title = format_text(post.title)
                    sentiment_score = get_sentiment_value(clean_title)
                    
                    valid_posts.append({
                        'Ticker': ticker,
                        'Date': post_date.strftime('%Y-%m-%d'),
                        'Title': clean_title,
                        'Sentiment Score': sentiment_score
                    })
                        
        except Exception as e:
            print(f"Unexpected error during scraping for {subreddit_name}: {e}")
    
    return valid_posts

def store_as_csv(data, filename):
    if not data:
        with open(filename, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['Ticker', 'Date', 'Title', 'Sentiment Score'])
        return 0
    
    df = pd.DataFrame(data)
    
    if 'Ticker' in df.columns and df.columns[0] != 'Ticker':
        cols = ['Ticker'] + [col for col in df.columns if col != 'Ticker']
        df = df[cols]
    
    df['DateObj'] = pd.to_datetime(df['Date'])
    df = df.sort_values('DateObj')
    df = df.drop('DateObj', axis=1)
    
    df.to_csv(filename, index=False)
    return len(df)

def main():
    os.makedirs('output', exist_ok=True)
    
    for ticker, company in companies.items():
        posts = scrape_subreddit_posts(company, ticker)        
        output = f"output/reddit_{company}_sentiment.csv"
        store_as_csv(posts, output)

if __name__ == "__main__":
    main()