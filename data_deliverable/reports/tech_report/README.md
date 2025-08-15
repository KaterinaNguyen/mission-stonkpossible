# Technical Report

## 1. How many data points are there in total?
We collected **5,903 data points** in total. The stock data (`yahoo_finance_data.csv`) has **730 daily records** across five companies (Tesla, Apple, Coca-Cola, Walmart, Nvidia) from June to December 2024. The Reddit sentiment data combines posts from five separate files (one for each company) and has **5,173 unique posts**. Each Reddit post includes a title, sentiment score, ticker, and date.

## 2. How many are there in each group you care about?
We broke Reddit sentiment into three categories: positive, negative, and neutral. Out of the 5,173 posts:
- **Positive sentiment (>0):** 2,225  
- **Negative sentiment (<0):** 1,848  
- **Neutral sentiment (=0):** 1,100  

Post volume per company:
- Apple: 822 posts  
- Walmart: 625 posts  
- Tesla: 1,635 posts  
- Nvidia: 429 posts  
- Coca-Cola: 1,662 posts  

There’s clearly more activity around companies like Tesla and Coca-Cola, which could impact how well our models generalize across different tickers.

## 3. Is the dataset of a reasonable size?
Yes. it meets and exceeds the size requirement for a capstone. The stock data alone has 730 records, and the Reddit data brings in over 5,000 posts. That will be enough to run meaningful models and hold out a portion for validation.

## 4. Do you think this is enough data to perform your analysis later on?
Yes. The stock dataset has enough coverage for time series modeling, and the Reddit dataset gives us rich signals for sentiment and hype. We’re planning to match sentiment trends to stock price and volume movement — and we have the data to do that.

## 5. What are the identifying attributes?
Each stock entry is identified by `symbol` and `date`. Reddit entries use a combo of `Ticker`, `Date`, and `Title` to make sure each post is uniquely matched to the stock timeline.

## 6. Where is the data from?
Stock prices came from the **Yahoo Finance API** using `yfinance`. Reddit posts were pulled from the **Pushshift API**, which is an open archive of Reddit content.

## 7. How did you collect your data?
We wrote two Python scripts:
- `scrape_yf_data.py` grabs stock data for each company and saves it to one file.
- `scrape_reddit_data.py` queries Reddit using Pushshift, grabs all relevant posts for each company, and saves them into separate files.

## 8. Is the source reputable?
Yes. Yahoo Finance is a standard in financial data. Pushshift is widely used in research, though Reddit content itself can be noisy since it’s user-generated.

## 9. How did you generate the sample? Is it representative?
We focused on the period from **June to December 2024** because that timeframe covers major macro trends like the U.S. presidential election and tariff shifts. It’s a relevant window for testing our hypothesis around sentiment-driven market movement. That said, Reddit attention isn’t evenly spread — Tesla gets way more posts than Nvidia, for example — so the dataset reflects those real-world imbalances.

## 10. Are there any other considerations?
The Reddit data is all public. We didn’t store usernames or any personally identifiable info, but it’s still worth noting that ethical concerns about scraping do exist. We’re only using post-level sentiment and treating everything as anonymized.

## 11. How clean is the data? Does it contain what you need?
Yes. after removing a few duplicates and converting types, the data is in good shape. All the key fields we need for analysis (sentiment, ticker, date, price, and volume) are clean and ready to go.

## 12. How did you check for the cleanliness of your data?
We:
- Checked for missing values (none in key fields)
- Removed duplicates using composite keys
- Validated ranges for stock prices and sentiment scores
- Parsed dates and numeric values correctly
- Flagged outliers in volume and price for transformation later

## 13. Did you implement any mechanism to clean your data?
Yes. We handled duplicates, forced types for dates and numbers, removed unnecessary fields (like Reddit authors), and made sure all values were in expected formats. We’ll scale or transform skewed fields when we model.

## 14. Are there missing values?
No. All critical fields are filled in.

## 15. Are there duplicates?
There were a few, mostly in the Reddit files, but we removed them using a composite key (`Ticker`, `Date`, `Title`). No major issues.

## 16. How is the data distributed? Are there outliers?
- Stock prices are skewed a bit — they range from ~$62 to ~$425.
- Volume has big outliers (some companies trade way more).
- Reddit sentiment ranges from about –0.93 to +0.97 and is centered close to zero.

We plan to normalize or log-transform features like volume and maybe sentiment for better model performance.

## 17. Are there any data type issues?
No. We cast all the right columns to date, float, or int where needed, and caught any invalid entries during cleaning.

## 18. Do you need to throw any data away?
Only exact duplicates. We didn’t remove anything else, since every post and price record could be useful.

## 19. Summarize any challenges or observations you have made since collecting your data. Then, discuss your next steps and how your data collection has impacted the type of analysis you will perform.
One challenge was the imbalance in Reddit activity between companies. Tesla and Coca-Cola had way more posts than others. Also, Reddit sentiment is tricky, as sarcasm, slang, and finance jargon don’t always get picked up well by basic sentiment models. We’re planning to amalgamate sentiment trends over time, merge them with daily price/volume data, and run models to test whether social media hype can actually predict price movement. Our next step is to build our models and start with some baseline regressions and time series forecasting.