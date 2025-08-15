### Output printed
<img width="763" alt="Screenshot 2025-04-20 at 8 54 19 PM" src="https://github.com/user-attachments/assets/630e09ee-280a-41d8-bb31-e8acdc7ea0f6" />


### Notes
## Aims
- relationship between social media activity and stock market behavior
- analyzing how sentiment/engagement on Reddit impact stock price movements and volatility
- goes beyond simple sentiment polarity to explore complete "hype cycles" as potential leading indicators for market fluctuations

## Our approach using K-Means Clustering (unsupervised learning)
- Used K-Means clustering to identify natural groupings in stock behavior based on social media metrics
- Extra: applied OLS regression to quantify relationship between sentiment and market volatility
- Analyzed 307 observations with multiple features including sentiment scores, mention counts, and engagement levels

## Results

### Cluster Analysis
- **Three distinct clusters identified:**
  - **Cluster 0 (73 data points):** Moderate positive sentiment (0.069), low mention count (2.52), highest next-day return (0.349), high volatility (2.453)
  - **Cluster 1 (234 data points):** Lowest sentiment (0.009), medium mention count (3.80), lowest next-day return (0.139), lowest volatility (1.148)
  - **Cluster 2 (69 data points):** Highest positive sentiment (0.076), highest mention count (13.35), highest engagement (1.747), moderate next-day return (0.279), highest volatility (2.504)

### Regression Analysis (not main focus, just added for in case)
- Positive relationship between normalized sentiment and volatility (coefficient: 1.6573)
- Marginally significant relationship (p=0.053) suggesting that more positive sentiment correlates with increased volatility
- Low R-squared (0.012) indicates sentiment alone explains only a small portion of volatility variance

### Overall observations
- 3D cluster visualization reveals distinct groupings based on sentiment, mentions, and stock behavior
- Higher engagement levels in Cluster 2 correspond with higher volatility
- Market cap visualization shows different behavior patterns between large and mid-cap stocks
- Reddit sentiment shows a weak positive correlation with next-day volatility
- Elbow method and silhouette score analysis supports optimal k=3 clusters

- Social media activity does appear to have measurable relationship with stock behavior, but with different patterns:
  - High mention counts + high sentiment (Cluster 2) → High volatility + moderate returns
  - Moderate sentiment + low mention counts (Cluster 0) → Higher returns + high volatility
  - Low sentiment + moderate mention counts (Cluster 1) → Low returns + stable prices
- The most active social media discussion cluster (Cluster 2) shows 4x higher mention counts and 4x higher engagement than other clusters
- While sentiment alone is a weak predictor, combinations of social metrics show promise for identifying market patterns

## Other relevant details printed out in terminal 
<img width="627" alt="Screenshot 2025-04-20 at 8 53 34 PM" src="https://github.com/user-attachments/assets/e26b820e-a905-4dbb-b038-68091cbadb0c" />


