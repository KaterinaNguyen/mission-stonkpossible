# AAPL

## Confusion Matrix

- Top-left (14): These are true negatives. The model correctly predicted "No Move" 14 times when there actually was no significant price movement.

- Top-right (2): These are false positives. The model incorrectly predicted a "Significant Move" 2 times when there actually was no significant movement.

- Bottom-left (9): These are false negatives. The model incorrectly predicted "No Move" 9 times when there actually was a significant price movement.

- Bottom-right (4): These are true positives. The model correctly predicted a "Significant Move" 4 times when there actually was a significant price movement.

Conclusion: Model is better at correctly identifying when there won't be a significant move (14 correct vs 2 incorrect) but struggles more with identifying when there will be a significant move (4 correct vs 9 incorrect).

## Feature Importance Graphs

- Avg_Sentiment and Volume_Change are tied as the most important features with the highest importance values (~0.040), significantly outperforming all other features

  - This suggests that both the average sentiment tone and changes in discussion volume are strong predictors of Apple's stock price movements

- Post_Volume and Volatility form a second tier of importance (around 0.030)

- positive_ratio and Sentiment_StdDev have moderate importance (around 0.020)

- neutral_ratio and negative_ratio appear to have minimal or no importance for Apple stock predictions (values near zero)

Conclusion: The model indicates that for Apple, monitoring shifts in overall sentiment tone and sudden changes in discussion volume would be the most effective strategy for predicting significant price movements, while the ratio of positive vs. negative posts matters less than the aggregate sentiment.

# KO

## Confusion Matrix

- True Negatives (22): The model correctly predicted "No Move" 22 times.

- False Positives (0): The model never incorrectly predicted a significant move when there wasn't one.

- False Negatives (4): The model incorrectly predicted "No Move" 4 times when there actually was a significant movement.

- True Positives (2): The model correctly predicted "Significant Move" only 2 times.

Conclusion: Model is very conservative, rarely predicting significant moves. It's excellent at identifying when the stock won't move significantly but misses most opportunities to predict when it will.

## Feature Importance Graph

- Volume_Change (0.12): Suggests that sudden shifts in discussion volume (regardless of sentiment) are the strongest predictor of significant price movements for KO. This could indicate that Coca-Cola, as a consumer staple company, responds more to changes in broad market attention than to specific sentiment trends.

- Post_Volume (0.10): The absolute number of daily posts is the second most important feature, reinforcing that the quantity of discussion is more predictive than its quality for KO.

- Sentiment_StdDev (0.09): The high importance of sentiment variability indicates that disagreement among Reddit users about Coca-Cola (rather than consensus) may signal upcoming price movements. When opinions become more polarized, price changes are more likely.

- Avg_Sentiment (0.01): Notably, the actual sentiment direction has minimal importance for KO, indicating that for consumer staples like Coca-Cola, whether people feel positive or negative matters far less than how much they're talking about it.

Conclusion: This aligns with the trend that price movements appear more driven by changes in attention than by sentiment shifts.

# NVDA

## Confusion Matrix

- True Negatives (0): The model never correctly predicted "No Move."

- False Positives (7): The model incorrectly predicted "Significant Move" 7 times when there wasn't one.

- False Negatives (1): The model rarely missed actual significant movements.

- True Positives (21): The model correctly predicted "Significant Move" 21 times.

Conclusion: Model shows the opposite behavior - it's heavily biased toward predicting significant moves. This makes sense for a volatile tech stock like NVIDIA, which frequently experiences large price movements.

## Feature Importance Graph

- negative_ratio (0.028): The dominant positive importance value indicates that increases in negative sentiment strongly predict NVIDIA stock movements, suggesting the market may be particularly sensitive to negative news or opinions about NVIDIA. This could reflect NVIDIA's high-growth, high-valuation status where negative sentiment might trigger stronger price reactions.

- Sentiment_StdDev (0.012): The second highest positive importance suggests that when opinions become more varied and less consensual, significant price movements often follow. This indicates that disagreement in the community is a stronger signal than agreement.

- Volume_Change (-0.015): The notable negative importance is particularly interesting, suggesting an inverse relationship where decreases in discussion volume correlate with price movements. This counterintuitive finding might indicate that when discussion quiets down after periods of high activity, price adjustments often follow.

- neutral_ratio (-0.010): The negative importance of neutral sentiment suggests that when indifferent opinions increase, significant price movements become less likely - implying that NVIDIA stock responds most to polarized opinions.

Conclusion: Model reflects that sentiment polarization and negativity are particularly predictive of price movements, while periods of neutral sentiment or changing discussion volume have inverse relationships with price action.

# TSLA

# Confusion Matrix

- True Negatives (1): The model rarely correctly identified "No Move" days.

- False Positives (6): The model incorrectly predicted "Significant Move" 6 times.

- False Negatives (0): The model never missed a significant movement.

- True Positives (20): The model correctly predicted "Significant Move" 20 times.

Conclusion: Model for Tesla is biased toward predicting significant movements, which aligns with Tesla's known price volatility.

## Feature Importance Graph:

- positive_ratio (0.058): By far the most important feature with an overwhelming margin, suggesting that positive sentiment on Reddit is exceptionally predictive of Tesla's price movements. This aligns with Tesla's reputation as a company with passionate supporters whose sentiment often precedes market movements.

- neutral_ratio (0.045) and Sentiment_StdDev (0.045): These equally important second-tier features suggest that both consensus neutral opinions and sentiment variability are moderately predictive. The high importance of neutral_ratio is particularly interesting, indicating that when sentiment shifts from polarized to neutral, significant price movements often follow.

- Volume_Change (0.040): Changes in discussion volume rank fourth, still with substantial importance, showing that shifts in attention to Tesla correlate with price movements, though not as strongly as sentiment direction.

- negative_ratio (0.005): The minimal importance of negative sentiment is remarkable, suggesting that negative opinions about Tesla on Reddit have little predictive power for stock movements. This could indicate that the market either discounts negative Tesla sentiment or that Tesla's stock is more driven by positive sentiment from supporters than negative sentiment from critics.

Conclusion: Model supports the narrative that Tesla's stock movements are uniquely driven by positive sentiment surges, with negative sentiment having minimal impact - reflecting its position as a stock with a particularly dedicated retail investor following.

# WMT

## Confusion Matrix

- True Negatives (13): The model correctly predicted "No Move" 13 times.

- False Positives (6): The model incorrectly predicted "Significant Move" 6 times.

- False Negatives (5): The model missed 5 actual significant movements.

- True Positives (4): The model correctly predicted "Significant Move" 4 times.

Conclusion: Model shows more balanced predictions but still struggles with accuracy for significant movements.

## Feature Importance Graph

- Sentiment_StdDev (-0.10): The extremely high negative importance is the most striking feature, suggesting that decreased variability in sentiment (more consensus) strongly predicts Walmart stock movements. This inverse relationship indicates that when Reddit users agree more about Walmart, significant price movements are more likely to follow.

- Avg_Sentiment (-0.04), Volatility (-0.03), negative_ratio (-0.025), neutral_ratio (-0.025): These features all show moderate negative importance, suggesting that decreases in these metrics correlate with significant price movements. Particularly interesting is that decreased average sentiment (more negative overall) can predict price movements.

- Post_Volume (0.015) and Volume_Change (0.015): These are the only features with positive importance values, indicating that increases in discussion volume and changes in that volume are predictive of price movements, but in the opposite direction from the sentiment metrics.

Conclusion: Model suggests when sentiment becomes more consensual, negative, or less volatile, price movements are more likely to follow. This could reflect Walmart's position as a defensive retail stock that often moves counter to market sentiment or indicates that the Reddit community's sentiment on Walmart may lag rather than lead market movements.

# Ticker Performance Comparison

## Accuracy by Ticker Graph

- KO (Coca-Cola) has the highest accuracy at approximately 85%, meaning your model correctly predicted whether there would be a significant price movement (>3%) or not about 85% of the time.

- TSLA (Tesla) shows good accuracy around 78%.

- NVDA (NVIDIA) follows with accuracy around 73%.

- AAPL (Apple) and WMT (Walmart) have the lowest accuracy scores, both around 60-62%.

## F1 Score by Ticker Graph

- TSLA and NVDA show remarkably high F1 scores around 85%, significantly outperforming the other stocks.

- KO has a moderate F1 score around 50%, despite having the highest accuracy.

- AAPL and WMT have the lowest F1 scores, both around 42%.

## Conclusions from Both Graphs

- TSLA and NVDA: High accuracy (~73-78%) AND high F1 scores (~85%) - This is the gold standard, indicating:

  - The model works consistently well across both classes
    Reddit sentiment truly captures factors that drive significant movements
  - These predictions would be most reliable for trading decisions

- KO (Coca-Cola): Highest accuracy (~85%) BUT moderate F1 score (~50%) - This reveals:

  - The model is likely predicting "no significant movement" most of the time
  - When significant movements do occur, the model often misses them
  - The accuracy is high because most days don't have significant movements

- AAPL and WMT: Low on both metrics - This suggests:
  - Reddit sentiment has limited predictive power for these stocks
  - These communities may not represent the investor sentiment that moves these stocks
  - Alternative data sources might be needed
