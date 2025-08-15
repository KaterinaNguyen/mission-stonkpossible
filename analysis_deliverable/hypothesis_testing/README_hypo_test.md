Results:

** Hypothesis 1: Reddit Volume vs. Stock Volatility **
t-statistic = -9.2890, p-value = 0.0000

Notes:
- H0 (Null Hypothesis): There is no difference in stock volatility between high and low Reddit volume days.
H1 (Alternative Hypothesis): Stock volatility is different between high and low Reddit volume days (could be higher or lower).
- p < 0.05 → Reject the null hypothesis
- There is a statistically significant difference in volatility between high and low Reddit volume days.
- Since the t-statistic is negative, it likely means volatility is lower on high-volume Reddit days.

** Hypothesis 2: Sentiment vs. Stock Price Direction ** 
chi2-statistic = 1.5768, p-value = 0.4546
Contingency Table:
price_change_next_day  down   up
sentiment                       
negative                485   57
neutral                1953  216
positive                835  108

Notes:
- H0 (Null Hypothesis): There is no association between Reddit sentiment and next-day stock price direction. (Sentiment and direction are statistically independent)
H1 (Alternative Hypothesis): There is an association between Reddit sentiment and next-day stock price direction. (Sentiment and direction are not independent)
- p > 0.05 → Fail to reject the null hypothesis
- No statistically significant association between sentiment polarity (positive/neutral/negative) and whether the stock goes up or down the next day.

** Hypothesis 3: Industry Differences in Negative Sentiment Impact **
t-statistic = -1.3442, p-value = 0.1794

Notes:
- H0 (Null Hypothesis): The average price change following negative sentiment is not significantly different between tech and consumer goods stocks.
H1 (Alternative Hypothesis): The average price change following negative sentiment is significantly different between tech and consumer goods stocks.
- p > 0.05 → Fail to reject the null hypothesis
- There’s no statistically significant difference in how tech vs. consumer goods stocks respond (price-wise) to negative sentiment.