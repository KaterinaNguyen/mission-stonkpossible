## 1. Hypothesis Testing Component

### Methodology and Justification

**Statistical Tests Used:**
* We used the **independent samples t-test:** to compare the means of stock volatility and price change between two independent groups (e.g., high vs. low Reddit volume days, tech vs. consumer goods stocks following negative sentiment). We chose this because we are comparing the means of a continuous variable between two distinct categories.
* We used the **chi-squared test of independence:** to determine if there is a significant association between two categorical variables (Reddit sentiment polarity and next-day stock price direction). We shose this because we are examining the relationship between nominal categories.

**Alternatives We Considered:** Based on the techniques introduced in lecture, we felt that the two test we use were the best fit for our purposes. However, we considered a few other tests that we learned about in class--NOVA if we were comparing more than two groups and the Mann-Whitney U test if normality assumptions for t-test were not met, etc. For NOVA, we were never comparing more than two groups, and, for the Mann-Whitney U test, our data always followed the normality assumptions for t-test that we used.

**Metric for Success/Failure:** The primary metric was the **p-value** associated with each test statistic (t-statistic, chi2-statistic). A conventional significance level of 0.05 was used. If p < 0.05, the null hypothesis was rejected, indicating statistical significance.

**Data Handling:** We didn't have to do any data cleaning in this step, as we had already cleaned and restructued our datasets for our data deliverable. We had to establish a few thresholds to differentiate high and low volume days, sentiment categorization, and stock price changes. 

**Challenges:** We faced two major challenges through our hypothesis testing, defining meaningful categories for categorical analysis and ensuring our datasets were large enough to yield statistically significant results. When analyzing Reddit Volume vs. Stock Volatility, converting a continuous variable like 'Reddit volume' into discrete categories like 'Low' and 'High' involved subjective decisions about cut-off points. We landed on using quantile-based cut-offs instead of pre-defined volume thresholds, as there was a lot of variation in the exact volumes of Reddit posts. We also had to ensure our final chosen categories were not only statistically appropriate but also practically relevant to the research question. We knew that the results would be highly sensitive to these initial categorization choices, and spliting the discrete categories into 25th- percentile and the 75th+ percentile made the most sense for unskewed hypothesis testing. Additionally, ensuring we had adequate statistical power, especially during initial exploratory phases with smaller datasets, was a recurring concern. When we obtained non-significant results, we had to carefully consider whether this truly indicated the absence of an effect or if our sample size was simply insufficient to detect a potentially meaningful difference. Communicating the limitations related to power and the careful interpretation of p-values (avoiding equating non-significance with proof of the null hypothesis) was an essential, but challenging, part of the process. If we had more time and could scale our project to millions of datapoints, we would love to circumnavigate this issue and potentially draw more convinving conclusions accepting or rejecting out hypotheses.



### Hypothesis 1: Reddit Volume vs. Stock Volatility
**Null Hypothesis (H0):** There is no difference in stock volatility between high and low Reddit volume days.
**Alternative Hypothesis (H1):** Stock volatility is different between high and low Reddit volume days.

**Test Used:** Independent Samples T-test.
**Results:**
* t-statistic = -9.2890
* p-value = 0.0000

**Interpretation:** Since the p-value (0.0000) is less than 0.05, we **reject the null hypothesis**. There is a statistically significant difference in stock volatility between high and low Reddit volume days. The negative t-statistic suggests that stock volatility tends to be lower on days with high Reddit volume.
**Confidence & Reaction:** The extremely low p-value provides high confidence in this result. Intuitively, this might be slightly counter-intuitive, as one might expect high discussion volume (hype) to correlate with *higher* volatility. Perhaps high volume indicates broader awareness, leading to more efficient pricing or stabilization after an initial move.


### Hypothesis 2: Sentiment vs. Stock Price Direction
**Null Hypothesis (H0):** There is no association between Reddit sentiment and next-day stock price direction (the variables are independent).
**Alternative Hypothesis (H1):** There is an association between Reddit sentiment and next-day stock price direction (the variables are not independent).

**Test Used:** Chi-Squared Test of Independence.
**Results:**
* Chi2-statistic = 1.5768
* p-value = 0.4546
* Contingency Table:
    ```
    price_change_next_day  down   up
    sentiment
    negative                485   57
    neutral                1953  216
    positive                835  108
    ```

**Interpretation:** Since the p-value (0.4546) is greater than 0.05, we **fail to reject the null hypothesis**. There is no statistically significant association found between the simple polarity of Reddit sentiment on one day and whether the stock price goes up or down the next day based on this test.
**Confidence & Reaction:** Confidence is moderate-to-low, as guided by our p-value of 0.4546. The result aligns with the general difficulty of predicting short-term stock direction. Simple sentiment polarity might be too coarse a measure, or its effect might be overshadowed by other market factors.


### Hypothesis 3: Industry Differences in Negative Sentiment Impact
**Null Hypothesis (H0):** The average price change following negative sentiment is not significantly different between tech and consumer goods stocks.
**Alternative Hypothesis (H1):** The average price change following negative sentiment is significantly different between tech and consumer goods stocks.

**Test Used:** Independent Samples T-test.
**Results:**
* t-statistic = -1.3442
* p-value = 0.1794

**Interpretation:** Since the p-value (0.1794) is greater than 0.05, we **fail to reject the null hypothesis**. Based on this test, there is no statistically significant difference in the average next-day price change between tech and consumer goods stocks following days with negative Reddit sentiment.
**Confidence & Reaction:** Confidence is moderate; while it is not less than our p-value threshold, this test yielded more significant results than Hypothesis 2. This result suggests that broad negative sentiment's impact isn't strongly sector-specific in this dataset, or that other factors within sectors create too much noise to detect a difference. It's possible that specific types of negative sentiment (e.g., product issues vs. financial concerns) could have different effects, which we didn't differentiate in our data scraping.

---

## 2. Machine Learning Component

### Technique 1: K-Means Clustering (Unsupervised Learning)

**Algorithm Choice & Rationale:** K-Means clustering was used to identify natural groupings (clusters) within the data based on stock behavior and associated social media metrics (sentiment, mention counts, engagement levels) without predefined labels. As an unsupervised method, it's suitable for discovering underlying patterns and structures in the data related to "hype cycles" or distinct behavioral modes.

**Alternatives We Considered:** We primarily considered K-Means due to its simplicity, computational efficiency, and the interpretability of its cluster centroids, which represent the 'average' member of each cluster. While Hierarchical Clustering could have revealed nested structures and DBSCAN could have identified arbitrarily shaped clusters and handle noise, K-Means was sufficient for our initial goal of identifying distinct, relatively spherical groupings based on mean feature values. The clear definition of cluster centers aided in characterizing the different modes of stock/social media behavior (e.g., "Low Activity," "High Hype").

**Metric(s) for Success/Evaluation:**
* We used the **Elbow Method & Silhouette Score** to determine the optimal number of clusters. After playing around with differenet parameters, we determined k=3 was the optimal size for k, as shown in `kmeans.py`'s `perform_elbow_method`.
* We also conducted an evaluation involved analyzing the **Cluster Characteristics** (mean values of features like sentiment, mentions, returns, volatility, calculated in `analyze_clusters` function) of the identified clusters to see if they represented meaningful, distinct patterns.

**Data Handling:** The analysis used 307 observations with features including sentiment scores, mention counts, and engagement levels. Feature scaling was crucial and applied, as K-Means relies on Euclidean distance, and features with larger ranges could disproportionately influence the clustering. The `process_data` function in `kmeans.py` explicitly calls a `normalize_column` function for 'Sentiment Score', 'volume', 'volatility', 'mention_count', 'engagement_level', and 'next_day_return'. This function performs min-max normalization, scaling each feature to a range between 0 and 1, ensuring all features contributed more equally to the distance calculations.

**Challenges:** A key challenge was interpreting the practical meaning of the resulting clusters. While the metrics clearly differentiated them (in `analyze_clusters`), translating these quantitative differences (e.g., Cluster 0's moderate sentiment, low mentions, high return, high volatility) into descriptive labels like "Stable Growth?" required careful consideration and domain understanding. We also addressed the sensitivity of K-Means to initial centroid placement by using `n_init=10` in the `KMeans` constructor (`kmeans_grouping_analysis` function), which runs the algorithm multiple times with different initializations and selects the best result based on inertia. Finally, ensuring appropriate feature scaling was vital; failing to normalize (as done in `process_data`) would likely have led to clusters dominated by features with larger absolute values, like volume or engagement level, rather than reflecting a balance across all metrics. Determining the optimal 'k' also required judgment to be 3, relying on both the Elbow Method and Silhouette Scores (`perform_elbow_method`), which suggested slightly different optimal values.

**Results:**
* Three distinct clusters were identified:
    * **Cluster 0 (Stable Growth?):** Moderate positive sentiment, low mentions, highest next-day return, high volatility.
    * **Cluster 1 (Low Activity):** Lowest sentiment, medium mentions, lowest next-day return, lowest volatility.
    * **Cluster 2 (High Hype):** Highest positive sentiment, highest mentions, highest engagement, moderate next-day return, highest volatility.
* Higher engagement levels (Cluster 2) corresponded with higher volatility.
* Combinations of social metrics revealed patterns not apparent from sentiment alone.
* An auxiliary OLS regression in the `linear_regression` function showed a marginally significant (p=0.053) positive relationship between normalized sentiment and volatility, though sentiment alone had low explanatory power (R-squared=0.012).

**Interpretation:** The clustering successfully identified distinct modes of stock behavior linked to social media activity. It suggests that different combinations of sentiment and volume/engagement correlate with different risk/return profiles (e.g., high hype doesn't necessarily mean highest returns but does mean high volatility). While simple sentiment has weak predictive power alone, clustering based on multiple social factors reveals potentially useful patterns. Satisfaction with the results comes from identifying these distinct, interpretable clusters.


### Technique 2: K-Nearest Neighbors (KNN) (Supervised Learning)

**Algorithm Choice & Rationale:** KNN was used for a classification task: predicting whether a stock would experience a "Significant Move" (defined as >1% price change, with `SIGNIFICANT_MOVE_THRESHOLD = 0.01`) based on Reddit features from our scrapped data. KNN is a non-parametric, instance-based learner suitable for classification when decision boundaries might be non-linear. It predicts the class of a data point based on the majority class of its 'k' nearest neighbors in the feature space.

**Alternatives We Considered:** We considered several alternatives; Logistic Regression was an option for its interpretability, but we suspected potentially non-linear relationships between Reddit features and stock moves, which KNN handles more naturally. Support Vector Machines are powerful but can be more complex to tune. Decision Trees/Random Forests were strong contenders, due to their robustness and built-in feature importance measures. However, we ultimately chose KNN for its relative simplicity, intuitive mechanism (similarity-based prediction), and its non-parametric nature, which makes no strong assumptions about the underlying data distribution. We also felt it was a good starting point for exploring the predictive power of local feature patterns.

**Metric(s) for Success/Evaluation:**
* **Accuracy:** Overall percentage of correct predictions (both significant and non-significant moves).
* **F1 Score:** The harmonic mean of precision and recall, providing a better measure for potentially imbalanced datasets (where significant moves might be rarer).
* **Confusion Matrix:** Used to visualize performance, showing True Positives, True Negatives, False Positives, and False Negatives for each ticker.
* **Feature Importance:** Analyzed using permutation importance (`feature_importance` function in `knn.py`) to understand which Reddit metrics were most influential.

**Validation:** The validation strategy involved two main steps, as implemented in the `train_knn_model` function in `knn.py`. First, the data for each ticker was split into a training set (80%) and a testing set (20%) using `train_test_split` with `stratify=y` to handle potential class imbalance. Second, k-fold cross-validation (with k=3, or k=2 if minority class samples were very low) was used within the training set through `GridSearchCV` to find the optimal hyperparameters (`n_neighbors`, `weights`) for the KNN model based on the F1 score. The final model performance was then evaluated on the held-out test set using Accuracy, F1 score, and the confusion matrix.

**Regularization:** No explicit regularization techniques like L1 or L2 were applied, as these are not standard for the KNN algorithm. However, we performed implicit feature selection by defining a specific list of features (`features = ['Avg_Sentiment', 'Post_Volume', 'Sentiment_StdDev', 'positive_ratio', 'negative_ratio', 'neutral_ratio', 'Volume_Change', 'Volatility']`) in `knn.py`'s `analyze_ticker` function to feed into the model, rather than using all available columns. While not a formal regularization method, this selection process focuses the model on the most likely relevant predictors. No dimensionality reduction techniques like PCA were employed prior to training the KNN model.

**Data Handling:** Data preparation involved several steps implemented in `knn.py`. Feature scaling was essential and performed using `StandardScaler` in the `train_knn_model` function. This standardized features by removing the mean and scaling to unit variance, which is critical for KNN as it prevents features with larger ranges from dominating the distance calculations. The target variable, 'Significant_Move', was created in the `create_features` function. It involved calculating the next-day percentage return (`Next_Day_Return = stocks['Return'].shift(-1)`) and then creating a binary variable: 1 if the absolute value of `Next_Day_Return` was greater than the `SIGNIFICANT_MOVE_THRESHOLD` (set to 0.01, or 1%), and 0 otherwise. Rows with NaN values resulting from calculations like `pct_change()` or `rolling()` were dropped (`merged_data.dropna()`) before training.

**Challenges:** We encountered several challenges inherent to KNN. Choosing the optimal 'k' was addressed systematically using `GridSearchCV` within `train_knn_model`, preventing arbitrary selection. While we didn't use an extremely high number of features, the 'curse of dimensionality' is always a background concern with distance-based methods; ensuring features were relevant was important. Sensitivity to feature scaling was directly addressed by using `StandardScaler`. Handling potentially imbalanced classes (fewer days with significant moves than without) was addressed by using `stratify=y` in `train_test_split` and evaluating with the F1 score alongside accuracy. We also included DEBUG` prints and warnings in the code for cases with very few samples in the minority class, which could still affect model reliability despite stratification. Finally, the interpretability of "why" a specific prediction was made is less direct in an KNN analysis compared to techniques like logistic regression, but permutation importance provided insights into overall influence of certain features.

**Results:** The model's performance varied significantly across different stocks:
* **High Performers (TSLA, NVDA):** High Accuracy (~73-78%) and very high F1 Scores (~85%). The model effectively predicted significant moves for these volatile tech stocks. Feature importance varied: positive sentiment dominated for TSLA, while negative sentiment and sentiment variability were key for NVDA.
* **Medium Performer (KO):** Highest Accuracy (~85%) but moderate F1 Score (~50%). Excellent at predicting "No Move" but missed most significant moves. Volume-based features (Volume_Change, Post_Volume) and sentiment variability were most important, not average sentiment.
* **Low Performers (AAPL, WMT):** Low Accuracy (~60-62%) and low F1 Scores (~42%). The model struggled for these stocks. For AAPL, average sentiment and volume change were important. For WMT, sentiment variability (consensus) and negative sentiment had inverse relationships with moves, while volume increases were positively correlated.

**Interpretation:** The KNN model demonstrated that Reddit features can have predictive power for significant stock moves, but its effectiveness is highly dependent on the specific stock.
In determining our accuracy and success, our satisfaction varies by ticker. High F1 scores for TSLA/NVDA suggest the model is genuinely useful there. The high accuracy but low F1 for KO indicates the model learned the base rate (most days have no significant move) but failed to capture the target events well. Low scores for AAPL/WMT suggest Reddit data, as used here, is insufficient or less relevant for predicting their moves. We believe these results may be a result of a phenomenon where volatile stocks like TSLA/NVDA might be more influenced by retail sentiment captured on Reddit, while stable stocks like KO might be driven more by institutional factors or broader market trends not reflected well in specific subreddit discussions. The feature importances differing by stock support the idea that the relationship between Reddit activity and market reaction is company-specific. Our confidence varied greatly by company, as we had high confidence in predictions for TSLA/NVDA, but low confidence for AAPL/WMT. Interestingly, confidence in KO predictions was high for non-significant moves, and low for significant ones.

---

## 3. Overall Interpretation and Reflection

**Results vs. Initial Belief:** Some results contrasted with initial intuition. We might have initially expected a clearer, positive link between average sentiment and next-day returns (Hypothesis 2), but the analysis showed this wasn't statistically significant overall. The finding that simple sentiment polarity wasn't directly predictive reinforces the complexity of market dynamics. Similarly, the K-Means finding (Cluster 0) showing high returns with low mention counts was somewhat counterintuitive to a simple "more hype equals more return" belief. The KNN results, however, did align well with expectations: the model performed best for stocks often considered more influenced by retail/social media ("meme stocks" like TSLA, NVDA) and struggled with more traditional, stable stocks (AAPL, WMT, KO), suggesting the relevance of Reddit data varies as anticipated. The high F1 for TSLA/NVDA supports their sensitivity to social signals.

**Appropriateness of Tools:**
* **Hypothesis Testing:** T-tests and Chi-squared tests were appropriate for the specific questions asked (comparing means, testing association). While appropriate for the defined hypotheses, these tests offer limited insight into the *magnitude* or *temporal dynamics* of relationships. Simple correlation analysis between sentiment/volume metrics and returns/volatility could have complemented the t-tests by quantifying the strength and direction of linear or monotonic relationships. Given the time-series nature of the data, methods like Granger causality tests could have explored whether Reddit metrics statistically *predict* future market movements, going beyond simple association. Basic time series models could have also been used to model stock prices directly, potentially incorporating Reddit metrics as exogenous variables.

* **Machine Learning:** K-Means was suitable for exploratory analysis and pattern discovery. K-Means served its exploratory purpose well. KNN was a reasonable choice for the classification task, though its performance varied. For the classification task, while KNN provided a baseline, a more complex technique like a Random Forest model would be an interesting next step with more time. Random Forests often perform well on tabular data, are less sensitive to feature scaling than KNN, handle non-linearities, and might provide robust feature importance measures that could corroborate or contrast with the permutation importance used for KNN. Given the temporal aspect, next steps could also include exploring time-series specific models. An LSTM (Long Short-Term Memory) network could potentially also capture complex temporal dependencies between sequences of Reddit activity and subsequent market behavior, though this would require significantly more data and computational resources.

**Data Adequacy:** The adequacy of our data varied between analyses. The scope, focusing on specific stock-related subreddits was targeted but could have missed relevant discussions happening in broader forums like r/wallstreetbets or r/investing, especially during major market events. The timeframe (June-Dec 2024) captured several months but might not have been long enough to generalize across different market regimes (ie. bull vs. bear markets). Linking Reddit data precisely to market timing also ran into many issues of market noise and issues with timing; we aggregated sentiment daily, but posts made late in the day could influence the next day's trading, while posts early in the day might influence the same day's close. This aggregation could smooth over potentially important intraday dynamics, especially in a stock market that closes in the afternoon, while Reddit commentary runs around the clock. Additionally, the varying KNN performance strongly suggests the data's relevance and signal quality differed significantly across the chosen stocks. Specifically, for AAPL and WMT, the data might have been inadequate or noisy. Our K-Means analysis indicated that combining multiple social metrics (sentiment, volume, engagement) provided more insight than sentiment alone, suggesting the richness of the data was beneficial.

In future renditions of this project, we have several aspects in our data that we could improve upon. Sentiment analysis limitations were significant, and our sentiment-defining tools likely struggle with sarcasm, satire, financial jargon, complex context, and identifying the target of the sentiment accurately within a post. Reddit data also naturally contains noise, including off-topic discussions, spam, and potential manipulation through bots or coordinated campaigns, which could distort genuine sentiment signals. With more time, we could employ more sophisticated NLP models (e.g., transformer-based models like BERT fine-tuned for financial text) could improve sentiment accuracy and context understanding. Implementing bot detection algorithms or filtering based on user account age/activity could also help mitigate manipulation. Advanced feature engineering could capture more nuanced signals, such as sentiment momentum (rate of change), user influence scores, topic modeling within posts, or network analysis of user interactions. Additionally, incorporating other data sources– like financial news sentiment, broader market indices, options market data, or indicators of institutional trading flow – would make our predictive model more robust, as Reddit sentiment is only one piece of a complex puzzle.