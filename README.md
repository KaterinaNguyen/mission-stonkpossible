# Mission Stonkpossible: An Analysis of Reddit Sentiment Data in Relation to Stock Volume & Volatility

## Overview
This project analyzes the relationship between social media sentiment (Reddit) and stock market behavior across five major companies: Tesla (TSLA), Apple (AAPL), Coca-Cola (KO), Walmart (WMT), and NVIDIA (NVDA). Using machine learning and statistical methods, we explore how Reddit discussion volume, sentiment polarity, and engagement levels correlate with stock price movements and volatility.

## Description
Our comprehensive analysis examines whether social media activity can serve as a leading indicator for market fluctuations. We collected and analyzed over 5,900 data points spanning June-December 2024, including daily stock prices, trading volumes, and Reddit sentiment data. The project goes beyond simple sentiment analysis to explore complete "hype cycles" as potential predictors of market behavior.

The research combines hypothesis testing, unsupervised clustering, and supervised classification to understand how different patterns of social media engagement correlate with various risk/return profiles in the stock market. Our findings reveal that the predictive power of Reddit sentiment varies significantly across different companies, with volatile "meme stocks" showing stronger correlations than traditional blue-chip stocks.

## Project Poster
![Final Poster - Mission Stonkpossible](Final%20Poster%20-%20Mission%20Stonkpossible.png)

## Project Abstract
**[View Abstract (PDF)](abstract.pdf)**

## Documentation

This repository is organized into several components, each with detailed documentation:

### Core Analysis Components
- **[Analysis Deliverable](analysis_deliverable/Analysis_Deliverable.md)** - Overall interpretation and reflection
- **[Hypothesis Testing](analysis_deliverable/hypothesis_testing/README_hypo_test.md)** - Statistical analysis and significance testing
- **Machine Learning** - **[K-Means](analysis_deliverable/ml_models/kmeans)** clustering and **[KNN](analysis_deliverable/ml_models/knn/README_knn.md)** classification
- **[Visualizations](analysis_deliverable/visualizations/Visualization_Component.md)** - Interactive charts and statistical plots

### Data Documentation
- **[Data Specification](data_deliverable/data/README.md)** - Detailed data schema, cleaning processes, and quality metrics
- **[Technical Report](data_deliverable/reports/tech_report/README.md)** - Comprehensive analysis methodology and findings   

## Features

### Data Collection & Processing
- **Multi-source Data Integration**: Yahoo Finance API for stock data, Pushshift API for Reddit posts
- **Comprehensive Sentiment Analysis**: Advanced NLP processing of 5,173 Reddit posts
- **Time-series Alignment**: Precise temporal matching of social media activity with market data
- **Data Cleaning Pipeline**: Automated duplicate removal, type validation, and outlier detection

### Statistical Analysis
- **Hypothesis Testing**: Independent samples t-tests and chi-squared tests for statistical significance
- **Three Key Hypotheses**: Reddit volume vs. stock volatility, sentiment vs. stock price direction, industry differences in negative sentiment impact
- **Robust Statistical Methods**: Proper handling of categorical variables and continuous distributions

### Machine Learning Implementation
- **K-Means Clustering**: Unsupervised discovery of distinct market behavior patterns
- **K-Nearest Neighbors (KNN)**: Supervised classification for predicting significant price movements (>1%)
- **Cross-validation**: Rigorous model validation with stratified sampling
- **Feature Engineering**: Advanced metrics including sentiment volatility, engagement levels, and volume changes

### Visualization Suite
- **Interactive Dashboards**: Multi-dimensional cluster analysis with 3D scatter plots (based on K-Means Clustering)
- **Performance Metrics**: Comprehensive accuracy and F1-score comparisons across stocks (based on KNN)
- **Statistical Summaries**: Clear visualization of hypothesis test results
- **Feature Importance**: Radar plots (based on K-Means Clustering) and bar charts showing predictive feature rankings 

### Data Collection & Storage
- **Python**: Core programming language
- **pandas**: Data manipulation and analysis
- **yfinance**: Yahoo Finance API wrapper for stock data

### Machine Learning & Statistics
- **scikit-learn**: Machine learning algorithms
  - `KNeighborsClassifier`: KNN classification
  - `KMeans`: Unsupervised clustering
  - `classification_report`, `confusion_matrix`, `accuracy_score`, `f1_score`: Performance metrics
- **scipy.stats**: Statistical hypothesis testing
  - `ttest_ind`: Independent samples t-tests
  - `chi2_contingency`: Chi-squared tests of independence
- **numpy**: Numerical computations and array operations

### Statistical Modeling
- **statsmodels**: Advanced statistical analysis
  - `statsmodels.api`: OLS regression analysis

### Visualization
- **matplotlib.pyplot**: Core plotting functionality and 3D visualizations
- **seaborn**: Statistical data visualization and styling

## Quick Start Guide

### Prerequisites
```bash
pip install pandas numpy scikit-learn matplotlib seaborn scipy statsmodels yfinance requests pathlib
```

### Running the Complete Analysis
1. **Data Collection**:
   ```bash
   python scrape_yf_data.py
   python scrape_reddit_data.py
   ```

2. **Statistical Analysis**: 
   ```bash
   cd analysis_deliverable/hypothesis_testing
   python hypothesis_testing.py
   ```

3. **Machine Learning**:
   ```bash
   cd analysis_deliverable/ml_models/kmeans
   python kmeans.py

   cd analysis_deliverable/ml_models/knn
   python knn.py
   ```

4. **Visualizations**:
   ```bash
   cd analysis_deliverable/visualizations
   python make_visualizations.py
   ```

> 💡 **Tip**: Each component has its own detailed README with corresponding specific details

## Results Summary

### Hypothesis Testing Results
1. **Reddit Volume vs. Stock Volatility** (p < 0.001): Significant negative correlation - higher Reddit volume correlates with lower volatility
2. **Sentiment vs. Price Direction** (p = 0.455): No significant association between simple sentiment polarity and next-day price movement
3. **Industry Differences** (p = 0.179): No significant difference in negative sentiment impact between tech and consumer goods stocks

### Machine Learning Performance
- **K-Means Clustering**: Successfully identified 3 distinct behavioral clusters
  - Cluster 0: Moderate sentiment, low mentions, highest returns, high volatility
  - Cluster 1: Low activity across all metrics
  - Cluster 2: High hype, highest mentions, moderate returns, highest volatility

- **KNN Classification Results**:
  - **High Performers**: TSLA (78% accuracy, 85% F1), NVDA (73% accuracy, 85% F1)
  - **Medium Performer**: KO (85% accuracy, 50% F1)
  - **Low Performers**: AAPL (62% accuracy, 42% F1), WMT (60% accuracy, 42% F1)

### Key Insights
- Social media predictive power varies significantly by stock type
- "Meme stocks" (TSLA, NVDA) show stronger correlation with Reddit sentiment
- Traditional stocks (AAPL, WMT, KO) are less influenced by social media activity
- Feature importance differs across companies: positive sentiment dominates for TSLA, while negative sentiment and variability are key for NVDA

## Dataset Specification

### Data Sources
- **Stock Data**: Yahoo Finance API (730 daily records across 5 companies)
- **Reddit Data**: Pushshift API (5,173 posts across company-specific subreddits)
- **Time Period**: June 1, 2024 - December 31, 2024

### Data Distribution
- **Sentiment Categories**: 2,225 positive, 1,848 negative, 1,100 neutral posts
- **Post Volume by Company**: Tesla (1,635), Coca-Cola (1,662), Apple (822), Walmart (625), NVIDIA (429)
- **Data Quality**: No missing values in critical fields, comprehensive duplicate removal

## Contributors
Leanne Chia (Brown '27), Sophia Li (Brown '27), Katerina Nguyen (Brown '27), Grace Yang (Brown '27)

## Citations
1. Bollen, J., Mao, H., & Zeng, X. (2011). *Twitter mood predicts the stock market*. Journal of Computational Science, 2(1), 1–8. [https://doi.org/10.1016/j.jocs.2010.12.007](https://doi.org/10.1016/j.jocs.2010.12.007)  

2. Osipovich, A. (2021, January 27). *GameStop stock frenzy: What you need to know*. The Wall Street Journal.  
   [https://www.wsj.com/articles/gamestop-stock-frenzy-what-you-need-to-know-11611631400](https://www.wsj.com/articles/gamestop-stock-frenzy-what-you-need-to-know-11611631400)  

3. Zhang, X., Fuehres, H., & Gloor, P. A. (2020). *Predicting stock market indicators through Twitter “I hope it is not as bad as I fear.”* Procedia - Social and Behavioral Sciences, 26, 55–62. [https://doi.org/10.1016/j.sbspro.2011.10.562](https://doi.org/10.1016/j.sbspro.2011.10.562)  

### Data Sources
- **Yahoo Finance**: Historical stock price and volume data via yfinance Python library
- **Reddit via Pushshift API**: Social media sentiment and engagement metrics

---

*This project was completed as part of CSCI 1951A at Brown University, Spring 2025*