import pandas as pd
import numpy as np

from datetime import datetime, timedelta
import statsmodels.api as sm
from statsmodels.graphics.regressionplots import abline_plot
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import r2_score, silhouette_score
from matplotlib import cm
import os

def main():
    # Load yahoo data
    yahoo_dataframe = pd.read_csv("data_deliverable/data/yahoo_data/yahoo_finance_data.csv")
    yahoo_dataframe.drop_duplicates(inplace=True)
    
    # Load reddit data
    reddit_files = [
        "data_deliverable/data/reddit_sentiment/reddit_apple_sentiment.csv",
        "data_deliverable/data/reddit_sentiment/reddit_cocacola_sentiment.csv",
        "data_deliverable/data/reddit_sentiment/reddit_nvidia_sentiment.csv",
        "data_deliverable/data/reddit_sentiment/reddit_teslamotors_sentiment.csv",
        "data_deliverable/data/reddit_sentiment/reddit_walmart_sentiment.csv"
    ]
    
    reddit_dataframes = []
    for file in reddit_files:
        if os.path.exists(file):
            df = pd.read_csv(file)
            reddit_dataframes.append(df)
    
    # Combine all reddit sentiment data
    combined_reddit = pd.concat(reddit_dataframes, ignore_index=True)
    
    # ML and visualization processes
    processed_data = process_data(combined_reddit, yahoo_dataframe)
    
    linear_regression(processed_data)
    kmeans_analysis(processed_data)
    bins(processed_data)
    distributions_pie_chart(combined_reddit)
    kmeans_grouping_analysis(processed_data)

def process_data(reddit_data, yahoo_data):
    """
    Process and merge Reddit sentiment data with Yahoo Finance data
        param reddit_data: DataFrame containing Reddit sentiment data
        param yahoo_data: DataFrame containing Yahoo Finance data
        return: Processed DataFrame
    """
    # Convert dates to datetime
    reddit_data['Date'] = pd.to_datetime(reddit_data['Date'])
    yahoo_data['date'] = pd.to_datetime(yahoo_data['date'])
    
    # Calculate daily average sentiment per ticker
    daily_sentiment = reddit_data.groupby(['Ticker', 'Date'])['Sentiment Score'].mean().reset_index()
    
    # Calculate daily mention count
    mention_counts = reddit_data.groupby(['Ticker', 'Date']).size().reset_index(name='mention_count')
    daily_sentiment = daily_sentiment.merge(mention_counts, on=['Ticker', 'Date'])
    
    # Create new columns for next day and previous day
    daily_sentiment['dayplus1'] = daily_sentiment['Date'] + timedelta(days=1)
    daily_sentiment['dayminus1'] = daily_sentiment['Date'] - timedelta(days=1)
    
    # Adjust format to merge with yf data
    result_df = daily_sentiment.copy()
    result_df['close'] = np.nan
    result_df['next_day_close'] = np.nan
    result_df['prev_day_close'] = np.nan
    result_df['volume'] = np.nan
    
    # For each sentiment entry, find corresponding yf data
    for idx, row in result_df.iterrows():
        ticker = row['Ticker']
        
        # Current day 
        current_day = yahoo_data[(yahoo_data['symbol'] == ticker) & (yahoo_data['date'] == row['Date'])]
        if not current_day.empty:
            result_df.at[idx, 'close'] = current_day['close'].values[0]
            result_df.at[idx, 'volume'] = current_day['volume'].values[0]
        
        # Next day 
        next_day = yahoo_data[(yahoo_data['symbol'] == ticker) & (yahoo_data['date'] == row['dayplus1'])]
        if not next_day.empty:
            result_df.at[idx, 'next_day_close'] = next_day['close'].values[0]
        
        # Previous day 
        prev_day = yahoo_data[(yahoo_data['symbol'] == ticker) & (yahoo_data['date'] == row['dayminus1'])]
        if not prev_day.empty:
            result_df.at[idx, 'prev_day_close'] = prev_day['close'].values[0]
    
    # Treat missing values 
    result_df = result_df.dropna()
    
    # Calculations
    result_df['volatility'] = ((result_df['next_day_close'] - result_df['close']) / result_df['close'] * 100).abs() # units in percent change  
    result_df['next_day_return'] = (result_df['next_day_close'] - result_df['close']) / result_df['close'] * 100 # signed not absolute value
    # Engagement level as mentions x sentiment magnitude
    result_df['engagement_level'] = result_df['mention_count'] * result_df['Sentiment Score'].abs()
    
    # Normalize all data for clustering
    result_df['norm_sentiment'] = normalize_column(result_df['Sentiment Score'])
    result_df['norm_volume'] = normalize_column(result_df['volume'])
    result_df['norm_volatility'] = normalize_column(result_df['volatility'])
    result_df['norm_mentions'] = normalize_column(result_df['mention_count'])
    result_df['norm_engagement'] = normalize_column(result_df['engagement_level'])
    result_df['norm_return'] = normalize_column(result_df['next_day_return'])
    
    # Market cap data researched as of April 20th, 2025
    ticker_market_cap = {
        'AAPL': 3000000000000,
        'KO': 314000000000,
        'NVDA': 2500000000000,
        'TSLA': 756000000000, 
        'WMT': 747000000000
    }
    
    result_df['Market Cap'] = result_df['Ticker'].map(ticker_market_cap)
    return result_df

def normalize_column(column):
    """
    Normalize a column to range [0, 1]
        param column: Column we want to normalize
        return: Resulting normalized column
    """
    return (column - column.min()) / (column.max() - column.min())

def train_test_split(df, proportions=0.8):
    """
    Split the data into training and testing sets
        param df: DataFrame
        param proportions: Proportion of data size for training
        return: Training and testing DataFrames
    """

    train_mask = np.random.rand(len(df)) < proportions
    train_data = df[train_mask]
    test_data = df[~train_mask]
    return train_data, test_data

def linear_regression(df):
    """
    Creates linear regression on sentiment data vs. volatility and displays corresponding graph
        param df: Processed DataFrame
        return: Nothing
    """
    train, test = train_test_split(df)
    
    # Add constant for statsmodels
    trainX = sm.add_constant(train['norm_sentiment'])
    testX = sm.add_constant(test['norm_sentiment'])
    
    # Fit the model
    model = sm.OLS(train['volatility'], trainX).fit()
    print(model.summary())
    
    # Predictions
    train_predicted = model.predict(trainX)
    test_predicted = model.predict(testX)
    
    # Model evaluation
    mse_train = sm.tools.eval_measures.mse(train['volatility'], train_predicted)
    mse_test = sm.tools.eval_measures.mse(test['volatility'], test_predicted)
    rsquared_train = r2_score(train['volatility'], train_predicted)
    rsquared_val = r2_score(test['volatility'], test_predicted)
    
    print(f'MSE Train: {round(mse_train, 2)}, MSE Test: {round(mse_test, 3)}')
    print(f'R-squared Train: {round(rsquared_train, 3)}, R-squared Test: {round(rsquared_val, 2)}')
    
    # Plot
    ax = df.plot(x='norm_sentiment', y='volatility', kind='scatter', s=10)
    ax.set_xlabel('Reddit Sentiment Score (normalized)')
    ax.set_ylabel('Stock Volatility Next Day (%)')
    ax.set_title("Analysis of Reddit Sentiment vs. Stock Volatility", fontweight='bold')
    abline_plot(model_results=model, ax=ax, color='black', linewidth=1.3)
    plt.savefig('data_deliverable/reports/sentiment_vs_volatility.png')
    plt.show()

def kmeans_analysis(df):
    """
    Run k-means clustering on the dataset
        param df: Processed DataFrame
        return: Nothing
    """
    K = 5  # Number of clusters
    
    # 3D clustering (sentiment, volatility, volume)
    features3d = df[['norm_sentiment', 'norm_volatility', 'norm_volume']].to_numpy()
    kmeans = KMeans(n_clusters=K, random_state=42).fit(features3d)
    clusters1, centroid_indices1 = kmeans.cluster_centers_, kmeans.labels_
    plot_features_clusters(data=features3d, centroids=clusters1, centroid_indices=centroid_indices1, 
                           threeD=True, labels=["Sentiment Score", "Volatility (%)", "Volume"])
    
    # 2D clustering (sentiment, volatility)
    features2d = df[['norm_sentiment', 'norm_volatility']].to_numpy()
    kmeans = KMeans(n_clusters=K, random_state=42).fit(features2d)
    clusters2, centroid_indices2 = kmeans.cluster_centers_, kmeans.labels_
    plot_features_clusters(data=features2d, centroids=clusters2, centroid_indices=centroid_indices2, 
                           threeD=False, labels=["Sentiment Score", "Volatility (%)"])

def kmeans_grouping_analysis(df):
    """
    Perform advanced K-means clustering to discover natural groupings in stock days
    based on sentiment and price behavior
        param df: Processed DataFrame
        return: Nothing
    """    
    # Features for clustering: sentiment, mentions, engagement, volume, next-day return
    features = df[['norm_sentiment', 'norm_mentions', 'norm_engagement', 
                   'norm_volume', 'norm_return']].to_numpy()
    
    perform_elbow_method(features)
    optimal_k = 3  # chosen optimal k
    kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10).fit(features)
    
    silhouette_avg = silhouette_score(features, kmeans.labels_)
    print(f"Silhouette Score: {silhouette_avg:.4f}")
    
    # Add cluster labels to dataframe
    df['cluster'] = kmeans.labels_
    
    analyze_clusters(df)
    visualize_clusters_3d(df, kmeans.cluster_centers_)
    visualize_feature_combinations(df, kmeans.cluster_centers_)

def perform_elbow_method(features):
    """
    Perform elbow method to find optimal number of clusters
        param features: Feature array for clustering
        return: Nothing
    """
    distortions = []
    silhouette_scores = []
    K_range = range(2, 11)
    
    for k in K_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10).fit(features)
        distortions.append(kmeans.inertia_)
        silhouette_scores.append(silhouette_score(features, kmeans.labels_))
    
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(K_range, distortions, 'bx-')
    plt.xlabel('Number of clusters (k)')
    plt.ylabel('Distortion (Inertia)')
    plt.title('Elbow Method for Optimal k')
    plt.grid(True)
    
    plt.subplot(1, 2, 2)
    plt.plot(K_range, silhouette_scores, 'rx-')
    plt.xlabel('Number of clusters (k)')
    plt.ylabel('Silhouette Score')
    plt.title('Silhouette Score for Different k Values')
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig('data_deliverable/reports/elbow_method.png')
    plt.show()
    
    print("Elbow Method Results:")
    for k, d, s in zip(K_range, distortions, silhouette_scores):
        print(f"k = {k}: Distortion = {d:.2f}, Silhouette Score = {s:.4f}")

def analyze_clusters(df):
    """
    Analyze and print characteristics of each cluster
        param df: DataFrame with cluster assignments
        return: Nothing
    """
    print("\nCluster Analysis:")
    
    # Number of stocks in each cluster
    cluster_counts = df['cluster'].value_counts().sort_index()
    print(f"Number of data points in each cluster: {cluster_counts.to_dict()}")
    
    # Calculate mean values for each feature grouped by cluster
    cluster_means = df.groupby('cluster').agg({
        'Sentiment Score': 'mean',
        'mention_count': 'mean',
        'engagement_level': 'mean',
        'volume': 'mean',
        'next_day_return': 'mean',
        'volatility': 'mean'
    }).round(3)
    
    print("\nCluster Feature Means:")
    print(cluster_means)
    
    # Describe cluster archetypes based on mean values
    print("\nCluster Archetypes:")
    for cluster_id in sorted(df['cluster'].unique()):
        means = cluster_means.loc[cluster_id]
        
        # Determine sentiment level
        if means['Sentiment Score'] > 0.1:
            sentiment_level = "High positive"
        elif means['Sentiment Score'] < -0.1:
            sentiment_level = "High negative"
        else:
            sentiment_level = "Neutral"
            
        # Determine mention level
        if means['mention_count'] > cluster_means['mention_count'].median():
            mention_level = "High"
        else:
            mention_level = "Low"
            
        # Determine price movement
        if means['next_day_return'] > 1:
            price_movement = "Sharp rise"
        elif means['next_day_return'] < -1:
            price_movement = "Sharp drop"
        else:
            price_movement = "Stable"
            
        print(f"Cluster {cluster_id}: {sentiment_level} sentiment, {mention_level} mention volume, {price_movement}")
    
    # Create bar plots for cluster characteristics
    plot_cluster_characteristics(cluster_means)

def plot_cluster_characteristics(cluster_means):
    """
    Create bar plots for cluster characteristics
        param cluster_means: Mean values for each feature grouped by cluster
        return: Nothing
    """
    features = ['Sentiment Score', 'mention_count', 'engagement_level', 'next_day_return', 'volatility']
    
    fig, axes = plt.subplots(len(features), 1, figsize=(10, 15))
    
    for i, feature in enumerate(features):
        cluster_means[feature].plot(kind='bar', ax=axes[i], color='skyblue')
        axes[i].set_title(f'Average {feature} by Cluster')
        axes[i].set_ylabel(feature)
        axes[i].grid(axis='y', linestyle='--', alpha=0.7)
    
    plt.tight_layout()
    plt.savefig('data_deliverable/reports/cluster_characteristics.png')
    plt.show()

def visualize_clusters_3d(df, centroids):
    """
    Visualize clusters in 3D space using sentiment, mentions, and return
        param df: DataFrame with cluster assignments
        param centroids: Cluster centroid coordinates
        return: Nothing
    """
    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    scatter = ax.scatter(
        df['norm_sentiment'],
        df['norm_mentions'],
        df['norm_return'],
        c=df['cluster'],
        cmap='viridis',
        s=50,
        alpha=0.6
    )
    
    # Plot cluster centroids
    if centroids is not None:
        # Extract the three dimensions we're visualizing
        feature_indices = [0, 1, 4]  # sentiment, mentions, return
        centroid_points = centroids[:, feature_indices]
        ax.scatter(
            centroid_points[:, 0],
            centroid_points[:, 1],
            centroid_points[:, 2],
            c='red',
            marker='X',
            s=200,
            alpha=1
        )
    
    ax.set_xlabel('Sentiment Score')
    ax.set_ylabel('Number of Mentions')
    ax.set_zlabel('Next-day Return (%)')
    ax.set_title('Cluster Visualization: Sentiment, Mentions, and Return')
    
    plt.colorbar(scatter, ax=ax, label='Cluster')
    plt.savefig('data_deliverable/reports/3d_clusters.png')
    plt.show()

def visualize_feature_combinations(df, centroids):
    """
    Visualize clusters with different feature combinations
        param df: DataFrame with cluster assignments
        param centroids: Cluster centroid coordinates
        return: Nothing
    """
    feature_pairs = [
        ('norm_sentiment', 'norm_return', 'Sentiment', 'Next-day Return (%)'),
        ('norm_mentions', 'norm_volume', 'Mentions', 'Trading Volume'),
        ('norm_engagement', 'norm_volatility', 'Engagement Level', 'Volatility (%)')
    ]
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    for i, (feat1, feat2, label1, label2) in enumerate(feature_pairs):
        scatter = axes[i].scatter(
            df[feat1],
            df[feat2],
            c=df['cluster'],
            cmap='viridis',
            s=50,
            alpha=0.6
        )
        
        # Get feature indices for centroids
        all_features = ['norm_sentiment', 'norm_mentions', 'norm_engagement', 'norm_volume', 'norm_return']
        idx1 = all_features.index(feat1)
        idx2 = all_features.index(feat2)
        
        # Plot centroids
        axes[i].scatter(
            centroids[:, idx1],
            centroids[:, idx2],
            c='red',
            marker='X',
            s=200,
            alpha=1
        )
        
        axes[i].set_xlabel(label1)
        axes[i].set_ylabel(label2)
        axes[i].set_title(f'Clusters: {label1} vs {label2}')
        axes[i].grid(True, linestyle='--', alpha=0.7)
    
    plt.colorbar(scatter, ax=axes[2], label='Cluster')
    plt.tight_layout()
    plt.savefig('data_deliverable/reports/feature_combinations.png')
    plt.show()

def bins(df):
    """
    Plot data in 3D scatter plot colored by market cap bins
        param df: Processed DataFrame
        return: Nothing
    """
    max_market_cap = df['Market Cap'].max()
    min_market_cap = df['Market Cap'].min()
    
    # Create bins for market cap
    bin_width = (max_market_cap - min_market_cap) / 5
    bins = [min_market_cap + i * bin_width for i in range(6)]
    
    df['bin'] = pd.cut(df['Market Cap'], bins=bins, labels=[0, 1, 2, 3, 4])
    
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    colors = ['tab:blue', 'tab:green', 'tab:purple', 'tab:orange', 'tab:red']
    for label in [0, 1, 2, 3, 4]:
        just_label = df.loc[df['bin'] == label]
        if not just_label.empty:
            ax.scatter(just_label['norm_volatility'], 
                      just_label['norm_sentiment'], 
                      just_label['norm_volume'], 
                      c=colors[label])
    
    # Create labels
    legend_labels = []
    for i in range(5):
        legend_labels.append(f"{int(bins[i]/1e9)}B - {int(bins[i+1]/1e9)}B")
    
    plt.legend(legend_labels)
    ax.set_ylabel('Sentiment Score (Normalized)')
    ax.set_xlabel('Volatility Next Day (Normalized)')
    ax.set_zlabel('Volume (Normalized)')
    ax.set_title('Market Cap Visualization')
    plt.savefig('data_deliverable/reports/market_cap_clusters.png')
    plt.show()

def distributions_pie_chart(reddit_data):
    """
    Generate pie chart for distribution of mentions across companies in the Reddit dataset 
    (amount of posts availible to be scraped in each subreddit)
        param reddit_data: DataFrame containing Reddit data
        return: Nothing
    """
    # Count mentions by ticker
    ticker_counts = reddit_data['Ticker'].value_counts()
    
    # Label with company names
    ticker_labels = {
        'AAPL': 'Apple',
        'KO': 'Coca-Cola',
        'NVDA': 'NVIDIA',
        'TSLA': 'Tesla',
        'WMT': 'Walmart'
    }
    ticker_counts.index = [ticker_labels.get(ticker, ticker) for ticker in ticker_counts.index]
    
    # Plot pie chart
    plt.figure(figsize=(10, 8))
    ticker_counts.plot.pie(
        title='Distribution of Stock Mentions on Reddit', 
        autopct='%1f%%', 
        ylabel='', 
        startangle=90, 
        pctdistance=0.85,
        labeldistance=1.1,
    )
    plt.savefig('data_deliverable/reports/ticker_distribution.png')
    plt.show()

def plot_features_clusters(data, centroids=None, centroid_indices=None, threeD=True, labels=None):
    """
    Plot k-means clusters
        param data: Feature data
        param centroids: Cluster centroids
        param centroid_indices: Indices of data points to clusters
        param threeD: Whether to plot in 3D
        param labels: Axis labels
        return: Nothing
    """
    MAX_CLUSTERS = 10
    cmap = cm.get_cmap('tab10', MAX_CLUSTERS)
    
    if threeD:
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection='3d')
        x, y, z = np.hsplit(data, 3)
        
        colors_s = [cmap(l / MAX_CLUSTERS) for l in centroid_indices]
        
        # Plot data points
        ax.scatter(x, y, z, c=colors_s)
        
        # Plot centroids
        if centroids is not None:
            cx, cy, cz = np.hsplit(centroids, 3)
            ax.scatter(cx, cy, cz, c="black", marker="x", alpha=1, s=200)
        
        if labels:
            ax.set_xlabel(labels[0])
            ax.set_ylabel(labels[1])
            ax.set_zlabel(labels[2])
        else:
            ax.set_xlabel('Sentiment Score (Normalized)')
            ax.set_ylabel('Volatility Next Day (%)')
            ax.set_zlabel('Volume (Normalized)')
            
    else:
        plt.figure(figsize=(10, 8))
        ax = plt.subplot(111)
        x, y = np.hsplit(data, 2)
        
        colors_s = [cmap(l / MAX_CLUSTERS) for l in centroid_indices]
        
        # Plot data points
        ax.scatter(x, y, c=colors_s)
        
        # Plot centroids
        if centroids is not None:
            cx, cy = np.hsplit(centroids, 2)
            ax.scatter(cx, cy, c="black", marker="x", alpha=1, s=200)
        
        if labels:
            ax.set_xlabel(labels[0])
            ax.set_ylabel(labels[1])
        else:
            ax.set_xlabel('Sentiment Score (Normalized)')
            ax.set_ylabel('Volatility Next Day (%)')
    
    ax.set_title('KMeans Clustering Analysis')
    plt.savefig(f'data_deliverable/reports/kmeans_{"3d" if threeD else "2d"}.png')
    plt.show()

if __name__ == "__main__":
    main() 