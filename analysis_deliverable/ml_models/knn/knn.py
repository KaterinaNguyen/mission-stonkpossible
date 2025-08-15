import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from pathlib import Path
import traceback

SIGNIFICANT_MOVE_THRESHOLD = 0.01
OUTPUT_DIR = Path('output')
RESULTS_DIR = Path('results')
STOCK_DATA_PATH = Path('data_deliverable/data/yahoo_data/yahoo_finance_data.csv')
RESULTS_DIR.mkdir(exist_ok=True)

DEBUG = True

def debug_print(message):
    """Print debug messages if DEBUG is enabled"""
    if DEBUG:
        print(f"DEBUG: {message}")

def debug_dataframe(df, name):
    """Print DataFrame info for debugging"""
    if DEBUG:
        print(f"\nDEBUG DataFrame: {name}")
        print(f"Shape: {df.shape}")
        print(f"Columns: {df.columns.tolist()}")
        print(f"Index type: {type(df.index)}")
        if hasattr(df.columns, 'levels'):
            print(f"Multi-level columns: {df.columns.levels}")
        print(f"First few rows:")
        print(df.head(3))
        print("\n")

def load_sentiment_data(ticker):
    """Load sentiment data from CSV files for a specific ticker"""
    company_map = {
        "TSLA": "teslamotors",
        "AAPL": "apple",
        "KO": "cocacola",
        "WMT": "walmart",
        "NVDA": "nvidia"
    }
    
    company = company_map.get(ticker)
    if not company:
        raise ValueError(f"No mapping found for ticker {ticker}")
    
    file_path = OUTPUT_DIR / f"reddit_{company}_sentiment.csv"
    
    if not file_path.exists():
        raise FileNotFoundError(f"Sentiment data not found: {file_path}")
    
    sentiment_df = pd.read_csv(file_path)
    debug_dataframe(sentiment_df, f"{ticker} sentiment data")
    return sentiment_df

def load_stock_data(ticker, start_date, end_date):
    """Load historical stock data from the local CSV file"""
    debug_print(f"Loading stock data for {ticker} from {STOCK_DATA_PATH}")
    
    try:
        if not STOCK_DATA_PATH.exists():
            raise FileNotFoundError(f"Stock data file not found: {STOCK_DATA_PATH}")
        
        all_stock_data = pd.read_csv(STOCK_DATA_PATH)
        debug_print(f"Loaded {len(all_stock_data)} total stock records")
        
        stock_data = all_stock_data[all_stock_data['symbol'] == ticker].copy()
        debug_print(f"Filtered {len(stock_data)} records for {ticker}")
        
        if stock_data.empty:
            raise ValueError(f"No stock data found for {ticker}")
        
        stock_data['date'] = pd.to_datetime(stock_data['date'])
        
        start_date_obj = datetime.strptime(start_date, "%Y-%m-%d")
        end_date_obj = datetime.strptime(end_date, "%Y-%m-%d")
        
        stock_data = stock_data[(stock_data['date'] >= start_date_obj) & 
                               (stock_data['date'] <= end_date_obj)]
        
        stock_data = stock_data.rename(columns={
            'date': 'Date',
            'close': 'Close',
            'volume': 'Volume'
        })
        
        stock_data['Date'] = stock_data['Date'].dt.strftime('%Y-%m-%d')
        
        debug_dataframe(stock_data, f"{ticker} stock data")
        return stock_data
    except Exception as e:
        print(f"Error loading stock data for {ticker}: {e}")
        traceback.print_exc()
        return pd.DataFrame()

def create_features(sentiment_df, stock_data):
    """Create features from sentiment data and stock data without using MultiIndex"""
    debug_print("Starting feature creation...")
    
    sentiment = sentiment_df.copy()
    stocks = stock_data.copy()
    
    debug_print("Calculating average sentiment by date")
    sentiment_by_date = sentiment.groupby('Date')['Sentiment Score'].mean().reset_index()
    sentiment_by_date.columns = ['Date', 'Avg_Sentiment']
    debug_dataframe(sentiment_by_date, "Average sentiment")
    
    debug_print("Calculating post volume by date")
    volume_by_date = sentiment.groupby('Date').size().reset_index(name='Post_Volume')
    debug_dataframe(volume_by_date, "Post volume")
    
    debug_print("Calculating sentiment standard deviation")
    std_by_date = sentiment.groupby('Date')['Sentiment Score'].std().reset_index()
    std_by_date.columns = ['Date', 'Sentiment_StdDev']
    std_by_date = std_by_date.fillna({'Sentiment_StdDev': 0})
    debug_dataframe(std_by_date, "Sentiment StdDev")
    
    debug_print("Combining sentiment metrics")
    sentiment_features = pd.merge(sentiment_by_date, volume_by_date, on='Date')
    sentiment_features = pd.merge(sentiment_features, std_by_date, on='Date')
    debug_dataframe(sentiment_features, "Combined sentiment features")
    
    debug_print("Calculating sentiment categories")
    sentiment['Category'] = pd.cut(
        sentiment['Sentiment Score'], 
        bins=[-float('inf'), -0.05, 0.05, float('inf')],
        labels=['negative', 'neutral', 'positive']
    )
    
    debug_print("Counting posts by category")
    category_counts = pd.crosstab(sentiment['Date'], sentiment['Category']).reset_index()
    
    for cat in ['negative', 'neutral', 'positive']:
        if cat not in category_counts.columns:
            category_counts[cat] = 0
    
    debug_dataframe(category_counts, "Category counts")
    
    debug_print("Calculating sentiment ratios")
    category_counts['total'] = category_counts['negative'] + category_counts['neutral'] + category_counts['positive']
    category_counts['negative_ratio'] = category_counts['negative'] / category_counts['total']
    category_counts['positive_ratio'] = category_counts['positive'] / category_counts['total']
    category_counts['neutral_ratio'] = category_counts['neutral'] / category_counts['total']
    
    ratio_features = category_counts[['Date', 'positive_ratio', 'negative_ratio', 'neutral_ratio']]
    debug_dataframe(ratio_features, "Sentiment ratios")
    
    debug_print("Merging all sentiment features")
    all_sentiment_features = pd.merge(sentiment_features, ratio_features, on='Date')
    debug_dataframe(all_sentiment_features, "All sentiment features")
    
    stocks = stocks.sort_values('Date')
    
    stocks['Return'] = stocks['Close'].pct_change()
    
    stocks['Next_Day_Return'] = stocks['Return'].shift(-1)
    
    stocks['Significant_Move'] = np.where(
        abs(stocks['Next_Day_Return']) > SIGNIFICANT_MOVE_THRESHOLD, 1, 0
    )
    
    stocks['Volatility'] = stocks['Close'].rolling(window=5).std()
    
    debug_print("Merging sentiment and stock features")
    merged_data = pd.merge(all_sentiment_features, stocks, on='Date', how='inner')
    debug_dataframe(merged_data, "Merged data")
    
    merged_data['Volume_Change'] = merged_data['Post_Volume'].pct_change()
    
    merged_data = merged_data.dropna()
    debug_dataframe(merged_data, "Final merged data")
    
    class_counts = merged_data['Significant_Move'].value_counts()
    debug_print(f"Target distribution after feature creation: {class_counts.to_dict()}")
    if len(class_counts) < 2 or min(class_counts) < 5:
        debug_print("WARNING: Not enough samples in minority class. This might cause modeling issues.")
    
    return merged_data

def train_knn_model(X, y):
    """Train KNN model with optimized hyperparameters"""
    debug_print("Starting KNN model training")
    debug_print(f"Feature set shape: {X.shape}")
    debug_print(f"Target distribution: {y.value_counts().to_dict()}")
    
    class_counts = y.value_counts()
    if len(class_counts) < 2:
        print("ERROR: Only one class present in the target variable. Cannot train model.")
        return None
    
    if min(class_counts) < 3:
        print("WARNING: Very few samples in minority class. Using stratified splits.")
        cv_strategy = 2
    else:
        cv_strategy = 3
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    param_grid = {
        'n_neighbors': [3, 5, 7],
        'weights': ['uniform', 'distance']
    }
    
    try:
        grid_search = GridSearchCV(
            KNeighborsClassifier(),
            param_grid,
            cv=cv_strategy,
            scoring='f1',
            n_jobs=-1
        )
        
        grid_search.fit(X_train_scaled, y_train)
        debug_print(f"Best parameters: {grid_search.best_params_}")
        
        best_knn = KNeighborsClassifier(**grid_search.best_params_)
        best_knn.fit(X_train_scaled, y_train)
        
        y_pred = best_knn.predict(X_test_scaled)
        
        return {
            'model': best_knn,
            'scaler': scaler,
            'y_test': y_test,
            'y_pred': y_pred,
            'X_train': X_train,
            'X_test': X_test,
            'X_train_scaled': X_train_scaled,
            'X_test_scaled': X_test_scaled
        }
    except Exception as e:
        print(f"Error during model training: {e}")
        traceback.print_exc()
        return None

def evaluate_model(model_results):
    """Evaluate the model performance"""
    if model_results is None:
        return {'accuracy': 0, 'f1': 0, 'confusion_matrix': np.array([[0, 0], [0, 0]])}
    
    y_test = model_results['y_test']
    y_pred = model_results['y_pred']
    
    accuracy = accuracy_score(y_test, y_pred)
    
    f1 = f1_score(y_test, y_pred, zero_division=0)
    
    unique_classes = np.unique(np.concatenate([y_test, y_pred]))
    if len(unique_classes) == 1:
        conf_matrix = confusion_matrix(y_test, y_pred, labels=unique_classes)
        print("Note: Only one class present in test set and predictions.")
    else:
        conf_matrix = confusion_matrix(y_test, y_pred)
    
    print(f"Accuracy: {accuracy:.4f}")
    print(f"F1 Score: {f1:.4f}")
    print("\nConfusion Matrix:")
    print(conf_matrix)
    print("\nClassification Report:")
    try:
        print(classification_report(y_test, y_pred, zero_division=0))
    except Exception as e:
        print(f"Could not generate classification report: {e}")
    
    return {
        'accuracy': accuracy,
        'f1': f1,
        'confusion_matrix': conf_matrix
    }

def feature_importance(model_results, feature_names):
    """Calculate and visualize feature importance"""
    if model_results is None:
        return pd.DataFrame(columns=['Feature', 'Importance'])
    
    from sklearn.inspection import permutation_importance
    
    try:
        result = permutation_importance(
            model_results['model'], 
            model_results['X_test_scaled'], 
            model_results['y_test'], 
            n_repeats=5, 
            random_state=42
        )
        
        importance_df = pd.DataFrame({
            'Feature': feature_names,
            'Importance': result.importances_mean
        }).sort_values('Importance', ascending=False)
        
        return importance_df
    except Exception as e:
        print(f"Error calculating feature importance: {e}")
        return pd.DataFrame({'Feature': feature_names, 'Importance': 0})

def analyze_ticker(ticker, start_date, end_date):
    """Analyze a specific ticker and predict stock movements"""
    print(f"\n{'='*50}")
    print(f"Analyzing {ticker}")
    print(f"{'='*50}")
    
    try:
        sentiment_df = load_sentiment_data(ticker)
        print(f"Loaded {len(sentiment_df)} sentiment records")
        
        stock_data = load_stock_data(ticker, start_date, end_date)
        print(f"Loaded {len(stock_data)} stock price records")
        
        if stock_data.empty:
            print(f"Could not analyze {ticker} due to missing stock data")
            return None
        
        merged_data = create_features(sentiment_df, stock_data)
        print(f"Created feature dataset with {len(merged_data)} records")
        
        if len(merged_data) < 10:
            print(f"Not enough data points for {ticker}. Need at least 10, got {len(merged_data)}.")
            return None
        
        features = [
            'Avg_Sentiment', 'Post_Volume', 'Sentiment_StdDev',
            'positive_ratio', 'negative_ratio', 'neutral_ratio',
            'Volume_Change', 'Volatility'
        ]
        
        missing_features = [f for f in features if f not in merged_data.columns]
        if missing_features:
            print(f"Missing features: {missing_features}")
            features = [f for f in features if f in merged_data.columns]
            print(f"Continuing with available features: {features}")
        
        X = merged_data[features]
        y = merged_data['Significant_Move']
        
        class_counts = y.value_counts()
        print("\nClass distribution:")
        print(class_counts)
        
        if len(class_counts) < 2:
            print(f"Only one class present in the data for {ticker}. Skipping analysis.")
            return None
        
        if min(class_counts) < 3:
            print(f"Warning: Very few samples ({min(class_counts)}) in minority class for {ticker}.")
        
        model_results = train_knn_model(X, y)
        
        if model_results is None:
            print(f"Could not train model for {ticker}. Skipping further analysis.")
            return None
            
        metrics = evaluate_model(model_results)
        
        importance = feature_importance(model_results, features)
        print("\nFeature Importance:")
        print(importance)
        
        try:
            plt.figure(figsize=(8, 6))
            
            if metrics['confusion_matrix'].shape == (2, 2):
                sns.heatmap(
                    metrics['confusion_matrix'], 
                    annot=True, 
                    fmt='d', 
                    cmap='Blues',
                    xticklabels=['No Move', 'Significant Move'],
                    yticklabels=['No Move', 'Significant Move']
                )
            else:
                sns.heatmap(
                    metrics['confusion_matrix'], 
                    annot=True, 
                    fmt='d', 
                    cmap='Blues'
                )
                
            plt.title(f"{ticker} Confusion Matrix")
            plt.ylabel('True Label')
            plt.xlabel('Predicted Label')
            plt.tight_layout()
            plt.savefig(RESULTS_DIR / f"{ticker}_confusion_matrix.png")
            
            plt.figure(figsize=(10, 6))
            sns.barplot(x='Importance', y='Feature', data=importance)
            plt.title(f"{ticker} Feature Importance")
            plt.tight_layout()
            plt.savefig(RESULTS_DIR / f"{ticker}_feature_importance.png")
        except Exception as e:
            print(f"Error creating visualizations: {e}")
        
        return {
            'ticker': ticker,
            'features': features,
            'merged_data': merged_data,
            'model_results': model_results,
            'metrics': metrics,
            'feature_importance': importance
        }
        
    except Exception as e:
        print(f"Error analyzing {ticker}: {e}")
        traceback.print_exc()
        return None

def main():
    """Main function to run the KNN model on all tickers"""
    # Date range
    start_date = "2024-06-01"
    end_date = "2024-12-31"
    
    # Define tickers
    tickers = ["TSLA", "AAPL", "KO", "WMT", "NVDA"]
    
    all_results = {}
    
    for ticker in tickers:
        results = analyze_ticker(ticker, start_date, end_date)
        if results:
            all_results[ticker] = results
    
    print("\nAnalysis complete!")
    print(f"Results saved to {RESULTS_DIR}")
    
    # Compare performance across tickers
    if all_results:
        compare_ticker_performance(all_results)
    else:
        print("No successful analyses to compare.")

def compare_ticker_performance(all_results):
    """Compare model performance across different tickers"""
    performance = []
    
    for ticker, results in all_results.items():
        metrics = results['metrics']
        performance.append({
            'Ticker': ticker,
            'Accuracy': metrics['accuracy'],
            'F1 Score': metrics['f1']
        })
    
    performance_df = pd.DataFrame(performance)
    
    plt.figure(figsize=(12, 6))
    
    plt.subplot(1, 2, 1)
    sns.barplot(x='Ticker', y='Accuracy', data=performance_df)
    plt.title('Accuracy by Ticker')
    plt.ylim(0, 1)
    
    plt.subplot(1, 2, 2)
    sns.barplot(x='Ticker', y='F1 Score', data=performance_df)
    plt.title('F1 Score by Ticker')
    plt.ylim(0, 1)
    
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "ticker_performance_comparison.png")
    
    print("\nTicker Performance Comparison:")
    print(performance_df)

if __name__ == "__main__":
    main()