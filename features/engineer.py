"""Feature engineering for ML models."""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from features.indicators import TechnicalIndicators
from utils.logger import setup_logger


class FeatureEngineer:
    """Prepare features for ML models."""

    def __init__(self, logger=None):
        self.logger = logger or setup_logger("FeatureEngineer")
        self.scaler = StandardScaler()
        self.feature_columns = []

    def create_features(self, df):
        """Add all technical indicators as features."""
        df = df.copy()
        df = TechnicalIndicators.add_all_indicators(df)

        # Price-based features
        df['Price_Change'] = df['Close'].pct_change()
        df['High_Low_Ratio'] = df['High'] / (df['Low'] + 1e-10)
        df['Close_Open_Ratio'] = df['Close'] / (df['Open'] + 1e-10)

        # Volatility features
        df['Volatility_10'] = df['Close'].pct_change().rolling(10).std()
        df['Volatility_20'] = df['Close'].pct_change().rolling(20).std()

        # Volume ratio
        df['Volume_Ratio'] = df['Volume'] / (df['Volume'].rolling(20).mean() + 1e-10)

        return df

    def select_features(self, df):
        """Select feature columns (exclude OHLCV and metadata)."""
        exclude = ['Open', 'High', 'Low', 'Close', 'Volume', 'Symbol',
                    'Adj_Close', 'Dividends', 'Stock Splits']
        features = [c for c in df.columns if c not in exclude and df[c].dtype in ['float64', 'int64', 'float32']]
        self.feature_columns = features
        return features

    def normalize_features(self, df, feature_cols, fit=True):
        """Normalize features with StandardScaler."""
        df = df.copy()
        if fit:
            df[feature_cols] = self.scaler.fit_transform(df[feature_cols].fillna(0))
        else:
            df[feature_cols] = self.scaler.transform(df[feature_cols].fillna(0))
        return df

    def create_labels(self, df, horizon=1, label_type='classification'):
        """Create prediction labels."""
        if label_type == 'classification':
            df['Target'] = (df['Close'].shift(-horizon) > df['Close']).astype(int)
        else:
            df['Target'] = df['Close'].pct_change(periods=horizon).shift(-horizon)
        return df

    def prepare_ml_data(self, df, prediction_horizon=1,
                        label_type='classification', test_size=0.2):
        """Full pipeline: features → labels → train/test split."""
        from sklearn.model_selection import train_test_split

        df = self.create_features(df)
        df = self.create_labels(df, prediction_horizon, label_type)
        df = df.dropna()

        feature_cols = self.select_features(df)
        X = df[feature_cols]
        y = df['Target']

        # Time-series aware split (no shuffle)
        split_idx = int(len(X) * (1 - test_size))
        X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
        y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

        # Normalize
        self.scaler.fit(X_train)
        X_train = pd.DataFrame(self.scaler.transform(X_train),
                               columns=feature_cols, index=X_train.index)
        X_test = pd.DataFrame(self.scaler.transform(X_test),
                              columns=feature_cols, index=X_test.index)

        self.logger.info(f"Prepared data: train={len(X_train)}, test={len(X_test)}, features={len(feature_cols)}")
        return X_train, X_test, y_train, y_test
