"""Technical indicators implementation with VWAP, Stochastic, and all required indicators."""

import pandas as pd
import numpy as np


class TechnicalIndicators:
    """Calculate technical indicators for trading."""

    @staticmethod
    def add_sma(df, periods=[20, 50, 200], col='Close'):
        for p in periods:
            df[f'SMA_{p}'] = df[col].rolling(window=p).mean()
        return df

    @staticmethod
    def add_ema(df, periods=[12, 26], col='Close'):
        for p in periods:
            df[f'EMA_{p}'] = df[col].ewm(span=p, adjust=False).mean()
        return df

    @staticmethod
    def add_rsi(df, period=14, col='Close'):
        delta = df[col].diff()
        gain = delta.where(delta > 0, 0).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / (loss + 1e-10)
        df[f'RSI_{period}'] = 100 - (100 / (1 + rs))
        return df

    @staticmethod
    def add_macd(df, fast=12, slow=26, signal=9, col='Close'):
        ema_fast = df[col].ewm(span=fast, adjust=False).mean()
        ema_slow = df[col].ewm(span=slow, adjust=False).mean()
        df['MACD'] = ema_fast - ema_slow
        df['MACD_Signal'] = df['MACD'].ewm(span=signal, adjust=False).mean()
        df['MACD_Hist'] = df['MACD'] - df['MACD_Signal']
        return df

    @staticmethod
    def add_bollinger_bands(df, period=20, std_dev=2, col='Close'):
        middle = df[col].rolling(window=period).mean()
        std = df[col].rolling(window=period).std()
        df[f'BB_Middle_{period}'] = middle
        df[f'BB_Upper_{period}'] = middle + (std_dev * std)
        df[f'BB_Lower_{period}'] = middle - (std_dev * std)
        df[f'BB_Width_{period}'] = df[f'BB_Upper_{period}'] - df[f'BB_Lower_{period}']
        df[f'BB_Pct_{period}'] = (df[col] - df[f'BB_Lower_{period}']) / (df[f'BB_Width_{period}'] + 1e-10)
        return df

    @staticmethod
    def add_atr(df, period=14):
        hl = df['High'] - df['Low']
        hc = np.abs(df['High'] - df['Close'].shift())
        lc = np.abs(df['Low'] - df['Close'].shift())
        tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
        df[f'ATR_{period}'] = tr.rolling(window=period).mean()
        return df

    @staticmethod
    def add_obv(df):
        obv = [0]
        close = df['Close'].values
        volume = df['Volume'].values
        for i in range(1, len(df)):
            if close[i] > close[i - 1]:
                obv.append(obv[-1] + volume[i])
            elif close[i] < close[i - 1]:
                obv.append(obv[-1] - volume[i])
            else:
                obv.append(obv[-1])
        df['OBV'] = obv
        return df

    @staticmethod
    def add_vwap(df):
        """Add Volume Weighted Average Price."""
        typical_price = (df['High'] + df['Low'] + df['Close']) / 3
        cum_tp_vol = (typical_price * df['Volume']).cumsum()
        cum_vol = df['Volume'].cumsum()
        df['VWAP'] = cum_tp_vol / (cum_vol + 1e-10)
        return df

    @staticmethod
    def add_stochastic(df, k_period=14, d_period=3):
        low_min = df['Low'].rolling(window=k_period).min()
        high_max = df['High'].rolling(window=k_period).max()
        df['Stoch_K'] = 100 * (df['Close'] - low_min) / (high_max - low_min + 1e-10)
        df['Stoch_D'] = df['Stoch_K'].rolling(window=d_period).mean()
        return df

    @staticmethod
    def add_momentum(df, periods=[1, 5, 10], col='Close'):
        for p in periods:
            df[f'Momentum_{p}'] = df[col].pct_change(periods=p)
        return df

    @staticmethod
    def add_volume_sma(df, periods=[20]):
        for p in periods:
            df[f'Volume_SMA_{p}'] = df['Volume'].rolling(window=p).mean()
        return df

    @staticmethod
    def add_all_indicators(df):
        """Add all technical indicators."""
        df = TechnicalIndicators.add_sma(df, [20, 50, 200])
        df = TechnicalIndicators.add_ema(df, [12, 26])
        df = TechnicalIndicators.add_rsi(df, 14)
        df = TechnicalIndicators.add_macd(df)
        df = TechnicalIndicators.add_bollinger_bands(df, 20)
        df = TechnicalIndicators.add_atr(df, 14)
        df = TechnicalIndicators.add_obv(df)
        df = TechnicalIndicators.add_vwap(df)
        df = TechnicalIndicators.add_stochastic(df)
        df = TechnicalIndicators.add_momentum(df, [1, 5, 10])
        df = TechnicalIndicators.add_volume_sma(df, [20])
        return df
