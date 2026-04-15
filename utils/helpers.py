"""Utility helper functions."""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path


def normalize_column_names(df):
    """Standardize DataFrame column names to Title Case."""
    col_map = {}
    for col in df.columns:
        clean = col.strip().lower()
        if clean in ('open', 'high', 'low', 'close', 'volume', 'adj close'):
            col_map[col] = clean.title().replace('Adj Close', 'Adj_Close')
    if col_map:
        df = df.rename(columns=col_map)
    # Ensure standard names
    rename = {'Adj_Close': 'Adj_Close'}
    for std in ['Open', 'High', 'Low', 'Close', 'Volume']:
        for col in df.columns:
            if col.lower() == std.lower() and col != std:
                rename[col] = std
    return df.rename(columns=rename)


def get_date_range(start_date=None, end_date=None, default_years=3):
    """Get date range with defaults."""
    if end_date is None:
        end_date = datetime.now().strftime('%Y-%m-%d')
    if start_date is None:
        start = datetime.now() - timedelta(days=365 * default_years)
        start_date = start.strftime('%Y-%m-%d')
    return start_date, end_date


def ensure_dir(path):
    """Create directory if it doesn't exist."""
    Path(path).mkdir(parents=True, exist_ok=True)
    return Path(path)


def format_currency(value):
    """Format number as currency string."""
    if value >= 0:
        return f"${value:,.2f}"
    return f"-${abs(value):,.2f}"


def format_pct(value):
    """Format number as percentage string."""
    return f"{value * 100:.2f}%"


def calculate_returns(prices):
    """Calculate percentage returns from price series."""
    return prices.pct_change().dropna()


def calculate_sharpe_ratio(returns, risk_free_rate=0.02, periods=252):
    """Calculate annualized Sharpe ratio."""
    if len(returns) < 2 or returns.std() == 0:
        return 0.0
    excess = returns.mean() - risk_free_rate / periods
    return np.sqrt(periods) * excess / returns.std()
