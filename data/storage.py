"""Data storage with CSV and database support."""

import pandas as pd
from pathlib import Path
from utils.logger import setup_logger


class DataStorage:
    """Store and retrieve market data."""

    def __init__(self, cache_dir="data/cache", logger=None):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.logger = logger or setup_logger("DataStorage")

    def save_data(self, df: pd.DataFrame, symbol: str, data_type: str = 'historical'):
        """Save DataFrame to CSV."""
        filename = f"{symbol.replace('/', '_')}_{data_type}.csv"
        filepath = self.cache_dir / filename
        df.to_csv(filepath)
        self.logger.info(f"Saved {len(df)} rows to {filepath}")

    def load_data(self, symbol: str, data_type: str = 'historical') -> pd.DataFrame:
        """Load DataFrame from CSV."""
        filename = f"{symbol.replace('/', '_')}_{data_type}.csv"
        filepath = self.cache_dir / filename
        if not filepath.exists():
            self.logger.warning(f"No cached data: {filepath}")
            return None
        df = pd.read_csv(filepath, index_col=0, parse_dates=True)
        self.logger.info(f"Loaded {len(df)} rows from {filepath}")
        return df

    def list_cached_symbols(self):
        """List all cached symbols."""
        files = list(self.cache_dir.glob("*_historical.csv"))
        return [f.stem.replace('_historical', '').replace('_', '/') for f in files]
