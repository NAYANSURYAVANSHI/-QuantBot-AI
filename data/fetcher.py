"""Market data fetcher using yfinance and CCXT."""

import yfinance as yf
import pandas as pd
from typing import List, Optional, Dict
from datetime import datetime, timedelta
from utils.logger import setup_logger
from utils.helpers import normalize_column_names, get_date_range


class MarketDataFetcher:
    """Fetches historical and real-time market data from multiple sources."""

    def __init__(self, symbols: List[str], source: str = 'yfinance', logger=None):
        self.symbols = symbols if isinstance(symbols, list) else [symbols]
        self.source = source
        self.logger = logger or setup_logger("DataFetcher")
        self.data_cache = {}

    def fetch_historical_data(self, start_date=None, end_date=None,
                              interval='1d') -> Dict[str, pd.DataFrame]:
        """Fetch historical OHLCV data for all symbols."""
        start_date, end_date = get_date_range(start_date, end_date)
        self.logger.info(f"Fetching data from {start_date} to {end_date}")

        data_dict = {}
        for symbol in self.symbols:
            try:
                if self.source == 'ccxt':
                    df = self._fetch_ccxt(symbol, start_date, end_date, interval)
                else:
                    df = self._fetch_yfinance(symbol, start_date, end_date, interval)

                if df is not None and not df.empty:
                    df['Symbol'] = symbol
                    data_dict[symbol] = df
                    self.logger.info(f"Fetched {len(df)} rows for {symbol}")
            except Exception as e:
                self.logger.error(f"Error fetching {symbol}: {e}")

        self.data_cache = data_dict
        return data_dict

    def _fetch_yfinance(self, symbol, start_date, end_date, interval):
        """Fetch from Yahoo Finance."""
        # Convert crypto symbols for yfinance
        yf_symbol = symbol.replace('/', '-') if '/' in symbol else symbol
        ticker = yf.Ticker(yf_symbol)
        df = ticker.history(start=start_date, end=end_date, interval=interval)
        if df.empty:
            return None
        df = normalize_column_names(df)
        required = ['Open', 'High', 'Low', 'Close', 'Volume']
        if not all(c in df.columns for c in required):
            return None
        return df[required]

    def _fetch_ccxt(self, symbol, start_date, end_date, interval):
        """Fetch from CCXT exchange."""
        try:
            import ccxt
            from config import get_exchange_config

            exc_config = get_exchange_config()
            exchange_class = getattr(ccxt, exc_config['name'])
            exchange = exchange_class({
                'apiKey': exc_config['api_key'],
                'secret': exc_config['api_secret'],
                'sandbox': exc_config['sandbox'],
                'enableRateLimit': True,
            })

            tf_map = {'1m': '1m', '5m': '5m', '15m': '15m',
                       '1h': '1h', '1d': '1d', '1w': '1w'}
            timeframe = tf_map.get(interval, '1d')

            since = exchange.parse8601(f"{start_date}T00:00:00Z")
            all_ohlcv = []

            while True:
                ohlcv = exchange.fetch_ohlcv(symbol, timeframe, since, limit=1000)
                if not ohlcv:
                    break
                all_ohlcv.extend(ohlcv)
                since = ohlcv[-1][0] + 1
                end_ts = exchange.parse8601(f"{end_date}T23:59:59Z")
                if ohlcv[-1][0] >= end_ts:
                    break

            if not all_ohlcv:
                return None

            df = pd.DataFrame(all_ohlcv,
                              columns=['Timestamp', 'Open', 'High', 'Low', 'Close', 'Volume'])
            df['Timestamp'] = pd.to_datetime(df['Timestamp'], unit='ms')
            df.set_index('Timestamp', inplace=True)
            return df

        except ImportError:
            self.logger.warning("ccxt not installed, falling back to yfinance")
            return self._fetch_yfinance(symbol, start_date, end_date, interval)

    def fetch_latest(self, period='1d', interval='1m') -> Dict[str, pd.DataFrame]:
        """Fetch latest real-time data."""
        data_dict = {}
        for symbol in self.symbols:
            try:
                yf_symbol = symbol.replace('/', '-') if '/' in symbol else symbol
                df = yf.Ticker(yf_symbol).history(period=period, interval=interval)
                if not df.empty:
                    df = normalize_column_names(df)
                    df['Symbol'] = symbol
                    data_dict[symbol] = df
            except Exception as e:
                self.logger.error(f"Error fetching latest for {symbol}: {e}")
        return data_dict

    def get_current_price(self, symbol: str) -> Optional[float]:
        """Get current price for a symbol."""
        try:
            yf_symbol = symbol.replace('/', '-') if '/' in symbol else symbol
            data = yf.Ticker(yf_symbol).history(period='1d', interval='1m')
            if not data.empty:
                return float(data['Close'].iloc[-1])
        except Exception as e:
            self.logger.error(f"Error getting price for {symbol}: {e}")
        return None

    def validate_data(self, df: pd.DataFrame, symbol: str) -> bool:
        """Validate data quality."""
        if df is None or df.empty:
            return False
        if (df['Close'] <= 0).any():
            self.logger.error(f"Invalid prices in {symbol}")
            return False
        if (df['Volume'] < 0).any():
            self.logger.error(f"Invalid volume in {symbol}")
            return False
        return True
