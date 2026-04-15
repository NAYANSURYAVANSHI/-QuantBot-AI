"""SQLite database schema and connection management."""

import sqlite3
import json
from pathlib import Path
from datetime import datetime
from utils.logger import setup_logger


class Database:
    """SQLite database manager for the trading bot."""

    def __init__(self, db_path="data/trading_bot.db", logger=None):
        self.db_path = db_path
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self.logger = logger or setup_logger("Database")
        self._create_tables()

    def _get_conn(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _create_tables(self):
        conn = self._get_conn()
        c = conn.cursor()

        c.execute('''CREATE TABLE IF NOT EXISTS market_data (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            timeframe TEXT DEFAULT '1d',
            open REAL, high REAL, low REAL, close REAL, volume REAL,
            rsi REAL, macd REAL, macd_signal REAL, bb_upper REAL, bb_lower REAL,
            atr REAL, obv REAL, vwap REAL,
            UNIQUE(symbol, timestamp, timeframe)
        )''')

        c.execute('''CREATE TABLE IF NOT EXISTS trades (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol TEXT NOT NULL,
            side TEXT NOT NULL,
            quantity REAL NOT NULL,
            entry_price REAL, exit_price REAL,
            entry_time TEXT, exit_time TEXT,
            pnl REAL, return_pct REAL,
            commission REAL DEFAULT 0,
            status TEXT DEFAULT 'open',
            reason TEXT,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        )''')

        c.execute('''CREATE TABLE IF NOT EXISTS signals (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            signal INTEGER,
            confidence REAL,
            model_name TEXT,
            prediction REAL,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        )''')

        c.execute('''CREATE TABLE IF NOT EXISTS model_metadata (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            version TEXT,
            model_type TEXT,
            accuracy REAL, precision_val REAL, recall REAL, f1_score REAL,
            sharpe_ratio REAL,
            training_date TEXT,
            file_path TEXT,
            params TEXT,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        )''')

        c.execute('''CREATE TABLE IF NOT EXISTS portfolio_state (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            total_value REAL, cash REAL, positions_value REAL,
            unrealized_pnl REAL, daily_pnl REAL,
            drawdown REAL,
            positions_json TEXT
        )''')

        conn.commit()
        conn.close()
        self.logger.info("Database tables initialized")

    # --- Market Data ---
    def save_market_data(self, symbol, df):
        conn = self._get_conn()
        for idx, row in df.iterrows():
            try:
                conn.execute(
                    '''INSERT OR REPLACE INTO market_data
                    (symbol, timestamp, open, high, low, close, volume)
                    VALUES (?, ?, ?, ?, ?, ?, ?)''',
                    (symbol, str(idx), row.get('Open'), row.get('High'),
                     row.get('Low'), row.get('Close'), row.get('Volume'))
                )
            except Exception:
                pass
        conn.commit()
        conn.close()

    def get_market_data(self, symbol, limit=500):
        conn = self._get_conn()
        rows = conn.execute(
            'SELECT * FROM market_data WHERE symbol=? ORDER BY timestamp DESC LIMIT ?',
            (symbol, limit)
        ).fetchall()
        conn.close()
        return [dict(r) for r in rows]

    # --- Trades ---
    def save_trade(self, trade_data):
        conn = self._get_conn()
        conn.execute(
            '''INSERT INTO trades (symbol, side, quantity, entry_price, exit_price,
            entry_time, exit_time, pnl, return_pct, commission, status, reason)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)''',
            (trade_data.get('symbol'), trade_data.get('side'), trade_data.get('quantity'),
             trade_data.get('entry_price'), trade_data.get('exit_price'),
             trade_data.get('entry_time'), trade_data.get('exit_time'),
             trade_data.get('pnl'), trade_data.get('return_pct'),
             trade_data.get('commission', 0), trade_data.get('status', 'closed'),
             trade_data.get('reason', ''))
        )
        conn.commit()
        conn.close()

    def get_trades(self, limit=100):
        conn = self._get_conn()
        rows = conn.execute(
            'SELECT * FROM trades ORDER BY created_at DESC LIMIT ?', (limit,)
        ).fetchall()
        conn.close()
        return [dict(r) for r in rows]

    # --- Signals ---
    def save_signal(self, signal_data):
        conn = self._get_conn()
        conn.execute(
            '''INSERT INTO signals (symbol, timestamp, signal, confidence, model_name, prediction)
            VALUES (?, ?, ?, ?, ?, ?)''',
            (signal_data.get('symbol'), signal_data.get('timestamp'),
             signal_data.get('signal'), signal_data.get('confidence'),
             signal_data.get('model_name'), signal_data.get('prediction'))
        )
        conn.commit()
        conn.close()

    def get_signals(self, symbol=None, limit=100):
        conn = self._get_conn()
        if symbol:
            rows = conn.execute(
                'SELECT * FROM signals WHERE symbol=? ORDER BY timestamp DESC LIMIT ?',
                (symbol, limit)
            ).fetchall()
        else:
            rows = conn.execute(
                'SELECT * FROM signals ORDER BY timestamp DESC LIMIT ?', (limit,)
            ).fetchall()
        conn.close()
        return [dict(r) for r in rows]

    # --- Model Metadata ---
    def save_model_metadata(self, meta):
        conn = self._get_conn()
        conn.execute(
            '''INSERT INTO model_metadata (name, version, model_type, accuracy,
            precision_val, recall, f1_score, training_date, file_path, params)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)''',
            (meta.get('name'), meta.get('version'), meta.get('model_type'),
             meta.get('accuracy'), meta.get('precision'), meta.get('recall'),
             meta.get('f1_score'), meta.get('training_date', datetime.now().isoformat()),
             meta.get('file_path'), json.dumps(meta.get('params', {})))
        )
        conn.commit()
        conn.close()

    def get_model_metadata(self):
        conn = self._get_conn()
        rows = conn.execute('SELECT * FROM model_metadata ORDER BY created_at DESC').fetchall()
        conn.close()
        return [dict(r) for r in rows]

    # --- Portfolio State ---
    def save_portfolio_state(self, state):
        conn = self._get_conn()
        conn.execute(
            '''INSERT INTO portfolio_state (timestamp, total_value, cash,
            positions_value, unrealized_pnl, daily_pnl, drawdown, positions_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)''',
            (datetime.now().isoformat(), state.get('total_value'),
             state.get('cash'), state.get('positions_value'),
             state.get('unrealized_pnl'), state.get('daily_pnl'),
             state.get('drawdown'), json.dumps(state.get('positions', {})))
        )
        conn.commit()
        conn.close()

    def get_portfolio_history(self, limit=500):
        conn = self._get_conn()
        rows = conn.execute(
            'SELECT * FROM portfolio_state ORDER BY timestamp DESC LIMIT ?', (limit,)
        ).fetchall()
        conn.close()
        return [dict(r) for r in rows]
