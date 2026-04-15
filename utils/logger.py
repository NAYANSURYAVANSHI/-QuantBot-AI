"""Logging utilities for the trading bot."""

import logging
import sys
from pathlib import Path
from datetime import datetime
from colorlog import ColoredFormatter


def setup_logger(name, level="INFO", log_file=None):
    """Create a configured logger instance."""
    logger = logging.getLogger(name)

    if logger.handlers:
        return logger

    logger.setLevel(getattr(logging, level.upper(), logging.INFO))

    # Console handler with color
    console = logging.StreamHandler(sys.stdout)
    console.setLevel(logging.DEBUG)
    fmt = "%(log_color)s%(asctime)s [%(name)s] %(levelname)s%(reset)s %(message)s"
    console.setFormatter(ColoredFormatter(fmt, datefmt="%H:%M:%S"))
    logger.addHandler(console)

    # File handler
    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file)
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(logging.Formatter(
            "%(asctime)s [%(name)s] %(levelname)s %(message)s"
        ))
        logger.addHandler(fh)

    return logger


class TradeLogger:
    """Specialized logger for trade events."""

    def __init__(self, log_dir="logs"):
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        self.logger = setup_logger(
            "TradeLog", "INFO",
            f"{log_dir}/trades_{datetime.now().strftime('%Y%m%d')}.log"
        )

    def log_trade(self, symbol, action, shares, price, reason=""):
        self.logger.info(
            f"TRADE | {action.upper():4s} | {symbol} | "
            f"qty={shares} | price=${price:.2f} | reason={reason}"
        )

    def log_signal(self, symbol, signal, confidence):
        self.logger.info(
            f"SIGNAL | {symbol} | signal={signal} | confidence={confidence:.4f}"
        )
