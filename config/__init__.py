"""Configuration loader with .env support."""

import os
import yaml
from pathlib import Path
from dotenv import load_dotenv

# Load .env file
load_dotenv(Path(__file__).parent.parent / '.env')


def load_config(config_path=None):
    """Load configuration from YAML file, with .env overrides."""
    if config_path is None:
        config_path = Path(__file__).parent / 'config.yaml'

    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    # Override with environment variables
    env_overrides = {
        'trading.initial_capital': ('INITIAL_CAPITAL', float),
        'trading.mode': ('TRADING_MODE', str),
        'risk.max_position_size': ('MAX_POSITION_SIZE', float),
        'risk.stop_loss_pct': ('STOP_LOSS_PCT', float),
        'risk.take_profit_pct': ('TAKE_PROFIT_PCT', float),
        'logging.level': ('LOG_LEVEL', str),
    }

    for key_path, (env_var, cast) in env_overrides.items():
        val = os.getenv(env_var)
        if val is not None:
            keys = key_path.split('.')
            d = config
            for k in keys[:-1]:
                d = d.setdefault(k, {})
            d[keys[-1]] = cast(val)

    return config


def get_db_url():
    """Get database URL from environment."""
    return os.getenv('DATABASE_URL', 'sqlite:///trading_bot.db')


def get_exchange_config():
    """Get exchange configuration from environment."""
    return {
        'name': os.getenv('EXCHANGE_NAME', 'binance'),
        'api_key': os.getenv('EXCHANGE_API_KEY', ''),
        'api_secret': os.getenv('EXCHANGE_API_SECRET', ''),
        'sandbox': os.getenv('EXCHANGE_SANDBOX', 'true').lower() == 'true',
    }


def get_flask_config():
    """Get Flask configuration from environment."""
    return {
        'SECRET_KEY': os.getenv('FLASK_SECRET_KEY', 'dev-key'),
        'DEBUG': os.getenv('FLASK_DEBUG', 'true').lower() == 'true',
        'PORT': int(os.getenv('FLASK_PORT', 5000)),
    }
