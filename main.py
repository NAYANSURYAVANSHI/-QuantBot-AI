"""ML-Based Automated Trading Bot — Main application entry point."""

import argparse
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from config import load_config
from utils.logger import setup_logger
from data.fetcher import MarketDataFetcher
from data.storage import DataStorage
from features.engineer import FeatureEngineer
from models.random_forest_model import RandomForestModel
from models.xgboost_model import XGBoostModel
from models.lstm_model import LSTMModel
from models.trainer import ModelTrainer
from strategy.signal_generator import SignalGenerator
from strategy.risk_manager import RiskManager
from backtesting.engine import BacktestEngine
from backtesting.metrics import PerformanceMetrics
from database.db import Database


def train_models(config):
    """Train all ML models on historical data."""
    logger = setup_logger("Main", config['logging']['level'])
    logger.info("Starting model training...")

    symbols = config['trading']['symbols']
    fetcher = MarketDataFetcher(symbols)
    data_dict = fetcher.fetch_historical_data(
        config['data']['start_date'], config['data']['end_date']
    )

    if not data_dict:
        logger.error("No data fetched. Exiting.")
        return

    symbol = symbols[0]
    df = data_dict[symbol]

    storage = DataStorage(config['data']['cache_dir'])
    storage.save_data(df, symbol, 'historical')

    # Feature engineering
    engineer = FeatureEngineer()
    X_train, X_test, y_train, y_test = engineer.prepare_ml_data(
        df, prediction_horizon=1,
        label_type=config['strategy']['signal_type'],
        test_size=config['models']['training']['test_size']
    )

    # Initialize models
    trainer = ModelTrainer()

    rf_model = RandomForestModel(model_type='classification',
                                  **config['models']['random_forest'])
    trainer.add_model('RandomForest', rf_model)

    xgb_model = XGBoostModel(model_type='classification',
                              **config['models']['xgboost'])
    trainer.add_model('XGBoost', xgb_model)

    lstm_model = LSTMModel(model_type='classification',
                            **config['models']['lstm'])
    trainer.add_model('LSTM', lstm_model)

    # Train
    logger.info("Training 3 models (RF, XGBoost, LSTM)...")
    trainer.train_all_models(X_train, y_train, X_test, y_test)

    # Evaluate
    results = trainer.evaluate_all_models(X_test, y_test)
    comparison = trainer.compare_models('accuracy')
    print("\nModel Comparison:")
    print(comparison)

    # Save
    trainer.save_all_models('saved_models')

    # Save metadata to database
    db = Database()
    for name, metrics in results.items():
        db.save_model_metadata({
            'name': name, 'model_type': 'classification',
            'accuracy': metrics.get('accuracy'),
            'precision': metrics.get('precision'),
            'recall': metrics.get('recall'),
            'f1_score': metrics.get('f1'),
        })

    logger.info("Training complete!")


def run_backtest(config):
    """Run backtest on historical data."""
    logger = setup_logger("Main", config['logging']['level'])
    logger.info("Starting backtest...")

    symbols = config['trading']['symbols']
    symbol = symbols[0]

    storage = DataStorage(config['data']['cache_dir'])
    df = storage.load_data(symbol, 'historical')

    if df is None:
        logger.info("No cached data, fetching...")
        fetcher = MarketDataFetcher(symbols)
        data = fetcher.fetch_historical_data(config['data']['start_date'], config['data']['end_date'])
        df = data.get(symbol)
        if df is None:
            logger.error("Failed to fetch data")
            return

    # Features
    engineer = FeatureEngineer()
    df_feat = engineer.create_features(df)
    feature_cols = engineer.select_features(df_feat)
    df_feat = engineer.normalize_features(df_feat, feature_cols, fit=True)

    # Load models
    models = {}
    for name, cls in [('RandomForest', RandomForestModel), ('XGBoost', XGBoostModel)]:
        try:
            m = cls()
            m.load_model(f'saved_models/{name}.pkl')
            models[name] = m
            logger.info(f"Loaded {name}")
        except Exception as e:
            logger.warning(f"Could not load {name}: {e}")

    try:
        lstm = LSTMModel()
        lstm.load_model('saved_models/LSTM')
        models['LSTM'] = lstm
        logger.info("Loaded LSTM")
    except Exception as e:
        logger.warning(f"Could not load LSTM: {e}")

    if not models:
        logger.error("No models loaded. Train first.")
        return

    # Generate signals
    signal_gen = SignalGenerator(
        models,
        confidence_threshold=config['models']['training']['prediction_threshold'],
        combine_models=config['strategy']['combine_models']
    )
    X = df_feat[feature_cols].dropna()
    signals = signal_gen.generate_signals(X)

    # Risk manager
    risk_mgr = RiskManager(
        initial_capital=config['trading']['initial_capital'],
        max_position_size=config['risk']['max_position_size'],
        max_positions=config['risk']['max_positions'],
        stop_loss_pct=config['risk']['stop_loss_pct'],
        take_profit_pct=config['risk']['take_profit_pct'],
        trailing_stop=config['risk']['trailing_stop'],
        trailing_stop_pct=config['risk'].get('trailing_stop_pct', 0.015),
        max_daily_loss=config['risk']['max_daily_loss'],
        max_drawdown=config['risk'].get('max_drawdown', 0.15),
        position_sizing_method=config['risk']['position_sizing']
    )

    # Run backtest
    backtest = BacktestEngine(
        initial_capital=config['trading']['initial_capital'],
        commission=config['backtesting']['commission'],
        slippage=config['backtesting']['slippage']
    )

    common = df.index.intersection(signals.index)
    results = backtest.run_backtest(df.loc[common], signals.loc[common], risk_mgr)

    # Metrics
    metrics = PerformanceMetrics.calculate_metrics(results['portfolio_df'], results['trades_df'])
    PerformanceMetrics.generate_report(metrics, results['portfolio_df'],
                                        results['trades_df'], output_dir='reports')
    logger.info("Backtest complete!")


def run_web(config):
    """Launch Flask web dashboard."""
    from web.app import create_app, socketio
    from config import get_flask_config

    flask_config = get_flask_config()
    app = create_app()

    print(f"\n{'='*60}")
    print(f"[*] ML Trading Bot Dashboard Starting...")
    print(f"{'='*60}")
    print(f"[+] Dashboard: http://localhost:{flask_config['PORT']}")
    print(f"[+] API:       http://localhost:{flask_config['PORT']}/api")
    print(f"{'='*60}\n")

    socketio.run(app, host='0.0.0.0', port=flask_config['PORT'],
                 debug=flask_config['DEBUG'], allow_unsafe_werkzeug=True)


def main():
    parser = argparse.ArgumentParser(description='ML Trading Bot')
    parser.add_argument('mode', choices=['train', 'backtest', 'paper', 'live', 'web'],
                       help='Operation mode')
    parser.add_argument('--config', default='config/config.yaml')

    args = parser.parse_args()
    config = load_config(args.config)

    if args.mode == 'train':
        train_models(config)
    elif args.mode == 'backtest':
        run_backtest(config)
    elif args.mode == 'web':
        run_web(config)
    elif args.mode == 'paper':
        print("Paper trading — use 'web' mode for dashboard-based paper trading")
    elif args.mode == 'live':
        print("[!] WARNING: Live trading involves real risk! Use paper trading first.")


if __name__ == '__main__':
    main()
