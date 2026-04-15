"""Flask routes — REST API and page routes."""

import os
import json
import threading
from pathlib import Path
from flask import Blueprint, render_template, jsonify, request, send_file
from datetime import datetime
import pandas as pd
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from config import load_config, get_exchange_config
from data.fetcher import MarketDataFetcher
from data.storage import DataStorage
from database.db import Database

main_bp = Blueprint('main', __name__)
api_bp = Blueprint('api', __name__)

# Global bot state
bot_state = {
    'status': 'idle',
    'mode': 'paper',
    'training_progress': 0,
    'backtest_running': False,
    'last_update': None,
    'start_time': None,
}


# ============================================================================
# Page Routes
# ============================================================================
@main_bp.route('/')
def index():
    return render_template('dashboard.html')

@main_bp.route('/backtest')
def backtest_page():
    return render_template('backtest.html')

@main_bp.route('/models')
def models_page():
    return render_template('models.html')

@main_bp.route('/live')
def live_trading_page():
    return render_template('live_trading.html')

@main_bp.route('/settings')
def settings_page():
    return render_template('settings.html')


# ============================================================================
# API Routes
# ============================================================================
@api_bp.route('/status')
def get_status():
    try:
        config = load_config()
        models_dir = Path('saved_models')
        models = [f.stem for f in models_dir.glob('*.pkl')] if models_dir.exists() else []
        return jsonify({
            'status': bot_state['status'],
            'mode': bot_state['mode'],
            'timestamp': datetime.now().isoformat(),
            'models_loaded': len(models),
            'models': models,
            'uptime': str(datetime.now() - bot_state['start_time']) if bot_state['start_time'] else None,
            'config': {
                'symbols': config['trading']['symbols'],
                'mode': config['trading']['mode'],
                'initial_capital': config['trading']['initial_capital']
            }
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@api_bp.route('/portfolio')
def get_portfolio():
    try:
        portfolio_file = Path('reports/portfolio_history.csv')
        if not portfolio_file.exists():
            config = load_config()
            cap = config['trading']['initial_capital']
            return jsonify({
                'value': cap, 'cash': cap, 'positions_value': 0,
                'total_return': 0, 'daily_pnl': 0, 'positions': [],
                'equity_history': []
            })

        df = pd.read_csv(portfolio_file, index_col=0, parse_dates=True)
        latest = df.iloc[-1]
        first = df.iloc[0]
        total_return = (latest['value'] - first['value']) / first['value']
        daily_pnl = latest['value'] - df.iloc[-2]['value'] if len(df) > 1 else 0

        return jsonify({
            'value': float(latest['value']),
            'cash': float(latest.get('cash', 0)),
            'positions_value': float(latest.get('positions_value', 0)),
            'total_return': float(total_return),
            'daily_pnl': float(daily_pnl),
            'equity_history': {
                'dates': [str(d) for d in df.index[-100:]],
                'values': df['value'].tail(100).tolist()
            }
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@api_bp.route('/trades')
def get_trades():
    try:
        db = Database()
        trades = db.get_trades(limit=50)
        if not trades:
            trades_file = Path('reports/trades_history.csv')
            if trades_file.exists():
                df = pd.read_csv(trades_file)
                trades = df.to_dict('records')
        return jsonify({'trades': trades, 'count': len(trades)})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@api_bp.route('/signals')
def get_signals():
    try:
        db = Database()
        symbol = request.args.get('symbol')
        signals = db.get_signals(symbol=symbol, limit=50)
        return jsonify({'signals': signals, 'count': len(signals)})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@api_bp.route('/performance')
def get_performance():
    try:
        metrics_file = Path('reports/metrics.txt')
        if not metrics_file.exists():
            return jsonify({
                'sharpe_ratio': 0, 'max_drawdown': 0, 'win_rate': 0,
                'total_trades': 0, 'profit_factor': 0, 'total_return': 0,
                'sortino_ratio': 0, 'calmar_ratio': 0, 'expectancy': 0,
            })

        metrics = {}
        with open(metrics_file) as f:
            for line in f:
                if ':' in line and '=' not in line:
                    k, v = line.strip().split(':', 1)
                    try:
                        metrics[k.strip()] = float(v.strip())
                    except ValueError:
                        metrics[k.strip()] = v.strip()
        return jsonify(metrics)
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@api_bp.route('/models')
def get_models():
    try:
        db = Database()
        models = db.get_model_metadata()
        if not models:
            models_dir = Path('saved_models')
            if models_dir.exists():
                models = [{'name': f.stem, 'file': str(f),
                          'size': f.stat().st_size} for f in models_dir.glob('*.pkl')]
        return jsonify({'models': models, 'count': len(models)})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@api_bp.route('/config', methods=['GET', 'POST'])
def manage_config():
    try:
        if request.method == 'GET':
            return jsonify(load_config())
        else:
            import yaml
            with open('config/config.yaml', 'w') as f:
                yaml.dump(request.json, f, default_flow_style=False)
            return jsonify({'success': True})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@api_bp.route('/data/<symbol>')
def get_market_data(symbol):
    try:
        storage = DataStorage()
        df = storage.load_data(symbol, 'historical')
        if df is None:
            fetcher = MarketDataFetcher([symbol])
            data = fetcher.fetch_historical_data()
            df = data.get(symbol)
        if df is None:
            return jsonify({'error': f'No data for {symbol}'}), 404

        # Return last 200 candles for charting
        tail = df.tail(200)
        candles = []
        for idx, row in tail.iterrows():
            candles.append({
                'time': str(idx), 'open': float(row['Open']),
                'high': float(row['High']), 'low': float(row['Low']),
                'close': float(row['Close']),
                'volume': float(row['Volume']) if 'Volume' in row else 0
            })
        return jsonify({'symbol': symbol, 'candles': candles, 'count': len(candles)})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@api_bp.route('/equity-curve')
def get_equity_curve():
    try:
        f = Path('reports/portfolio_history.csv')
        if not f.exists():
            return jsonify({'labels': [], 'values': []})
        df = pd.read_csv(f, index_col=0, parse_dates=True)
        return jsonify({
            'labels': [str(d) for d in df.index],
            'values': df['value'].tolist(),
            'cash': df['cash'].tolist() if 'cash' in df else [],
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


# Background trading thread
_trading_thread = None
_stop_event = threading.Event()


def _signal_loop():
    """Background loop: load models → fetch data → generate signals → save."""
    import time
    import numpy as np
    from features.engineer import FeatureEngineer
    from models.random_forest_model import RandomForestModel
    from models.xgboost_model import XGBoostModel
    from strategy.signal_generator import SignalGenerator
    from utils.logger import setup_logger

    logger = setup_logger("SignalLoop")
    db = Database()
    config = load_config()
    symbols = config['trading']['symbols']

    # Load trained models
    models = {}
    for name, cls in [('RandomForest', RandomForestModel), ('XGBoost', XGBoostModel)]:
        try:
            m = cls()
            m.load_model(f'saved_models/{name}.pkl')
            models[name] = m
            logger.info(f"Loaded {name}")
        except Exception as e:
            logger.warning(f"Could not load {name}: {e}")

    if not models:
        logger.error("No models loaded — train models first")
        bot_state['status'] = 'error'
        return

    engineer = FeatureEngineer()
    signal_gen = SignalGenerator(
        models,
        confidence_threshold=config['models']['training']['prediction_threshold'],
        combine_models=config['strategy']['combine_models']
    )
    cycle = 0

    while not _stop_event.is_set():
        cycle += 1
        logger.info(f"Signal cycle #{cycle}")

        for symbol in symbols:
            try:
                # Load cached data
                storage = DataStorage()
                df = storage.load_data(symbol, 'historical')
                if df is None:
                    fetcher = MarketDataFetcher([symbol])
                    data = fetcher.fetch_historical_data()
                    df = data.get(symbol)
                if df is None:
                    continue

                # Feature engineering
                df_feat = engineer.create_features(df)
                feature_cols = engineer.select_features(df_feat)
                df_feat = df_feat.dropna()
                if len(df_feat) == 0:
                    continue

                # Normalize
                X = df_feat[feature_cols].fillna(0)
                from sklearn.preprocessing import StandardScaler
                scaler = StandardScaler()
                X_scaled = pd.DataFrame(
                    scaler.fit_transform(X), columns=feature_cols, index=X.index
                )

                # Generate signals (last 5 rows)
                tail = X_scaled.tail(5)
                signals = signal_gen.generate_signals(tail)

                # Save latest signal to DB
                latest = signals.iloc[-1]
                sig_val = int(latest.get('signal', 0))
                conf_val = float(latest.get('confidence', 0))

                db.save_signal({
                    'symbol': symbol,
                    'timestamp': datetime.now().isoformat(),
                    'signal': sig_val,
                    'confidence': conf_val,
                    'model_name': 'ensemble',
                    'prediction': float(latest.get('prediction', 0)),
                })

                sig_text = {1: 'BUY', -1: 'SELL', 0: 'HOLD'}.get(sig_val, 'HOLD')
                logger.info(f"{symbol}: {sig_text} (confidence={conf_val:.2%})")

            except Exception as e:
                logger.error(f"Error processing {symbol}: {e}")

        # Wait 30 seconds before next cycle
        bot_state['last_update'] = datetime.now().isoformat()
        _stop_event.wait(30)

    logger.info("Signal loop stopped")


@api_bp.route('/start-bot', methods=['POST'])
def start_bot():
    global _trading_thread, _stop_event
    try:
        params = request.json or {}
        if bot_state['status'] == 'running':
            return jsonify({'success': False, 'message': 'Bot already running'})

        _stop_event = threading.Event()
        _trading_thread = threading.Thread(target=_signal_loop, daemon=True)
        _trading_thread.start()

        bot_state['status'] = 'running'
        bot_state['mode'] = params.get('mode', 'paper')
        bot_state['start_time'] = datetime.now()
        return jsonify({'success': True, 'message': 'Bot started — generating signals', 'mode': bot_state['mode']})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@api_bp.route('/stop-bot', methods=['GET', 'POST'])
def stop_bot():
    global _trading_thread
    try:
        _stop_event.set()
        if _trading_thread and _trading_thread.is_alive():
            _trading_thread.join(timeout=5)
        _trading_thread = None
        bot_state['status'] = 'idle'
        bot_state['start_time'] = None
        return jsonify({'success': True, 'message': 'Bot stopped'})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@api_bp.route('/model/retrain', methods=['POST'])
def retrain_model():
    try:
        bot_state['status'] = 'training'
        bot_state['training_progress'] = 0

        def _train():
            try:
                from main import train_models
                config = load_config()
                train_models(config)
                bot_state['status'] = 'idle'
                bot_state['training_progress'] = 100
            except Exception:
                bot_state['status'] = 'error'

        thread = threading.Thread(target=_train, daemon=True)
        thread.start()
        return jsonify({'success': True, 'message': 'Training started'})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@api_bp.route('/backtest', methods=['POST'])
def run_backtest():
    try:
        bot_state['backtest_running'] = True

        def _backtest():
            try:
                from main import run_backtest as rb
                config = load_config()
                rb(config)
                bot_state['backtest_running'] = False
            except Exception:
                bot_state['backtest_running'] = False

        thread = threading.Thread(target=_backtest, daemon=True)
        thread.start()
        return jsonify({'success': True, 'message': 'Backtest started'})
    except Exception as e:
        return jsonify({'error': str(e)}), 500
