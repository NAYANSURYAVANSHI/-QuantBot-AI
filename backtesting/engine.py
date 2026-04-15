"""Backtesting engine for strategy evaluation."""

import pandas as pd
import numpy as np
from utils.logger import setup_logger, TradeLogger


class BacktestEngine:
    """Simulate trading strategy on historical data."""

    def __init__(self, initial_capital=100000, commission=0.001,
                 slippage=0.0005, logger=None):
        self.initial_capital = initial_capital
        self.commission = commission
        self.slippage = slippage
        self.logger = logger or setup_logger("BacktestEngine")
        self.trade_logger = TradeLogger()
        self.reset()

    def reset(self):
        self.cash = self.initial_capital
        self.positions = {}
        self.portfolio_value = []
        self.trades = []

    def run_backtest(self, price_data, signals, risk_manager=None):
        """Run backtest simulation."""
        self.logger.info("Starting backtest...")
        self.reset()

        common_idx = price_data.index.intersection(signals.index)
        price_data = price_data.loc[common_idx]
        signals = signals.loc[common_idx]

        self.logger.info(f"Backtesting {len(price_data)} periods")

        for date in price_data.index:
            price = price_data.loc[date, 'Close']
            signal = signals.loc[date, 'signal']
            confidence = signals.loc[date, 'confidence'] if 'confidence' in signals.columns else 1.0
            symbol = price_data.loc[date, 'Symbol'] if 'Symbol' in price_data.columns else 'ASSET'

            # Update existing positions
            if risk_manager and symbol in self.positions:
                action = risk_manager.update_position(symbol, price)
                if action == 'close':
                    self._close_position(symbol, price, date, 'stop/profit')

            # Process signals
            if signal == 1 and symbol not in self.positions:
                self._open_position(symbol, price, date, 'buy', confidence, risk_manager)
            elif signal == -1 and symbol in self.positions:
                self._close_position(symbol, price, date, 'signal')

            # Portfolio snapshot
            pos_val = sum(p['shares'] * price for p in self.positions.values())
            self.portfolio_value.append({
                'date': date, 'value': self.cash + pos_val,
                'cash': self.cash, 'positions_value': pos_val
            })

        # Close remaining
        if len(price_data) > 0:
            final_price = price_data['Close'].iloc[-1]
            for sym in list(self.positions.keys()):
                self._close_position(sym, final_price, price_data.index[-1], 'end')

        return self._compile_results()

    def _open_position(self, symbol, price, date, action, confidence=1.0, risk_mgr=None):
        if risk_mgr:
            shares = risk_mgr.calculate_position_size(symbol, price, confidence)
            if not risk_mgr.check_risk_limits(symbol, action, shares, price):
                return
        else:
            shares = int(self.cash * 0.1 / price)

        if shares <= 0:
            return

        cost = shares * price * (1 + self.commission + self.slippage)
        if cost > self.cash:
            return

        self.cash -= cost
        self.positions[symbol] = {
            'shares': shares, 'entry_price': price, 'entry_date': date, 'action': action
        }
        self.trades.append({
            'date': date, 'symbol': symbol, 'action': 'buy',
            'shares': shares, 'price': price,
            'commission': shares * price * self.commission
        })
        if risk_mgr:
            risk_mgr.open_position(symbol, shares, price, action)

    def _close_position(self, symbol, price, date, reason):
        if symbol not in self.positions:
            return
        pos = self.positions[symbol]
        proceeds = pos['shares'] * price * (1 - self.commission - self.slippage)
        pnl = proceeds - pos['shares'] * pos['entry_price']
        self.cash += proceeds

        holding = (date - pos['entry_date']).days if hasattr(date, 'day') else 0
        self.trades.append({
            'date': date, 'symbol': symbol, 'action': 'sell',
            'shares': pos['shares'], 'price': price, 'pnl': pnl,
            'return': pnl / (pos['shares'] * pos['entry_price']),
            'holding_period': holding, 'reason': reason,
            'commission': pos['shares'] * price * self.commission
        })
        del self.positions[symbol]

    def _compile_results(self):
        portfolio_df = pd.DataFrame(self.portfolio_value)
        trades_df = pd.DataFrame(self.trades)

        if len(portfolio_df) > 0:
            portfolio_df['returns'] = portfolio_df['value'].pct_change()
            final = portfolio_df['value'].iloc[-1]
        else:
            final = self.initial_capital

        total_return = (final - self.initial_capital) / self.initial_capital

        # Trade stats
        if len(trades_df) > 0:
            sells = trades_df[trades_df['action'] == 'sell']
            if len(sells) > 0:
                winners = sells[sells['pnl'] > 0]
                losers = sells[sells['pnl'] <= 0]
                win_rate = len(winners) / len(sells)
                avg_win = winners['pnl'].mean() if len(winners) > 0 else 0
                avg_loss = losers['pnl'].mean() if len(losers) > 0 else 0
                profit_factor = abs(winners['pnl'].sum() / losers['pnl'].sum()) if len(losers) > 0 and losers['pnl'].sum() != 0 else float('inf')
            else:
                win_rate = avg_win = avg_loss = profit_factor = 0
        else:
            win_rate = avg_win = avg_loss = profit_factor = 0

        return {
            'initial_capital': self.initial_capital,
            'final_value': final,
            'total_return': total_return,
            'total_trades': len(trades_df),
            'win_rate': win_rate,
            'avg_win': avg_win,
            'avg_loss': avg_loss,
            'profit_factor': profit_factor,
            'portfolio_df': portfolio_df,
            'trades_df': trades_df,
        }
