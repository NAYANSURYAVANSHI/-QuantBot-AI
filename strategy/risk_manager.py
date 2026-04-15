"""Risk management with trailing stops and circuit breakers."""

import numpy as np
from typing import Dict, Optional
from utils.logger import setup_logger


class RiskManager:
    """Manage trading risk through position sizing, stops, and circuit breakers."""

    def __init__(self, initial_capital=100000, max_position_size=0.1,
                 max_positions=5, stop_loss_pct=0.02, take_profit_pct=0.05,
                 trailing_stop=True, trailing_stop_pct=0.015,
                 max_daily_loss=0.05, max_drawdown=0.15,
                 position_sizing_method='fixed', logger=None):
        self.initial_capital = initial_capital
        self.current_capital = initial_capital
        self.peak_capital = initial_capital
        self.max_position_size = max_position_size
        self.max_positions = max_positions
        self.stop_loss_pct = stop_loss_pct
        self.take_profit_pct = take_profit_pct
        self.trailing_stop = trailing_stop
        self.trailing_stop_pct = trailing_stop_pct
        self.max_daily_loss = max_daily_loss
        self.max_drawdown = max_drawdown
        self.position_sizing_method = position_sizing_method
        self.logger = logger or setup_logger("RiskManager")

        self.positions = {}
        self.daily_pnl = 0.0
        self.daily_start_capital = initial_capital
        self.circuit_breaker_active = False

    def calculate_position_size(self, symbol, price, confidence=1.0, volatility=None):
        """Calculate position size based on method."""
        if self.position_sizing_method == 'kelly':
            win_rate = confidence
            kelly = (win_rate * self.take_profit_pct - (1 - win_rate) * self.stop_loss_pct) / self.take_profit_pct
            kelly = max(0, min(kelly, self.max_position_size))
            position_value = self.current_capital * kelly
        elif self.position_sizing_method == 'risk_parity':
            vol = volatility or 0.02
            target_risk = self.max_position_size * self.current_capital * self.stop_loss_pct
            position_value = target_risk / vol
        else:  # fixed
            position_value = self.current_capital * self.max_position_size * confidence

        shares = int(position_value / price)
        return min(shares, int(self.current_capital / price))

    def check_risk_limits(self, symbol, action, shares, price):
        """Check if trade violates risk limits."""
        # Circuit breaker
        if self.circuit_breaker_active:
            self.logger.warning("Circuit breaker active — all trading halted")
            return False

        # Max drawdown check
        drawdown = (self.peak_capital - self.current_capital) / self.peak_capital
        if drawdown >= self.max_drawdown:
            self.circuit_breaker_active = True
            self.logger.warning(f"Max drawdown {drawdown:.1%} hit — circuit breaker activated")
            return False

        # Max daily loss
        if self.daily_pnl < -self.max_daily_loss * self.daily_start_capital:
            self.logger.warning(f"Daily loss limit reached: ${self.daily_pnl:.2f}")
            return False

        # Max positions
        if action == 'buy' and len(self.positions) >= self.max_positions:
            if symbol not in self.positions:
                self.logger.warning(f"Max positions ({self.max_positions}) reached")
                return False

        # Capital check
        if action == 'buy' and shares * price > self.current_capital:
            self.logger.warning("Insufficient capital")
            return False

        return True

    def open_position(self, symbol, shares, entry_price, action, atr=None):
        """Open position with stop-loss and take-profit."""
        stop_loss = self._calculate_stop_loss(entry_price, action, atr)
        take_profit = entry_price * (1 + self.take_profit_pct) if action == 'buy' else entry_price * (1 - self.take_profit_pct)

        self.positions[symbol] = {
            'shares': shares, 'entry_price': entry_price,
            'action': action, 'stop_loss': stop_loss,
            'take_profit': take_profit, 'current_price': entry_price,
            'highest_price': entry_price, 'lowest_price': entry_price,
            'unrealized_pnl': 0.0
        }
        self.current_capital -= shares * entry_price
        self.logger.info(f"Opened {action} {symbol} x{shares} @ ${entry_price:.2f} | SL=${stop_loss:.2f} TP=${take_profit:.2f}")

    def close_position(self, symbol, exit_price):
        """Close position and return realized PnL."""
        if symbol not in self.positions:
            return 0.0
        pos = self.positions[symbol]
        pnl = pos['shares'] * (exit_price - pos['entry_price']) if pos['action'] == 'buy' else pos['shares'] * (pos['entry_price'] - exit_price)
        self.current_capital += pos['shares'] * exit_price
        self.daily_pnl += pnl
        self.peak_capital = max(self.peak_capital, self.current_capital)
        del self.positions[symbol]
        self.logger.info(f"Closed {symbol} @ ${exit_price:.2f} | PnL=${pnl:.2f}")
        return pnl

    def update_position(self, symbol, current_price):
        """Update position — check stop/take-profit/trailing stop."""
        if symbol not in self.positions:
            return None
        pos = self.positions[symbol]
        pos['current_price'] = current_price

        if pos['action'] == 'buy':
            pos['unrealized_pnl'] = pos['shares'] * (current_price - pos['entry_price'])
            pos['highest_price'] = max(pos['highest_price'], current_price)

            # Trailing stop
            if self.trailing_stop:
                trailing_stop_price = pos['highest_price'] * (1 - self.trailing_stop_pct)
                pos['stop_loss'] = max(pos['stop_loss'], trailing_stop_price)

            if current_price <= pos['stop_loss']:
                self.logger.warning(f"Stop loss hit for {symbol}")
                return 'close'
            if current_price >= pos['take_profit']:
                self.logger.info(f"Take profit hit for {symbol}")
                return 'close'
        else:
            pos['unrealized_pnl'] = pos['shares'] * (pos['entry_price'] - current_price)
            pos['lowest_price'] = min(pos['lowest_price'], current_price)

            if self.trailing_stop:
                trailing_stop_price = pos['lowest_price'] * (1 + self.trailing_stop_pct)
                pos['stop_loss'] = min(pos['stop_loss'], trailing_stop_price)

            if current_price >= pos['stop_loss']:
                return 'close'
            if current_price <= pos['take_profit']:
                return 'close'
        return None

    def _calculate_stop_loss(self, entry_price, action, atr=None):
        dist = 2 * atr if atr else entry_price * self.stop_loss_pct
        return entry_price - dist if action == 'buy' else entry_price + dist

    def get_all_positions(self):
        return self.positions.copy()

    def get_total_exposure(self):
        return sum(p['shares'] * p['current_price'] for p in self.positions.values())

    def reset_daily_tracking(self):
        self.daily_pnl = 0.0
        self.daily_start_capital = self.current_capital

    def get_portfolio_summary(self):
        return {
            'capital': self.current_capital,
            'positions_count': len(self.positions),
            'total_exposure': self.get_total_exposure(),
            'unrealized_pnl': sum(p['unrealized_pnl'] for p in self.positions.values()),
            'daily_pnl': self.daily_pnl,
            'drawdown': (self.peak_capital - self.current_capital) / self.peak_capital,
            'circuit_breaker': self.circuit_breaker_active,
        }
