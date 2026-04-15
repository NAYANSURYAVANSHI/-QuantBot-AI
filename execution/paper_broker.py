"""Paper trading broker — simulates order execution in memory."""

from datetime import datetime
from utils.logger import setup_logger


class PaperBroker:
    """Simulates broker order execution for paper trading."""

    def __init__(self, initial_balance=100000, commission=0.001, logger=None):
        self.balance = initial_balance
        self.initial_balance = initial_balance
        self.commission = commission
        self.logger = logger or setup_logger("PaperBroker")
        self.positions = {}
        self.order_history = []
        self.order_id_counter = 0

    def place_order(self, symbol, side, quantity, price, order_type='market'):
        """Place a simulated order."""
        self.order_id_counter += 1
        order_id = f"PAPER-{self.order_id_counter:06d}"

        cost = quantity * price
        commission = cost * self.commission

        if side == 'buy':
            total = cost + commission
            if total > self.balance:
                self.logger.warning(f"Insufficient balance for {symbol}")
                return None
            self.balance -= total
            self.positions[symbol] = self.positions.get(symbol, 0) + quantity
        elif side == 'sell':
            if self.positions.get(symbol, 0) < quantity:
                self.logger.warning(f"Insufficient position for {symbol}")
                return None
            self.positions[symbol] -= quantity
            self.balance += cost - commission
            if self.positions[symbol] == 0:
                del self.positions[symbol]

        order = {
            'id': order_id, 'symbol': symbol, 'side': side,
            'quantity': quantity, 'price': price, 'type': order_type,
            'commission': commission, 'status': 'filled',
            'timestamp': datetime.now().isoformat()
        }
        self.order_history.append(order)
        self.logger.info(f"Order {order_id}: {side.upper()} {quantity} {symbol} @ ${price:.2f}")
        return order

    def get_balance(self):
        return self.balance

    def get_positions(self):
        return self.positions.copy()

    def get_portfolio_value(self, current_prices):
        """Calculate total portfolio value."""
        positions_value = sum(
            qty * current_prices.get(sym, 0)
            for sym, qty in self.positions.items()
        )
        return self.balance + positions_value

    def get_order_history(self):
        return self.order_history.copy()
