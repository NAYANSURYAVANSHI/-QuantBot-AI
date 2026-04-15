"""CCXT exchange broker integration."""

from utils.logger import setup_logger


class CCXTBroker:
    """Live trading broker via CCXT."""

    def __init__(self, exchange_name='binance', api_key='', api_secret='',
                 sandbox=True, logger=None):
        self.logger = logger or setup_logger("CCXTBroker")
        try:
            import ccxt
            exchange_class = getattr(ccxt, exchange_name)
            self.exchange = exchange_class({
                'apiKey': api_key,
                'secret': api_secret,
                'sandbox': sandbox,
                'enableRateLimit': True,
            })
            if sandbox:
                self.exchange.set_sandbox_mode(True)
            self.logger.info(f"Connected to {exchange_name} ({'sandbox' if sandbox else 'live'})")
        except Exception as e:
            self.logger.error(f"Failed to connect: {e}")
            self.exchange = None

    def place_order(self, symbol, side, quantity, price=None, order_type='market'):
        """Place an order on the exchange."""
        if not self.exchange:
            return None
        try:
            if order_type == 'market':
                order = self.exchange.create_order(symbol, 'market', side, quantity)
            else:
                order = self.exchange.create_order(symbol, 'limit', side, quantity, price)
            self.logger.info(f"Order placed: {order['id']} {side} {quantity} {symbol}")
            return order
        except Exception as e:
            self.logger.error(f"Order failed: {e}")
            return None

    def get_balance(self):
        if not self.exchange:
            return {}
        try:
            return self.exchange.fetch_balance()
        except Exception as e:
            self.logger.error(f"Balance fetch failed: {e}")
            return {}

    def get_positions(self):
        if not self.exchange:
            return []
        try:
            return self.exchange.fetch_positions()
        except Exception as e:
            self.logger.error(f"Positions fetch failed: {e}")
            return []

    def get_ticker(self, symbol):
        if not self.exchange:
            return None
        try:
            return self.exchange.fetch_ticker(symbol)
        except Exception as e:
            self.logger.error(f"Ticker fetch failed: {e}")
            return None

    def cancel_order(self, order_id, symbol):
        if not self.exchange:
            return None
        try:
            return self.exchange.cancel_order(order_id, symbol)
        except Exception as e:
            self.logger.error(f"Cancel failed: {e}")
            return None
