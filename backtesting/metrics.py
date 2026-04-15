"""Performance metrics and report generation."""

import pandas as pd
import numpy as np
from pathlib import Path


class PerformanceMetrics:
    """Calculate and report trading performance metrics."""

    @staticmethod
    def calculate_metrics(portfolio_df, trades_df):
        """Calculate comprehensive performance metrics."""
        metrics = {}
        if portfolio_df is None or len(portfolio_df) == 0:
            return metrics

        returns = portfolio_df['value'].pct_change().dropna()

        # Returns
        metrics['total_return'] = (portfolio_df['value'].iloc[-1] - portfolio_df['value'].iloc[0]) / portfolio_df['value'].iloc[0]
        n_days = len(portfolio_df)
        metrics['annualized_return'] = (1 + metrics['total_return']) ** (252 / max(n_days, 1)) - 1
        metrics['annualized_volatility'] = returns.std() * np.sqrt(252) if len(returns) > 0 else 0

        # Risk-adjusted
        rf = 0.02
        excess = returns.mean() - rf / 252
        metrics['sharpe_ratio'] = np.sqrt(252) * excess / (returns.std() + 1e-10)
        downside = returns[returns < 0].std()
        metrics['sortino_ratio'] = np.sqrt(252) * excess / (downside + 1e-10) if downside > 0 else 0

        # Drawdown
        cummax = portfolio_df['value'].cummax()
        drawdown = (portfolio_df['value'] - cummax) / cummax
        metrics['max_drawdown'] = drawdown.min()
        metrics['calmar_ratio'] = metrics['annualized_return'] / abs(metrics['max_drawdown']) if metrics['max_drawdown'] != 0 else 0

        # Trade stats
        if trades_df is not None and len(trades_df) > 0:
            sells = trades_df[trades_df['action'] == 'sell']
            metrics['total_trades'] = len(sells)
            if len(sells) > 0 and 'pnl' in sells.columns:
                winners = sells[sells['pnl'] > 0]
                losers = sells[sells['pnl'] <= 0]
                metrics['win_rate'] = len(winners) / len(sells)
                metrics['avg_win'] = winners['pnl'].mean() if len(winners) > 0 else 0
                metrics['avg_loss'] = losers['pnl'].mean() if len(losers) > 0 else 0
                metrics['profit_factor'] = abs(winners['pnl'].sum() / losers['pnl'].sum()) if len(losers) > 0 and losers['pnl'].sum() != 0 else float('inf')
                metrics['expectancy'] = sells['pnl'].mean()
                if 'holding_period' in sells.columns:
                    metrics['avg_holding_period'] = sells['holding_period'].mean()

        return metrics

    @staticmethod
    def generate_report(metrics, portfolio_df, trades_df, output_dir='reports'):
        """Generate performance report and save charts."""
        Path(output_dir).mkdir(parents=True, exist_ok=True)

        # Save metrics text
        with open(f'{output_dir}/metrics.txt', 'w') as f:
            f.write("PERFORMANCE REPORT\n")
            f.write("=" * 60 + "\n\n")
            for k, v in metrics.items():
                if isinstance(v, float):
                    f.write(f"{k}: {v:.4f}\n")
                else:
                    f.write(f"{k}: {v}\n")

        # Save data
        if portfolio_df is not None and len(portfolio_df) > 0:
            portfolio_df.to_csv(f'{output_dir}/portfolio_history.csv')
        if trades_df is not None and len(trades_df) > 0:
            trades_df.to_csv(f'{output_dir}/trades_history.csv', index=False)

        # Generate charts
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt

            if portfolio_df is not None and len(portfolio_df) > 0:
                fig, axes = plt.subplots(2, 1, figsize=(14, 10))

                # Equity curve
                axes[0].plot(portfolio_df['value'], color='#00d4aa', linewidth=1.5)
                axes[0].fill_between(range(len(portfolio_df)), portfolio_df['value'],
                                    alpha=0.1, color='#00d4aa')
                axes[0].set_title('Equity Curve', fontsize=14)
                axes[0].set_ylabel('Portfolio Value ($)')
                axes[0].grid(True, alpha=0.3)

                # Drawdown
                cummax = portfolio_df['value'].cummax()
                dd = (portfolio_df['value'] - cummax) / cummax * 100
                axes[1].fill_between(range(len(dd)), dd, color='#ff4757', alpha=0.4)
                axes[1].set_title('Drawdown', fontsize=14)
                axes[1].set_ylabel('Drawdown (%)')
                axes[1].grid(True, alpha=0.3)

                plt.tight_layout()
                plt.savefig(f'{output_dir}/equity_curve.png', dpi=150, bbox_inches='tight')
                plt.close()

        except Exception:
            pass

        return metrics
