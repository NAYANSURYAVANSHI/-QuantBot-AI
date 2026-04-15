"""Signal generation from ML predictions."""

import pandas as pd
import numpy as np
from utils.logger import setup_logger


class SignalGenerator:
    """Generate trading signals from ML model predictions."""

    def __init__(self, models, confidence_threshold=0.6,
                 combine_models=True, logger=None):
        self.models = models
        self.confidence_threshold = confidence_threshold
        self.combine_models = combine_models
        self.logger = logger or setup_logger("SignalGenerator")

    def generate_signals(self, X):
        """Generate BUY/SELL/HOLD signals from model ensemble."""
        signals_df = pd.DataFrame(index=X.index)
        predictions = {}
        confidences = {}

        for name, model in self.models.items():
            try:
                pred = model.predict(X)
                predictions[name] = pred
                try:
                    proba = model.predict_proba(X)
                    conf = proba[:, 1] if proba.ndim > 1 else proba
                    confidences[name] = conf
                except Exception:
                    confidences[name] = np.abs(pred)
            except Exception as e:
                self.logger.error(f"Prediction error for {name}: {e}")

        if not predictions:
            signals_df['signal'] = 0
            signals_df['confidence'] = 0.0
            return signals_df

        # Ensemble combination
        if self.combine_models and len(predictions) > 1:
            combined_pred = np.zeros(len(X))
            combined_conf = np.zeros(len(X))

            for name in predictions:
                pred = predictions[name]
                conf = confidences[name]
                # Pad shorter predictions (LSTM sequences)
                if len(pred) < len(X):
                    pred = np.pad(pred, (len(X) - len(pred), 0), constant_values=0)
                    conf = np.pad(conf, (len(X) - len(conf), 0), constant_values=0)
                combined_pred += pred * conf
                combined_conf += conf

            combined_conf /= len(predictions)
            combined_pred = combined_pred / (combined_conf * len(predictions) + 1e-8)

            signals_df['prediction'] = combined_pred
            signals_df['confidence'] = combined_conf
        else:
            name = list(predictions.keys())[0]
            pred = predictions[name]
            conf = confidences[name]
            if len(pred) < len(X):
                pred = np.pad(pred, (len(X) - len(pred), 0), constant_values=0)
                conf = np.pad(conf, (len(X) - len(conf), 0), constant_values=0)
            signals_df['prediction'] = pred
            signals_df['confidence'] = conf

        # Generate signals: 1=BUY, -1=SELL, 0=HOLD
        signals_df['signal'] = 0
        buy_mask = (signals_df['prediction'] > 0.5) & (signals_df['confidence'] >= self.confidence_threshold)
        sell_mask = (signals_df['prediction'] <= 0.5) & (signals_df['confidence'] >= self.confidence_threshold)
        signals_df.loc[buy_mask, 'signal'] = 1
        signals_df.loc[sell_mask, 'signal'] = -1

        counts = signals_df['signal'].value_counts().to_dict()
        self.logger.info(f"Signals generated: {counts}")
        return signals_df

    def filter_signals(self, signals_df, min_holding=5):
        """Prevent excessive trading with minimum holding period."""
        filtered = signals_df.copy()
        last_signal = 0
        held = 0
        for i in range(len(filtered)):
            cur = filtered.iloc[i]['signal']
            if last_signal != 0 and held < min_holding:
                filtered.iloc[i, filtered.columns.get_loc('signal')] = last_signal
                held += 1
            else:
                if cur != last_signal:
                    last_signal = cur
                    held = 0
                else:
                    held += 1
        return filtered
