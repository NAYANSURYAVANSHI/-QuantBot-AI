"""LSTM Neural Network for time-series price prediction."""

import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from models.base_model import BaseModel
from utils.logger import setup_logger


class LSTMModel(BaseModel):
    """LSTM for time-series price prediction."""

    def __init__(self, model_type='classification', sequence_length=60,
                 units=None, dropout=0.2, learning_rate=0.001,
                 epochs=50, batch_size=32, **kwargs):
        super().__init__("LSTM", model_type)
        self.sequence_length = sequence_length
        self.units = units or [64, 32]
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.logger = setup_logger("LSTMModel")

    def _build_model(self, input_shape):
        """Build LSTM architecture."""
        try:
            import tensorflow as tf
            from tensorflow.keras.models import Sequential
            from tensorflow.keras.layers import LSTM, Dense, Dropout
            from tensorflow.keras.optimizers import Adam

            model = Sequential()
            # First LSTM layer
            model.add(LSTM(self.units[0], return_sequences=len(self.units) > 1,
                          input_shape=input_shape))
            model.add(Dropout(self.dropout))

            # Additional LSTM layers
            for i, u in enumerate(self.units[1:]):
                return_seq = i < len(self.units) - 2
                model.add(LSTM(u, return_sequences=return_seq))
                model.add(Dropout(self.dropout))

            # Output layer
            if self.model_type == 'classification':
                model.add(Dense(1, activation='sigmoid'))
                model.compile(optimizer=Adam(learning_rate=self.learning_rate),
                            loss='binary_crossentropy', metrics=['accuracy'])
            else:
                model.add(Dense(1))
                model.compile(optimizer=Adam(learning_rate=self.learning_rate),
                            loss='mse', metrics=['mae'])
            return model
        except ImportError:
            self.logger.error("TensorFlow not installed")
            raise

    def _create_sequences(self, X, y=None):
        """Create sequences for LSTM input."""
        X_vals = X.values if hasattr(X, 'values') else X
        Xs = []
        ys = []
        for i in range(self.sequence_length, len(X_vals)):
            Xs.append(X_vals[i - self.sequence_length:i])
            if y is not None:
                y_vals = y.values if hasattr(y, 'values') else y
                ys.append(y_vals[i])
        Xs = np.array(Xs)
        if y is not None:
            return Xs, np.array(ys)
        return Xs

    def train(self, X_train, y_train, X_val=None, y_val=None):
        self.feature_names = list(X_train.columns) if hasattr(X_train, 'columns') else []

        X_seq, y_seq = self._create_sequences(X_train, y_train)
        if len(X_seq) == 0:
            raise ValueError("Not enough data for LSTM sequences")

        self.model = self._build_model((X_seq.shape[1], X_seq.shape[2]))

        fit_params = {
            'epochs': self.epochs,
            'batch_size': self.batch_size,
            'verbose': 0,
        }

        if X_val is not None and y_val is not None:
            X_val_seq, y_val_seq = self._create_sequences(X_val, y_val)
            if len(X_val_seq) > 0:
                fit_params['validation_data'] = (X_val_seq, y_val_seq)

        history = self.model.fit(X_seq, y_seq, **fit_params)
        self.is_trained = True

        self.metrics['train_accuracy'] = float(history.history.get('accuracy', [0])[-1])
        if 'val_accuracy' in history.history:
            self.metrics['val_accuracy'] = float(history.history['val_accuracy'][-1])

        return self.metrics

    def predict(self, X):
        X_seq = self._create_sequences(X)
        if len(X_seq) == 0:
            return np.array([])
        preds = self.model.predict(X_seq, verbose=0)
        if self.model_type == 'classification':
            return (preds.flatten() > 0.5).astype(int)
        return preds.flatten()

    def predict_proba(self, X):
        X_seq = self._create_sequences(X)
        if len(X_seq) == 0:
            return np.array([])
        preds = self.model.predict(X_seq, verbose=0).flatten()
        return np.column_stack([1 - preds, preds])

    def evaluate(self, X_test, y_test):
        X_seq, y_seq = self._create_sequences(X_test, y_test)
        if len(X_seq) == 0:
            return {'accuracy': 0}

        preds = self.model.predict(X_seq, verbose=0).flatten()
        if self.model_type == 'classification':
            pred_classes = (preds > 0.5).astype(int)
            from sklearn.metrics import accuracy_score, f1_score
            return {
                'accuracy': accuracy_score(y_seq, pred_classes),
                'f1': f1_score(y_seq, pred_classes, zero_division=0),
            }
        from sklearn.metrics import mean_squared_error
        return {'rmse': np.sqrt(mean_squared_error(y_seq, preds))}

    def save_model(self, filepath):
        if not self.is_trained:
            raise ValueError("Cannot save untrained model")
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        # Save Keras model
        self.model.save(filepath + '.keras')
        # Save metadata
        joblib.dump({
            'model_name': self.model_name,
            'model_type': self.model_type,
            'feature_names': self.feature_names,
            'metrics': self.metrics,
            'is_trained': True,
            'sequence_length': self.sequence_length,
            'units': self.units,
        }, filepath + '_metadata.pkl')

    def load_model(self, filepath):
        import tensorflow as tf
        self.model = tf.keras.models.load_model(filepath + '.keras')
        meta = joblib.load(filepath + '_metadata.pkl')
        self.model_name = meta['model_name']
        self.model_type = meta.get('model_type', 'classification')
        self.feature_names = meta['feature_names']
        self.metrics = meta['metrics']
        self.is_trained = meta['is_trained']
        self.sequence_length = meta.get('sequence_length', 60)
