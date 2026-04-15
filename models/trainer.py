"""Model training and evaluation utilities."""

import pandas as pd
import numpy as np
from typing import Dict, Tuple, Optional
from sklearn.model_selection import TimeSeriesSplit
from models.base_model import BaseModel
from utils.logger import setup_logger


class ModelTrainer:
    """Handles model training, evaluation, and comparison."""

    def __init__(self, logger=None):
        self.logger = logger or setup_logger("ModelTrainer")
        self.models = {}
        self.results = {}

    def add_model(self, name: str, model: BaseModel):
        self.models[name] = model
        self.logger.info(f"Added model: {name}")

    def train_all_models(self, X_train, y_train, X_val=None, y_val=None):
        self.logger.info(f"Training {len(self.models)} models...")
        for name in self.models:
            try:
                metrics = self.models[name].train(X_train, y_train, X_val, y_val)
                self.results[name] = metrics
                self.logger.info(f"{name} trained: {metrics}")
            except Exception as e:
                self.logger.error(f"Error training {name}: {e}")
        return self.results

    def evaluate_all_models(self, X_test, y_test):
        results = {}
        for name, model in self.models.items():
            try:
                results[name] = model.evaluate(X_test, y_test)
                self.logger.info(f"{name} eval: {results[name]}")
            except Exception as e:
                self.logger.error(f"Error evaluating {name}: {e}")
        return results

    def compare_models(self, metric='accuracy'):
        data = []
        for name, metrics in self.results.items():
            data.append({
                'model': name,
                f'train_{metric}': metrics.get(f'train_{metric}'),
                f'val_{metric}': metrics.get(f'val_{metric}'),
            })
        df = pd.DataFrame(data).sort_values(f'val_{metric}', ascending=False)
        return df

    def get_best_model(self, metric='accuracy') -> Tuple[str, BaseModel]:
        best_name = None
        best_score = -np.inf
        for name, metrics in self.results.items():
            score = metrics.get(f'val_{metric}', -np.inf)
            if score > best_score:
                best_score = score
                best_name = name
        if best_name is None:
            raise ValueError("No trained models")
        return best_name, self.models[best_name]

    def save_all_models(self, save_dir="saved_models"):
        from pathlib import Path
        Path(save_dir).mkdir(parents=True, exist_ok=True)
        for name, model in self.models.items():
            if model.is_trained:
                filepath = f"{save_dir}/{name}.pkl"
                model.save_model(filepath)
                self.logger.info(f"Saved {name}")

    def cross_validate(self, model, X, y, n_splits=5):
        tscv = TimeSeriesSplit(n_splits=n_splits)
        scores = {'train': [], 'val': []}
        for train_idx, val_idx in tscv.split(X):
            X_t, X_v = X.iloc[train_idx], X.iloc[val_idx]
            y_t, y_v = y.iloc[train_idx], y.iloc[val_idx]
            metrics = model.train(X_t, y_t, X_v, y_v)
            scores['train'].append(metrics.get('train_accuracy', 0))
            scores['val'].append(metrics.get('val_accuracy', 0))
        return {
            'mean_train': np.mean(scores['train']),
            'mean_val': np.mean(scores['val']),
            'std_val': np.std(scores['val']),
        }
