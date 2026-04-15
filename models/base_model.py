"""Base model interface for all ML models."""

from abc import ABC, abstractmethod
import pandas as pd
import numpy as np
from typing import Dict, Optional
import joblib
from pathlib import Path


class BaseModel(ABC):
    """Abstract base class for all trading models."""

    def __init__(self, model_name: str, model_type: str = 'classification'):
        self.model_name = model_name
        self.model_type = model_type
        self.model = None
        self.is_trained = False
        self.feature_names = []
        self.metrics = {}

    @abstractmethod
    def train(self, X_train, y_train, X_val=None, y_val=None) -> Dict[str, float]:
        pass

    @abstractmethod
    def predict(self, X) -> np.ndarray:
        pass

    @abstractmethod
    def predict_proba(self, X) -> np.ndarray:
        pass

    @abstractmethod
    def evaluate(self, X_test, y_test) -> Dict[str, float]:
        pass

    def save_model(self, filepath: str):
        if not self.is_trained:
            raise ValueError("Cannot save untrained model")
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({
            'model': self.model,
            'model_name': self.model_name,
            'model_type': self.model_type,
            'feature_names': self.feature_names,
            'metrics': self.metrics,
            'is_trained': self.is_trained
        }, filepath)

    def load_model(self, filepath: str):
        if not Path(filepath).exists():
            raise FileNotFoundError(f"Model not found: {filepath}")
        data = joblib.load(filepath)
        self.model = data['model']
        self.model_name = data['model_name']
        self.model_type = data.get('model_type', 'classification')
        self.feature_names = data['feature_names']
        self.metrics = data['metrics']
        self.is_trained = data['is_trained']

    def get_metrics(self) -> Dict[str, float]:
        return self.metrics

    def get_feature_importance(self) -> Optional[pd.DataFrame]:
        return None
