"""Random Forest model for trend classification."""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from models.base_model import BaseModel


class RandomForestModel(BaseModel):
    """Random Forest for trend classification / regression."""

    def __init__(self, model_type='classification', n_estimators=100,
                 max_depth=10, min_samples_split=5, random_state=42, **kwargs):
        super().__init__("RandomForest", model_type)
        if model_type == 'classification':
            self.model = RandomForestClassifier(
                n_estimators=n_estimators, max_depth=max_depth,
                min_samples_split=min_samples_split, random_state=random_state,
                n_jobs=-1
            )
        else:
            self.model = RandomForestRegressor(
                n_estimators=n_estimators, max_depth=max_depth,
                min_samples_split=min_samples_split, random_state=random_state,
                n_jobs=-1
            )

    def train(self, X_train, y_train, X_val=None, y_val=None):
        self.feature_names = list(X_train.columns) if hasattr(X_train, 'columns') else []
        self.model.fit(X_train, y_train)
        self.is_trained = True

        self.metrics['train_accuracy'] = self.model.score(X_train, y_train)
        if X_val is not None and y_val is not None:
            self.metrics['val_accuracy'] = self.model.score(X_val, y_val)
            if self.model_type == 'classification':
                preds = self.model.predict(X_val)
                self.metrics['val_precision'] = precision_score(y_val, preds, zero_division=0)
                self.metrics['val_recall'] = recall_score(y_val, preds, zero_division=0)
                self.metrics['val_f1'] = f1_score(y_val, preds, zero_division=0)
        return self.metrics

    def predict(self, X):
        return self.model.predict(X)

    def predict_proba(self, X):
        if self.model_type == 'classification':
            return self.model.predict_proba(X)
        return np.abs(self.model.predict(X))

    def evaluate(self, X_test, y_test):
        preds = self.model.predict(X_test)
        if self.model_type == 'classification':
            return {
                'accuracy': accuracy_score(y_test, preds),
                'precision': precision_score(y_test, preds, zero_division=0),
                'recall': recall_score(y_test, preds, zero_division=0),
                'f1': f1_score(y_test, preds, zero_division=0),
            }
        from sklearn.metrics import mean_squared_error, r2_score
        return {'rmse': np.sqrt(mean_squared_error(y_test, preds)),
                'r2': r2_score(y_test, preds)}

    def get_feature_importance(self):
        if not self.is_trained:
            return None
        importance = self.model.feature_importances_
        return pd.DataFrame({
            'feature': self.feature_names,
            'importance': importance
        }).sort_values('importance', ascending=False)
