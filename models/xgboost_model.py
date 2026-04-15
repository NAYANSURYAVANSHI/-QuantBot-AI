"""XGBoost model for signal strength scoring."""

import numpy as np
import pandas as pd
from models.base_model import BaseModel


class XGBoostModel(BaseModel):
    """XGBoost for signal strength scoring."""

    def __init__(self, model_type='classification', n_estimators=200,
                 max_depth=6, learning_rate=0.1, subsample=0.8,
                 colsample_bytree=0.8, random_state=42, **kwargs):
        super().__init__("XGBoost", model_type)
        try:
            from xgboost import XGBClassifier, XGBRegressor
            if model_type == 'classification':
                self.model = XGBClassifier(
                    n_estimators=n_estimators, max_depth=max_depth,
                    learning_rate=learning_rate, subsample=subsample,
                    colsample_bytree=colsample_bytree, random_state=random_state,
                    eval_metric='logloss', use_label_encoder=False,
                    n_jobs=-1, verbosity=0
                )
            else:
                self.model = XGBRegressor(
                    n_estimators=n_estimators, max_depth=max_depth,
                    learning_rate=learning_rate, subsample=subsample,
                    colsample_bytree=colsample_bytree, random_state=random_state,
                    n_jobs=-1, verbosity=0
                )
        except ImportError:
            raise ImportError("xgboost is required. Install with: pip install xgboost")

    def train(self, X_train, y_train, X_val=None, y_val=None):
        self.feature_names = list(X_train.columns) if hasattr(X_train, 'columns') else []

        fit_params = {}
        if X_val is not None and y_val is not None:
            fit_params['eval_set'] = [(X_val, y_val)]
            fit_params['verbose'] = False

        self.model.fit(X_train, y_train, **fit_params)
        self.is_trained = True

        self.metrics['train_accuracy'] = self.model.score(X_train, y_train)
        if X_val is not None and y_val is not None:
            self.metrics['val_accuracy'] = self.model.score(X_val, y_val)
            if self.model_type == 'classification':
                from sklearn.metrics import precision_score, recall_score, f1_score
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
            from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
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

    def get_signal_strength(self, X):
        """Get signal strength scores (probability of positive class)."""
        if self.model_type == 'classification':
            probas = self.model.predict_proba(X)
            return probas[:, 1] if probas.ndim > 1 else probas
        return self.model.predict(X)
