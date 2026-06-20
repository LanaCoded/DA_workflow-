"""
AutoML Time-Series Forecasting Module
ARIMA, SARIMA, Exponential Smoothing, Prophet, ML-based and DL-based forecasters.
All forecasters share a common interface: fit(y, X=None) / predict(steps, X=None)
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional, Tuple
import warnings
import logging

from automl_core import logger

warnings.filterwarnings('ignore')

# ─── Optional library guards ────────────────────────────────────────────────
try:
    from statsmodels.tsa.arima.model import ARIMA
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    HAS_STATSMODELS = True
except ImportError:
    HAS_STATSMODELS = False

try:
    from prophet import Prophet
    HAS_PROPHET = True
except ImportError:
    try:
        from fbprophet import Prophet
        HAS_PROPHET = True
    except ImportError:
        HAS_PROPHET = False

try:
    import xgboost as xgb
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False

try:
    import lightgbm as lgb
    HAS_LIGHTGBM = True
except ImportError:
    HAS_LIGHTGBM = False

try:
    import catboost as cb
    HAS_CATBOOST = True
except ImportError:
    HAS_CATBOOST = False

try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


# ==================== BASE FORECASTER ====================

class BaseForecaster:
    """Base interface for all time-series forecasters."""

    def __init__(self, name: str):
        self.name = name
        self.is_fitted = False
        self.logger = logger

    def fit(self, y: np.ndarray, X: Optional[np.ndarray] = None,
            dates: Optional[pd.DatetimeIndex] = None) -> 'BaseForecaster':
        raise NotImplementedError

    def predict(self, steps: int, X: Optional[np.ndarray] = None) -> np.ndarray:
        raise NotImplementedError

    def fit_predict(self, y: np.ndarray, steps: int,
                    X: Optional[np.ndarray] = None) -> np.ndarray:
        """Convenience method: fit then predict."""
        self.fit(y, X)
        return self.predict(steps, X)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name}, fitted={self.is_fitted})"


# ==================== STATISTICAL FORECASTERS ====================

class ARIMAForecaster(BaseForecaster):
    """ARIMA forecaster via statsmodels."""

    def __init__(self, order: Tuple[int, int, int] = (1, 1, 1)):
        super().__init__('arima')
        self.order = order
        self._model_fit = None

    def fit(self, y: np.ndarray, X: Optional[np.ndarray] = None,
            dates: Optional[pd.DatetimeIndex] = None) -> 'ARIMAForecaster':
        if not HAS_STATSMODELS:
            raise ImportError("statsmodels not installed. Run: pip install statsmodels")
        self._model_fit = ARIMA(y, order=self.order, exog=X).fit()
        self.is_fitted = True
        return self

    def predict(self, steps: int, X: Optional[np.ndarray] = None) -> np.ndarray:
        if not self.is_fitted:
            raise ValueError("Call fit() first")
        forecast = self._model_fit.forecast(steps=steps, exog=X)
        return np.array(forecast)


class SARIMAForecaster(BaseForecaster):
    """SARIMA forecaster via statsmodels."""

    def __init__(self, order: Tuple[int, int, int] = (1, 1, 1),
                 seasonal_order: Tuple[int, int, int, int] = (1, 1, 1, 12)):
        super().__init__('sarima')
        self.order = order
        self.seasonal_order = seasonal_order
        self._model_fit = None

    def fit(self, y: np.ndarray, X: Optional[np.ndarray] = None,
            dates: Optional[pd.DatetimeIndex] = None) -> 'SARIMAForecaster':
        if not HAS_STATSMODELS:
            raise ImportError("statsmodels not installed")
        self._model_fit = SARIMAX(y, order=self.order, seasonal_order=self.seasonal_order,
                                  exog=X, enforce_stationarity=False).fit(disp=False)
        self.is_fitted = True
        return self

    def predict(self, steps: int, X: Optional[np.ndarray] = None) -> np.ndarray:
        if not self.is_fitted:
            raise ValueError("Call fit() first")
        forecast = self._model_fit.forecast(steps=steps, exog=X)
        return np.array(forecast)


class ExponentialSmoothingForecaster(BaseForecaster):
    """Holt-Winters Exponential Smoothing forecaster."""

    def __init__(self, trend: Optional[str] = 'add', seasonal: Optional[str] = 'add',
                 seasonal_periods: int = 12):
        super().__init__('exponential_smoothing')
        self.trend = trend
        self.seasonal = seasonal
        self.seasonal_periods = seasonal_periods
        self._model_fit = None

    def fit(self, y: np.ndarray, X: Optional[np.ndarray] = None,
            dates: Optional[pd.DatetimeIndex] = None) -> 'ExponentialSmoothingForecaster':
        if not HAS_STATSMODELS:
            raise ImportError("statsmodels not installed")
        try:
            self._model_fit = ExponentialSmoothing(
                y, trend=self.trend, seasonal=self.seasonal,
                seasonal_periods=self.seasonal_periods
            ).fit(optimized=True)
        except Exception:
            # Fallback: no seasonality
            self._model_fit = ExponentialSmoothing(y, trend=self.trend).fit(optimized=True)
        self.is_fitted = True
        return self

    def predict(self, steps: int, X: Optional[np.ndarray] = None) -> np.ndarray:
        if not self.is_fitted:
            raise ValueError("Call fit() first")
        return np.array(self._model_fit.forecast(steps))


class ProphetForecaster(BaseForecaster):
    """Facebook Prophet forecaster."""

    def __init__(self, yearly_seasonality: bool = True, weekly_seasonality: bool = True,
                 daily_seasonality: bool = False, interval_width: float = 0.95):
        super().__init__('prophet')
        self.yearly_seasonality = yearly_seasonality
        self.weekly_seasonality = weekly_seasonality
        self.daily_seasonality = daily_seasonality
        self.interval_width = interval_width
        self._model = None
        self._last_date = None
        self._freq = 'D'

    def fit(self, y: np.ndarray, X: Optional[np.ndarray] = None,
            dates: Optional[pd.DatetimeIndex] = None) -> 'ProphetForecaster':
        if not HAS_PROPHET:
            raise ImportError("prophet not installed. Run: pip install prophet")

        if dates is None:
            dates = pd.date_range(start='2020-01-01', periods=len(y), freq='D')

        df = pd.DataFrame({'ds': dates, 'y': y})
        self._model = Prophet(
            yearly_seasonality=self.yearly_seasonality,
            weekly_seasonality=self.weekly_seasonality,
            daily_seasonality=self.daily_seasonality,
            interval_width=self.interval_width
        )
        self._model.fit(df)
        self._last_date = dates[-1]
        self._freq = pd.infer_freq(dates) or 'D'
        self.is_fitted = True
        return self

    def predict(self, steps: int, X: Optional[np.ndarray] = None) -> np.ndarray:
        if not self.is_fitted:
            raise ValueError("Call fit() first")
        future = self._model.make_future_dataframe(periods=steps, freq=self._freq)
        forecast = self._model.predict(future)
        return forecast['yhat'].values[-steps:]


# ==================== ML FORECASTERS (Lag-Feature Based) ====================

def create_lag_features(y: np.ndarray, lags: int = 12,
                        X: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Create lag features from a univariate time series."""
    rows, targets = [], []
    for i in range(lags, len(y)):
        lag_feats = y[i - lags:i]
        if X is not None:
            row = np.concatenate([lag_feats, X[i]])
        else:
            row = lag_feats
        rows.append(row)
        targets.append(y[i])
    return np.array(rows), np.array(targets)


class MLForecaster(BaseForecaster):
    """Gradient-boosting-based time-series forecaster using lag features."""

    def __init__(self, model_name: str = 'xgboost', lags: int = 12, **model_kwargs):
        super().__init__(f'ml_{model_name}')
        self.model_name = model_name
        self.lags = lags
        self.model_kwargs = model_kwargs
        self._model = None
        self._history: Optional[np.ndarray] = None

    def _build_model(self):
        if self.model_name == 'xgboost' and HAS_XGBOOST:
            return xgb.XGBRegressor(n_estimators=100, verbosity=0, **self.model_kwargs)
        elif self.model_name == 'lightgbm' and HAS_LIGHTGBM:
            return lgb.LGBMRegressor(n_estimators=100, verbose=-1, **self.model_kwargs)
        elif self.model_name == 'catboost' and HAS_CATBOOST:
            return cb.CatBoostRegressor(iterations=100, verbose=0, **self.model_kwargs)
        else:
            from sklearn.ensemble import GradientBoostingRegressor
            return GradientBoostingRegressor(n_estimators=100)

    def fit(self, y: np.ndarray, X: Optional[np.ndarray] = None,
            dates: Optional[pd.DatetimeIndex] = None) -> 'MLForecaster':
        self._history = y.copy()
        X_lag, y_lag = create_lag_features(y, self.lags, X)
        self._model = self._build_model()
        self._model.fit(X_lag, y_lag)
        self.is_fitted = True
        return self

    def predict(self, steps: int, X: Optional[np.ndarray] = None) -> np.ndarray:
        if not self.is_fitted:
            raise ValueError("Call fit() first")
        history = list(self._history)
        preds = []
        for i in range(steps):
            lag_feats = np.array(history[-self.lags:])
            if X is not None and i < len(X):
                row = np.concatenate([lag_feats, X[i]])
            else:
                row = lag_feats
            pred = float(self._model.predict(row.reshape(1, -1))[0])
            preds.append(pred)
            history.append(pred)
        return np.array(preds)


# ==================== DL FORECASTERS ====================

class LSTMForecaster(BaseForecaster):
    """LSTM-based multi-step time-series forecaster."""

    def __init__(self, lags: int = 24, hidden_dim: int = 64, n_layers: int = 2,
                 epochs: int = 50, batch_size: int = 32, lr: float = 1e-3):
        super().__init__('lstm_forecaster')
        if not HAS_TORCH:
            raise ImportError("PyTorch not installed")
        self.lags = lags
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self._model = None
        self._history: Optional[np.ndarray] = None
        self._scaler_mean: float = 0.0
        self._scaler_std: float = 1.0

    def _normalize(self, y: np.ndarray) -> np.ndarray:
        self._scaler_mean = float(y.mean())
        self._scaler_std = float(y.std()) or 1.0
        return (y - self._scaler_mean) / self._scaler_std

    def _denormalize(self, y: np.ndarray) -> np.ndarray:
        return y * self._scaler_std + self._scaler_mean

    def fit(self, y: np.ndarray, X: Optional[np.ndarray] = None,
            dates: Optional[pd.DatetimeIndex] = None) -> 'LSTMForecaster':
        import torch, torch.nn as nn
        y_norm = self._normalize(y)
        self._history = y_norm.copy()

        # Create lag sequences
        seqs, targets = [], []
        for i in range(self.lags, len(y_norm)):
            seqs.append(y_norm[i - self.lags:i])
            targets.append(y_norm[i])

        X_t = torch.FloatTensor(np.array(seqs)).unsqueeze(-1)  # (N, T, 1)
        y_t = torch.FloatTensor(np.array(targets))

        class LSTMModel(nn.Module):
            def __init__(self, hidden, layers):
                super().__init__()
                self.lstm = nn.LSTM(1, hidden, layers, batch_first=True,
                                    dropout=0.2 if layers > 1 else 0)
                self.fc = nn.Linear(hidden, 1)

            def forward(self, x):
                _, (h, _) = self.lstm(x)
                return self.fc(h[-1]).squeeze(-1)

        self._model = LSTMModel(self.hidden_dim, self.n_layers)
        opt = torch.optim.Adam(self._model.parameters(), lr=self.lr)
        criterion = nn.MSELoss()

        dataset = torch.utils.data.TensorDataset(X_t, y_t)
        loader = torch.utils.data.DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        self._model.train()
        for epoch in range(self.epochs):
            epoch_loss = 0.0
            for xb, yb in loader:
                opt.zero_grad()
                pred = self._model(xb)
                loss = criterion(pred, yb)
                loss.backward()
                opt.step()
                epoch_loss += loss.item()
            if (epoch + 1) % 10 == 0:
                self.logger.info(f"  [LSTM Forecaster] Epoch {epoch+1}/{self.epochs} | Loss: {epoch_loss/len(loader):.6f}")

        self._model.eval()
        self.is_fitted = True
        return self

    def predict(self, steps: int, X: Optional[np.ndarray] = None) -> np.ndarray:
        if not self.is_fitted:
            raise ValueError("Call fit() first")
        import torch
        history = list(self._history)
        preds = []
        self._model.eval()
        with torch.no_grad():
            for _ in range(steps):
                seq = torch.FloatTensor(history[-self.lags:]).unsqueeze(0).unsqueeze(-1)
                pred = float(self._model(seq).item())
                preds.append(pred)
                history.append(pred)
        return self._denormalize(np.array(preds))


class BiLSTMForecaster(LSTMForecaster):
    """Bidirectional LSTM forecaster."""
    def __init__(self, lags: int = 24, hidden_dim: int = 64, n_layers: int = 2,
                 epochs: int = 50, batch_size: int = 32, lr: float = 1e-3):
        super().__init__(lags, hidden_dim, n_layers, epochs, batch_size, lr)
        self.name = 'bilstm_forecaster'

    def fit(self, y: np.ndarray, X: Optional[np.ndarray] = None,
            dates: Optional[pd.DatetimeIndex] = None) -> 'BiLSTMForecaster':
        import torch, torch.nn as nn
        y_norm = self._normalize(y)
        self._history = y_norm.copy()

        seqs, targets = [], []
        for i in range(self.lags, len(y_norm)):
            seqs.append(y_norm[i - self.lags:i])
            targets.append(y_norm[i])

        X_t = torch.FloatTensor(np.array(seqs)).unsqueeze(-1)
        y_t = torch.FloatTensor(np.array(targets))

        class BiLSTMModel(nn.Module):
            def __init__(self, hidden, layers):
                super().__init__()
                self.lstm = nn.LSTM(1, hidden, layers, batch_first=True, bidirectional=True,
                                    dropout=0.2 if layers > 1 else 0)
                self.fc = nn.Linear(hidden * 2, 1)

            def forward(self, x):
                out, _ = self.lstm(x)
                return self.fc(out[:, -1, :]).squeeze(-1)

        self._model = BiLSTMModel(self.hidden_dim, self.n_layers)
        opt = torch.optim.Adam(self._model.parameters(), lr=self.lr)
        criterion = nn.MSELoss()
        dataset = torch.utils.data.TensorDataset(X_t, y_t)
        loader = torch.utils.data.DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        self._model.train()
        for epoch in range(self.epochs):
            for xb, yb in loader:
                opt.zero_grad()
                loss = criterion(self._model(xb), yb)
                loss.backward()
                opt.step()
        self._model.eval()
        self.is_fitted = True
        return self


class GRUForecaster(LSTMForecaster):
    """GRU-based forecaster (reuses LSTMForecaster with GRU cell)."""

    def __init__(self, lags: int = 24, hidden_dim: int = 64, n_layers: int = 2,
                 epochs: int = 50, batch_size: int = 32, lr: float = 1e-3):
        super().__init__(lags, hidden_dim, n_layers, epochs, batch_size, lr)
        self.name = 'gru_forecaster'

    def fit(self, y: np.ndarray, X: Optional[np.ndarray] = None,
            dates: Optional[pd.DatetimeIndex] = None) -> 'GRUForecaster':
        import torch, torch.nn as nn
        y_norm = self._normalize(y)
        self._history = y_norm.copy()

        seqs, targets = [], []
        for i in range(self.lags, len(y_norm)):
            seqs.append(y_norm[i - self.lags:i])
            targets.append(y_norm[i])

        X_t = torch.FloatTensor(np.array(seqs)).unsqueeze(-1)
        y_t = torch.FloatTensor(np.array(targets))

        class GRUModel(nn.Module):
            def __init__(self, hidden, layers):
                super().__init__()
                self.gru = nn.GRU(1, hidden, layers, batch_first=True,
                                  dropout=0.2 if layers > 1 else 0)
                self.fc = nn.Linear(hidden, 1)

            def forward(self, x):
                _, h = self.gru(x)
                return self.fc(h[-1]).squeeze(-1)

        self._model = GRUModel(self.hidden_dim, self.n_layers)
        opt = torch.optim.Adam(self._model.parameters(), lr=self.lr)
        criterion = nn.MSELoss()
        dataset = torch.utils.data.TensorDataset(X_t, y_t)
        loader = torch.utils.data.DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        self._model.train()
        for epoch in range(self.epochs):
            for xb, yb in loader:
                opt.zero_grad()
                loss = criterion(self._model(xb), yb)
                loss.backward()
                opt.step()
        self._model.eval()
        self.is_fitted = True
        return self


class TransformerForecaster(LSTMForecaster):
    """Transformer-based time-series forecaster."""

    def __init__(self, lags: int = 24, d_model: int = 64, n_heads: int = 4,
                 n_layers: int = 2, epochs: int = 50, batch_size: int = 32, lr: float = 1e-3):
        super().__init__(lags, d_model, n_layers, epochs, batch_size, lr)
        self.name = 'transformer_forecaster'
        self.d_model = d_model
        self.n_heads = n_heads

    def fit(self, y: np.ndarray, X: Optional[np.ndarray] = None,
            dates: Optional[pd.DatetimeIndex] = None) -> 'TransformerForecaster':
        import torch, torch.nn as nn
        y_norm = self._normalize(y)
        self._history = y_norm.copy()

        seqs, targets = [], []
        for i in range(self.lags, len(y_norm)):
            seqs.append(y_norm[i - self.lags:i])
            targets.append(y_norm[i])

        X_t = torch.FloatTensor(np.array(seqs)).unsqueeze(-1)  # (N, T, 1)
        y_t = torch.FloatTensor(np.array(targets))

        class TransModel(nn.Module):
            def __init__(self, d_model, n_heads, n_layers, lags):
                super().__init__()
                self.proj = nn.Linear(1, d_model)
                encoder_layer = nn.TransformerEncoderLayer(
                    d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 4,
                    dropout=0.1, batch_first=True
                )
                self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
                self.fc = nn.Linear(d_model, 1)

            def forward(self, x):
                x = self.proj(x)
                x = self.encoder(x)
                return self.fc(x[:, -1, :]).squeeze(-1)

        self._model = TransModel(self.d_model, self.n_heads, self.n_layers, self.lags)
        opt = torch.optim.Adam(self._model.parameters(), lr=self.lr)
        criterion = nn.MSELoss()
        dataset = torch.utils.data.TensorDataset(X_t, y_t)
        loader = torch.utils.data.DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        self._model.train()
        for epoch in range(self.epochs):
            for xb, yb in loader:
                opt.zero_grad()
                loss = criterion(self._model(xb), yb)
                loss.backward()
                opt.step()
        self._model.eval()
        self.is_fitted = True
        return self


# ==================== FACTORY ====================

class TimeSeriesModelFactory:
    """Registry of all available time-series forecasters."""

    @staticmethod
    def get_statistical_models() -> Dict[str, BaseForecaster]:
        """Get statistical forecasters."""
        models: Dict[str, BaseForecaster] = {}
        if HAS_STATSMODELS:
            models['arima'] = ARIMAForecaster(order=(1, 1, 1))
            models['sarima'] = SARIMAForecaster(order=(1, 1, 1), seasonal_order=(1, 1, 1, 12))
            models['exponential_smoothing'] = ExponentialSmoothingForecaster()
        if HAS_PROPHET:
            models['prophet'] = ProphetForecaster()
        return models

    @staticmethod
    def get_ml_models() -> Dict[str, BaseForecaster]:
        """Get ML-based forecasters."""
        models: Dict[str, BaseForecaster] = {}
        if HAS_XGBOOST:
            models['xgboost_forecaster'] = MLForecaster('xgboost', lags=24)
        if HAS_LIGHTGBM:
            models['lightgbm_forecaster'] = MLForecaster('lightgbm', lags=24)
        if HAS_CATBOOST:
            models['catboost_forecaster'] = MLForecaster('catboost', lags=24)
        # Sklearn fallback
        models['gb_forecaster'] = MLForecaster('gradient_boosting', lags=24)
        return models

    @staticmethod
    def get_dl_models() -> Dict[str, BaseForecaster]:
        """Get deep learning forecasters."""
        models: Dict[str, BaseForecaster] = {}
        if HAS_TORCH:
            models['lstm_forecaster'] = LSTMForecaster(lags=24, epochs=30)
            models['bilstm_forecaster'] = BiLSTMForecaster(lags=24, epochs=30)
            models['gru_forecaster'] = GRUForecaster(lags=24, epochs=30)
            models['transformer_forecaster'] = TransformerForecaster(lags=24, epochs=30)
        return models

    @staticmethod
    def get_all_models() -> Dict[str, BaseForecaster]:
        """Get all available forecasters."""
        models: Dict[str, BaseForecaster] = {}
        models.update(TimeSeriesModelFactory.get_statistical_models())
        models.update(TimeSeriesModelFactory.get_ml_models())
        models.update(TimeSeriesModelFactory.get_dl_models())
        return models

    @staticmethod
    def get_available_summary() -> Dict[str, List[str]]:
        return {
            'statistical': list(TimeSeriesModelFactory.get_statistical_models().keys()),
            'ml': list(TimeSeriesModelFactory.get_ml_models().keys()),
            'dl': list(TimeSeriesModelFactory.get_dl_models().keys()),
        }
