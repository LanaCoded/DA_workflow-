"""
AutoML Core Infrastructure - Base Classes, Types, and Utilities
Production-grade AutoML platform foundation
Extended with NLP, Computer Vision, TimeSeries, Multilabel support
"""

import os
import json
import pickle
import logging
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import TypedDict, List, Dict, Any, Optional, Annotated, Tuple, Union, Callable
from datetime import datetime
import operator
from enum import Enum
import warnings

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, KFold, TimeSeriesSplit
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder, OneHotEncoder, PolynomialFeatures
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, classification_report, matthews_corrcoef, cohen_kappa_score,
    hamming_loss, average_precision_score, silhouette_score,
    davies_bouldin_score, calinski_harabasz_score
)

warnings.filterwarnings('ignore')

# ==================== ENUMS & CONSTANTS ====================

class TaskType(str, Enum):
    """Machine learning task types."""
    REGRESSION = "regression"
    BINARY_CLASSIFICATION = "binary_classification"
    MULTICLASS_CLASSIFICATION = "multiclass_classification"
    MULTILABEL_CLASSIFICATION = "multilabel_classification"
    CLUSTERING = "clustering"
    DIMENSIONALITY_REDUCTION = "dimensionality_reduction"
    TIMESERIES_FORECASTING = "timeseries_forecasting"
    ANOMALY_DETECTION = "anomaly_detection"
    NLP = "nlp"
    COMPUTER_VISION = "computer_vision"
    TABULAR_DL = "tabular_dl"


class DatasetComplexity(str, Enum):
    """Dataset complexity levels for model selection."""
    SIMPLE = "simple"        # Small, low-dimensional
    MODERATE = "moderate"    # Medium size, moderate features
    COMPLEX = "complex"      # Large, high-dimensional
    VERY_COMPLEX = "very_complex"  # Very large, many features


class DataType(str, Enum):
    """Data type classifications."""
    TABULAR = "tabular"
    TIMESERIES = "timeseries"
    TEXT = "text"
    IMAGE = "image"
    SEQUENTIAL = "sequential"
    MULTIMODAL = "multimodal"


class ModelCategory(str, Enum):
    """Model category for routing."""
    LINEAR = "linear"
    ENSEMBLE = "ensemble"
    DEEP_LEARNING = "deep_learning"
    NLP = "nlp"
    COMPUTER_VISION = "computer_vision"
    STATISTICAL = "statistical"
    UNSUPERVISED = "unsupervised"


# ==================== DATA CLASSES ====================

@dataclass
class DatasetProfile:
    """Comprehensive dataset characteristics for intelligent routing."""
    n_samples: int
    n_features: int
    n_missing: int
    missing_percentage: float
    n_numeric: int
    n_categorical: int
    n_datetime: int
    n_text: int
    class_imbalance_ratio: Optional[float] = None
    is_multiclass: bool = False
    is_multilabel: bool = False
    has_temporal_features: bool = False
    target_type: Optional[str] = None
    complexity: DatasetComplexity = DatasetComplexity.SIMPLE
    detected_data_type: DataType = DataType.TABULAR
    n_classes: int = 2
    avg_text_length: float = 0.0

    @property
    def is_small_simple(self) -> bool:
        """Check if dataset is small and simple."""
        return self.n_samples < 10000 and self.n_features < 50 and self.missing_percentage < 10

    @property
    def is_large_complex(self) -> bool:
        """Check if dataset is large and complex."""
        return self.n_samples >= 10000 and self.n_features >= 50

    @property
    def is_text_data(self) -> bool:
        """Check if dataset contains significant text."""
        return self.n_text > 0 or self.detected_data_type == DataType.TEXT

    @property
    def is_temporal_data(self) -> bool:
        """Check if dataset contains temporal features."""
        return self.has_temporal_features or self.detected_data_type == DataType.TIMESERIES


@dataclass
class ModelConfig:
    """Configuration for any ML/DL model."""
    model_type: str
    task_type: TaskType
    hyperparameters: Dict[str, Any] = field(default_factory=dict)
    random_state: int = 42
    n_jobs: int = -1
    verbose: int = 1
    use_gpu: bool = False
    batch_size: int = 32
    epochs: int = 100
    learning_rate: float = 0.001
    early_stopping: bool = True
    patience: int = 10
    weight_decay: float = 1e-4
    dropout: float = 0.3
    hidden_dim: int = 256
    n_layers: int = 3


@dataclass
class TrainingMetrics:
    """Training metrics for monitoring."""
    epoch: int = 0
    iteration: int = 0
    train_loss: float = 0.0
    val_loss: float = 0.0
    train_metric: float = 0.0
    val_metric: float = 0.0
    learning_rate: float = 0.0
    gpu_usage: float = 0.0
    vram_usage: float = 0.0
    epoch_time: float = 0.0
    best_loss: float = float('inf')
    best_metric: float = 0.0
    gradient_norm: float = 0.0
    throughput: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return asdict(self)


@dataclass
class ExperimentRecord:
    """Record of an experiment for tracking."""
    experiment_id: str
    timestamp: str
    task_type: TaskType
    model_type: str
    dataset_name: str
    train_size: int
    test_size: int
    n_features: int
    parameters: Dict[str, Any]
    metrics: Dict[str, float]
    training_time: float
    model_path: str
    artifacts: Dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return asdict(self)


# ==================== STATE DEFINITIONS ====================

class AutoMLState(TypedDict):
    """Main AutoML workflow state."""
    task_type: TaskType
    data_type: Optional[DataType]
    dataset_profile: Optional[DatasetProfile]
    df: Optional[Any]                     # pd.DataFrame or path str
    X_train: Optional[np.ndarray]
    X_test: Optional[np.ndarray]
    y_train: Optional[np.ndarray]
    y_test: Optional[np.ndarray]
    target_col: Optional[str]
    feature_cols: Optional[List[str]]
    model: Optional[Any]
    config: Optional[ModelConfig]
    results: Dict[str, Any]
    metrics: Dict[str, float]
    recommendations: List[Any]
    model_name: Optional[str]
    model_path: Optional[str]
    training_time: Optional[float]
    report: Optional[Dict[str, Any]]
    report_path: Optional[str]
    preprocessor: Optional[Any]           # Fitted preprocessing pipeline
    analysis_steps: Annotated[List[str], operator.add]
    warnings_log: Annotated[List[str], operator.add]
    errors_log: Annotated[List[str], operator.add]


# ==================== LOGGING SETUP ====================

def setup_logger(name: str, log_file: Optional[str] = None) -> logging.Logger:
    """Setup logger with file and console handlers."""
    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)

    if logger.handlers:
        return logger  # Already configured

    formatter = logging.Formatter(
        '[%(asctime)s] %(levelname)s - %(name)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # File handler
    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


# ==================== UTILITY FUNCTIONS ====================

def profile_dataset(df: pd.DataFrame, target_col: Optional[str] = None,
                   task_type: Optional[TaskType] = None) -> DatasetProfile:
    """Analyze dataset and create comprehensive profile."""
    n_samples, n_features = df.shape
    n_missing = df.isnull().sum().sum()
    missing_pct = (n_missing / (n_samples * n_features)) * 100 if n_samples > 0 else 0

    numeric_cols = df.select_dtypes(include=[np.number]).columns
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns
    datetime_cols = df.select_dtypes(include=['datetime64']).columns
    text_cols = [col for col in df.select_dtypes(include=['object']).columns
                 if df[col].astype(str).str.len().mean() > 50]

    n_numeric = len(numeric_cols)
    n_categorical = len(categorical_cols)
    n_datetime = len(datetime_cols)
    n_text = len(text_cols)

    avg_text_len = 0.0
    if text_cols:
        avg_text_len = float(df[text_cols[0]].astype(str).str.len().mean())

    # Detect data type
    detected_type = DataType.TABULAR
    if n_datetime > 0:
        detected_type = DataType.TIMESERIES
    elif n_text > 0:
        detected_type = DataType.TEXT

    # Determine complexity
    if n_samples < 10000 and n_features < 50 and missing_pct < 10:
        complexity = DatasetComplexity.SIMPLE
    elif n_samples < 100000 and n_features < 200 and missing_pct < 30:
        complexity = DatasetComplexity.MODERATE
    elif n_samples < 1000000 and n_features < 1000:
        complexity = DatasetComplexity.COMPLEX
    else:
        complexity = DatasetComplexity.VERY_COMPLEX

    # Check target characteristics
    class_imbalance = None
    is_multiclass = False
    is_multilabel = False
    n_classes = 2

    if target_col and target_col in df.columns:
        target = df[target_col]
        unique_vals = target.nunique()
        n_classes = int(unique_vals)

        if task_type == TaskType.BINARY_CLASSIFICATION:
            value_counts = target.value_counts()
            if len(value_counts) == 2:
                class_imbalance = float(value_counts.max() / value_counts.min())
        elif task_type in [TaskType.MULTICLASS_CLASSIFICATION]:
            is_multiclass = unique_vals > 2
            value_counts = target.value_counts()
            if len(value_counts) > 1:
                class_imbalance = float(value_counts.max() / value_counts.min())
        elif task_type == TaskType.MULTILABEL_CLASSIFICATION:
            is_multilabel = True

    return DatasetProfile(
        n_samples=n_samples,
        n_features=n_features,
        n_missing=int(n_missing),
        missing_percentage=float(missing_pct),
        n_numeric=n_numeric,
        n_categorical=n_categorical,
        n_datetime=n_datetime,
        n_text=n_text,
        class_imbalance_ratio=class_imbalance,
        is_multiclass=is_multiclass,
        is_multilabel=is_multilabel,
        has_temporal_features=n_datetime > 0,
        complexity=complexity,
        detected_data_type=detected_type,
        n_classes=n_classes,
        avg_text_length=avg_text_len
    )


def validate_data(df: pd.DataFrame) -> Tuple[bool, List[str]]:
    """Validate dataset and return validation status and issues."""
    issues = []

    if df.empty:
        issues.append("Dataset is empty")

    if df.isnull().all().any():
        null_cols = df.columns[df.isnull().all()].tolist()
        issues.append(f"Columns with all null values: {null_cols}")

    dup_count = df.duplicated().sum()
    if dup_count > 0:
        dup_pct = (dup_count / len(df)) * 100
        issues.append(f"Found {dup_pct:.1f}% duplicate rows")

    return len(issues) == 0, issues


def save_model(model: Any, path: str) -> bool:
    """Save model to disk."""
    try:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'wb') as f:
            pickle.dump(model, f)
        return True
    except Exception as e:
        logging.error(f"Failed to save model: {e}")
        return False


def load_model(path: str) -> Optional[Any]:
    """Load model from disk."""
    try:
        with open(path, 'rb') as f:
            return pickle.load(f)
    except Exception as e:
        logging.error(f"Failed to load model: {e}")
        return None


def save_config(config: ModelConfig, path: str) -> bool:
    """Save model configuration."""
    try:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        config_dict = {
            'model_type': config.model_type,
            'task_type': config.task_type.value,
            'hyperparameters': config.hyperparameters,
            'random_state': config.random_state,
            'n_jobs': config.n_jobs,
            'learning_rate': config.learning_rate,
            'epochs': config.epochs,
            'batch_size': config.batch_size,
            'hidden_dim': config.hidden_dim,
            'dropout': config.dropout,
        }
        with open(path, 'w') as f:
            json.dump(config_dict, f, indent=2)
        return True
    except Exception as e:
        logging.error(f"Failed to save config: {e}")
        return False


# ==================== METRICS ====================

def compute_classification_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                                  y_pred_proba: Optional[np.ndarray] = None,
                                  average: str = 'weighted') -> Dict[str, float]:
    """Compute comprehensive classification metrics."""
    n_classes = len(np.unique(y_true))

    metrics = {
        'accuracy': float(accuracy_score(y_true, y_pred)),
        'precision': float(precision_score(y_true, y_pred, average=average, zero_division=0)),
        'recall': float(recall_score(y_true, y_pred, average=average, zero_division=0)),
        'f1': float(f1_score(y_true, y_pred, average=average, zero_division=0)),
        'kappa': float(cohen_kappa_score(y_true, y_pred)) if n_classes > 1 else 0.0,
        'mcc': float(matthews_corrcoef(y_true, y_pred)) if n_classes > 1 else 0.0,
    }

    # ROC-AUC for binary
    if y_pred_proba is not None and n_classes == 2:
        try:
            proba = y_pred_proba[:, 1] if y_pred_proba.ndim > 1 else y_pred_proba
            metrics['roc_auc'] = float(roc_auc_score(y_true, proba))
            metrics['pr_auc'] = float(average_precision_score(y_true, proba))
        except Exception:
            pass

    # ROC-AUC for multiclass
    if y_pred_proba is not None and n_classes > 2:
        try:
            metrics['roc_auc'] = float(
                roc_auc_score(y_true, y_pred_proba, multi_class='ovr', average=average)
            )
        except Exception:
            pass

    return metrics


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute comprehensive regression metrics."""
    mse = mean_squared_error(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)

    # Adjusted R²
    n = len(y_true)
    p = 1  # placeholder — caller can provide feature count
    adj_r2 = 1 - (1 - r2) * (n - 1) / (n - p - 1) if n > p + 1 else r2

    # MAPE
    mask = y_true != 0
    mape = float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100) if mask.sum() > 0 else 0.0

    return {
        'mse': float(mse),
        'mae': float(mae),
        'rmse': float(rmse),
        'r2': float(r2),
        'adj_r2': float(adj_r2),
        'mape': mape,
    }


def compute_multilabel_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute multilabel classification metrics."""
    return {
        'hamming_loss': float(hamming_loss(y_true, y_pred)),
        'accuracy': float(accuracy_score(y_true, y_pred)),
        'f1_macro': float(f1_score(y_true, y_pred, average='macro', zero_division=0)),
        'f1_micro': float(f1_score(y_true, y_pred, average='micro', zero_division=0)),
        'f1_weighted': float(f1_score(y_true, y_pred, average='weighted', zero_division=0)),
        'precision_macro': float(precision_score(y_true, y_pred, average='macro', zero_division=0)),
        'recall_macro': float(recall_score(y_true, y_pred, average='macro', zero_division=0)),
    }


def compute_clustering_metrics(X: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
    """Compute clustering evaluation metrics."""
    metrics: Dict[str, float] = {}
    n_unique = len(np.unique(labels))

    if n_unique < 2 or n_unique >= len(X):
        metrics['note'] = 'Cannot compute clustering metrics (trivial clustering)'
        return metrics

    try:
        metrics['silhouette_score'] = float(silhouette_score(X, labels, sample_size=min(5000, len(X))))
    except Exception:
        metrics['silhouette_score'] = 0.0

    try:
        metrics['davies_bouldin_score'] = float(davies_bouldin_score(X, labels))
    except Exception:
        metrics['davies_bouldin_score'] = 0.0

    try:
        metrics['calinski_harabasz_score'] = float(calinski_harabasz_score(X, labels))
    except Exception:
        metrics['calinski_harabasz_score'] = 0.0

    return metrics


def compute_timeseries_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute time-series forecasting metrics."""
    mse = mean_squared_error(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mse)

    # MAPE
    mask = y_true != 0
    mape = float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100) if mask.sum() > 0 else 0.0

    # SMAPE
    denom = (np.abs(y_true) + np.abs(y_pred)) / 2
    smape_vals = np.abs(y_true - y_pred) / np.where(denom == 0, 1, denom)
    smape = float(np.mean(smape_vals) * 100)

    return {
        'mse': float(mse),
        'mae': float(mae),
        'rmse': float(rmse),
        'mape': mape,
        'smape': smape,
    }


# ==================== GPU UTILITIES ====================

def get_gpu_info() -> Dict[str, float]:
    """Get GPU utilization and VRAM usage."""
    info = {'gpu_usage': 0.0, 'vram_usage': 0.0, 'vram_used_gb': 0.0, 'vram_total_gb': 0.0}

    try:
        import torch
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            vram_total = props.total_memory / 1e9
            vram_used = torch.cuda.memory_allocated(0) / 1e9
            info['vram_used_gb'] = round(vram_used, 2)
            info['vram_total_gb'] = round(vram_total, 2)
            info['vram_usage'] = round((vram_used / vram_total) * 100, 1) if vram_total > 0 else 0.0
    except Exception:
        pass

    try:
        import psutil
        cpu_pct = psutil.cpu_percent(interval=0.1)
        info['cpu_usage'] = float(cpu_pct)
        ram = psutil.virtual_memory()
        info['ram_usage'] = float(ram.percent)
        info['ram_used_gb'] = round(ram.used / 1e9, 2)
        info['ram_total_gb'] = round(ram.total / 1e9, 2)
    except Exception:
        pass

    return info


# ==================== DATA PREPROCESSING ====================

class RobustLabelEncoder:
    """Categorical encoder that is robust to unseen categories at inference time."""
    def __init__(self):
        self.mapping = {}
        self.unknown_val = 0
        
    def fit(self, series):
        unique_vals = pd.Series(series).dropna().unique()
        self.mapping = {val: idx + 1 for idx, val in enumerate(sorted(unique_vals))}
        self.unknown_val = 0
        return self
        
    def transform(self, series):
        return pd.Series(series).map(self.mapping).fillna(self.unknown_val).astype(np.float32)


class FeatureSelector:
    """Selects the most informative features using variance thresholding and univariate statistics."""
    def __init__(self, task_type: TaskType, percentile: int = 80, variance_threshold: float = 0.0):
        self.task_type = task_type
        self.percentile = percentile
        self.variance_threshold = variance_threshold
        self.var_threshold = None
        self.selector = None
        self.selected_indices = None

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None):
        if X.shape[1] <= 1:
            self.selected_indices = np.arange(X.shape[1])
            return self

        # 1. Apply Variance Threshold
        from sklearn.feature_selection import VarianceThreshold, SelectPercentile, f_regression, f_classif
        try:
            self.var_threshold = VarianceThreshold(threshold=self.variance_threshold)
            self.var_threshold.fit(X)
            X_var = self.var_threshold.transform(X)
        except Exception:
            X_var = X
            self.var_threshold = None

        if X_var.shape[1] == 0:
            X_var = X

        # 2. Apply Univariate Feature Selection (SelectPercentile)
        if y is not None and X_var.shape[1] > 2 and self.percentile < 100:
            score_func = f_classif if self.task_type in [TaskType.BINARY_CLASSIFICATION, TaskType.MULTICLASS_CLASSIFICATION] else f_regression
            try:
                self.selector = SelectPercentile(score_func=score_func, percentile=self.percentile)
                self.selector.fit(X_var, y)
            except Exception:
                self.selector = None
        else:
            self.selector = None

        # Build list of final selected indices
        all_indices = np.arange(X.shape[1])
        if self.var_threshold is not None:
            all_indices = all_indices[self.var_threshold.get_support()]
        if self.selector is not None:
            all_indices = all_indices[self.selector.get_support()]
            
        self.selected_indices = all_indices
        if len(self.selected_indices) == 0:
            self.selected_indices = np.array([0])
            
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.selected_indices is None:
            return X
        return X[:, self.selected_indices]


class DataPreprocessor:
    """Robust preprocessing pipeline for tabular data."""
    def __init__(self, target_col: Optional[str] = None, task_type: Optional[TaskType] = None, select_percentile: int = 100):
        self.target_col = target_col
        self.task_type = task_type
        self.select_percentile = select_percentile
        self.feature_selector = None
        
        self.constant_cols = []
        self.id_cols = []
        self.text_cols = []
        
        # DateTime column info
        self.date_cols = []
        
        # Numeric column info & imputers
        self.numeric_cols = []
        self.numeric_medians = {}
        
        # Categorical column info & encoders
        self.cat_cols = []
        self.cat_modes = {}
        self.cat_encoders = {} # Dict of column_name -> RobustLabelEncoder or OneHotEncoder
        
        # Final scaler
        self.scaler = StandardScaler()
        self.feature_names = []
        self.is_fitted = False
        
        # Target encoder
        self.target_encoder = None
        
    def _parse_dates(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        for col in self.date_cols:
            if col in df.columns:
                try:
                    dt_series = pd.to_datetime(df[col], errors='coerce')
                    # Fill missing dates using mode or a default date
                    mode_val = self.cat_modes.get(col, pd.Timestamp('2020-01-01'))
                    if isinstance(mode_val, str):
                        mode_val = pd.Timestamp(mode_val)
                    dt_series = dt_series.fillna(mode_val)
                    
                    df[f"{col}_year"] = dt_series.dt.year.astype(np.float32)
                    df[f"{col}_month"] = dt_series.dt.month.astype(np.float32)
                    df[f"{col}_day"] = dt_series.dt.day.astype(np.float32)
                    df[f"{col}_dayofweek"] = dt_series.dt.dayofweek.astype(np.float32)
                    df[f"{col}_hour"] = dt_series.dt.hour.astype(np.float32)
                except Exception as e:
                    import logging
                    logging.getLogger('AutoML').warning(f"Failed parsing date column {col}: {e}")
                df = df.drop(columns=[col])
        return df

    def _engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        
        # Automated domain-aware feature engineering for tabular/numeric datasets
        rooms_col = next((c for c in df.columns if 'room' in c.lower() and 'bedroom' not in c.lower() and c != self.target_col), None)
        beds_col = next((c for c in df.columns if 'bedroom' in c.lower() and c != self.target_col), None)
        pop_col = next((c for c in df.columns if ('population' in c.lower() or 'pop' in c.lower()) and c != self.target_col), None)
        hh_col = next((c for c in df.columns if ('household' in c.lower() or 'house_holds' in c.lower()) and c != self.target_col), None)
        
        if rooms_col and hh_col:
            df['rooms_per_household'] = df[rooms_col] / (df[hh_col] + 1e-5)
        if beds_col and rooms_col:
            df['bedrooms_per_room'] = df[beds_col] / (df[rooms_col] + 1e-5)
        if pop_col and hh_col:
            df['population_per_household'] = df[pop_col] / (df[hh_col] + 1e-5)
            
        return df

    def fit(self, df: pd.DataFrame):
        df = df.copy()
        df = self._engineer_features(df)
        
        # Capture raw target values for feature selection before dropping the target column
        y_raw = None
        if self.target_col and self.target_col in df.columns:
            y_raw = df[self.target_col].values
        
        # 1. Target encoding setup
        if self.target_col and self.target_col in df.columns:
            if self.task_type in [TaskType.BINARY_CLASSIFICATION, TaskType.MULTICLASS_CLASSIFICATION]:
                target_series = df[self.target_col].dropna()
                y_arr = np.asarray(target_series)
                if y_arr.dtype == object or str(target_series.dtype) == 'category' or not np.issubdtype(y_arr.dtype, np.integer):
                    self.target_encoder = LabelEncoder()
                    self.target_encoder.fit(y_arr.astype(str))
            df = df.drop(columns=[self.target_col])
            
        # 2. Identify date columns
        for col in df.columns:
            if df[col].dtype == object or str(df[col].dtype) == 'category':
                is_date_col = False
                if any(x in col.lower() for x in ['date', 'time', 'timestamp']):
                    is_date_col = True
                else:
                    sample = df[col].dropna().head(20)
                    if len(sample) > 0:
                        try:
                            pd.to_datetime(sample, errors='raise')
                            is_date_col = True
                        except (ValueError, TypeError):
                            pass
                if is_date_col:
                    self.date_cols.append(col)
                    # Mode of date
                    try:
                        dt_series = pd.to_datetime(df[col], errors='coerce')
                        mode_val = dt_series.mode()
                        self.cat_modes[col] = mode_val.iloc[0] if not mode_val.empty else pd.Timestamp('2020-01-01')
                    except Exception:
                        self.cat_modes[col] = pd.Timestamp('2020-01-01')
                        
        # Parse dates in temp df
        df = self._parse_dates(df)
        
        # 3. Identify constant columns
        for col in df.columns:
            if df[col].nunique() <= 1:
                self.constant_cols.append(col)
        if self.constant_cols:
            df = df.drop(columns=self.constant_cols)
        
        # 4. Identify text columns (mean length > 50) and id columns (cardinality > 50% and mean len < 50)
        for col in df.columns:
            if df[col].dtype == object or str(df[col].dtype) == 'category':
                n_unique = df[col].nunique()
                mean_len = df[col].astype(str).str.len().mean()
                if mean_len > 50:
                    if self.task_type != TaskType.NLP:
                        self.text_cols.append(col)
                elif len(df) > 20 and n_unique > 0.95 * len(df):
                    self.id_cols.append(col)
                    
        drop_cols = [c for c in self.text_cols + self.id_cols if c in df.columns]
        if drop_cols:
            df = df.drop(columns=drop_cols)
        
        # 5. Group columns by numeric vs categorical
        self.numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        self.cat_cols = df.select_dtypes(include=['object', 'category', 'bool']).columns.tolist()
        
        # 6. Fit numerical imputers (medians)
        for col in self.numeric_cols:
            self.numeric_medians[col] = float(df[col].median()) if not df[col].isnull().all() else 0.0
            
        # 7. Fit categorical imputers (modes) and encoders
        for col in self.cat_cols:
            mode_series = df[col].mode()
            self.cat_modes[col] = mode_series.iloc[0] if not mode_series.empty else 'unknown'
            
            # Encoder
            cardinality = df[col].nunique()
            if cardinality <= 10:
                # OneHotEncoder
                encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False, dtype=np.float32)
                encoder.fit(df[[col]].fillna(self.cat_modes[col]).astype(str))
                self.cat_encoders[col] = encoder
            else:
                # Robust Label Encoder
                encoder = RobustLabelEncoder()
                encoder.fit(df[col].fillna(self.cat_modes[col]).astype(str))
                self.cat_encoders[col] = encoder
                
        # 8. Transform to construct feature names and fit scaler
        X_temp = self._transform_features(df)
        self.scaler.fit(X_temp)
        
        # 9. Perform Feature Selection if configured
        if self.select_percentile < 100 and self.task_type in [TaskType.REGRESSION, TaskType.BINARY_CLASSIFICATION, TaskType.MULTICLASS_CLASSIFICATION]:
            y_encoded = None
            if y_raw is not None:
                y_encoded = y_raw
                if self.target_encoder is not None:
                    try:
                        y_encoded = self.target_encoder.transform(y_raw.astype(str))
                    except Exception:
                        pass
            
            X_scaled = self.scaler.transform(X_temp)
            self.feature_selector = FeatureSelector(
                task_type=self.task_type,
                percentile=self.select_percentile,
                variance_threshold=0.01
            )
            self.feature_selector.fit(X_scaled, y_encoded)
            
            # Filter feature names to match selected feature indices
            if self.feature_selector.selected_indices is not None:
                self.feature_names = [self.feature_names[i] for i in self.feature_selector.selected_indices]
                
        self.is_fitted = True
        return self
        
    def _transform_features(self, df: pd.DataFrame) -> np.ndarray:
        parts = []
        feature_names = []
        
        # Process numerical
        if self.numeric_cols:
            num_df = df[self.numeric_cols].copy()
            for col in self.numeric_cols:
                num_df[col] = num_df[col].fillna(self.numeric_medians[col])
            parts.append(num_df.values.astype(np.float32))
            feature_names.extend(self.numeric_cols)
            
        # Process categorical
        for col in self.cat_cols:
            if col in df.columns:
                series_imputed = df[col].fillna(self.cat_modes[col]).astype(str)
                encoder = self.cat_encoders[col]
                if isinstance(encoder, OneHotEncoder):
                    encoded = encoder.transform(series_imputed.to_frame())
                    parts.append(encoded)
                    cats = encoder.categories_[0]
                    feature_names.extend([f"{col}_{cat}" for cat in cats])
                else:
                    # RobustLabelEncoder
                    encoded = np.asarray(encoder.transform(series_imputed)).reshape(-1, 1).astype(np.float32)
                    parts.append(encoded)
                    feature_names.append(col)
                    
        if not parts:
            raise ValueError("No features remaining after preprocessing")
            
        X = np.hstack(parts)
        if not self.is_fitted:
            self.feature_names = feature_names
        return X
        
    def transform(self, df: pd.DataFrame) -> np.ndarray:
        if not self.is_fitted:
            raise ValueError("DataPreprocessor must be fitted before transforming data")
        df = df.copy()
        df = self._engineer_features(df)
        
        # 1. Parse date columns
        df = self._parse_dates(df)
        
        # 2. Drop constant, text, and ID columns
        cols_to_drop = [c for c in self.constant_cols + self.text_cols + self.id_cols if c in df.columns]
        if cols_to_drop:
            df = df.drop(columns=cols_to_drop)
            
        # 3. Transform features
        X = self._transform_features(df)
        
        # 4. Scale
        X = self.scaler.transform(X)
        
        # 5. Apply Feature Selection if fitted
        if self.feature_selector is not None:
            X = self.feature_selector.transform(X)
            
        return X

    def inverse_transform(self, y):
        """Inverse transform target predictions if classification encoder exists."""
        if self.target_encoder is not None:
            y_arr = np.asarray(y)
            return self.target_encoder.inverse_transform(y_arr.astype(int))
        return y


def auto_preprocess(df: pd.DataFrame, target_col: Optional[str] = None,
                    task_type: Optional[TaskType] = None, return_preprocessor: bool = False,
                    select_percentile: int = 100):
    """
    Automatic preprocessing: handle missing values, encode categoricals, scale numerics.

    Returns:
        X, y (or None for unsupervised), feature_names [, preprocessor]
    """
    # Clean target: drop rows where target is NaN
    df_clean = df.copy()
    if target_col and target_col in df_clean.columns:
        df_clean = df_clean.dropna(subset=[target_col])
        
    preprocessor = DataPreprocessor(target_col=target_col, task_type=task_type, select_percentile=select_percentile)
    preprocessor.fit(df_clean)
    
    # Transform features
    X = preprocessor.transform(df_clean)
    
    # Process target
    y = None
    if target_col and target_col in df_clean.columns:
        y = df_clean[target_col].values
        if preprocessor.target_encoder is not None:
            y = preprocessor.target_encoder.transform(y.astype(str))
            
    feature_names = preprocessor.feature_names
    
    # Log information
    logger = logging.getLogger('AutoML')
    logger.info(f"  [PREPROCESS] Fitted preprocessor. Numeric: {len(preprocessor.numeric_cols)}, Categorical: {len(preprocessor.cat_cols)}, Dates parsed: {len(preprocessor.date_cols)}")
    if preprocessor.constant_cols:
        logger.info(f"  [PREPROCESS] Dropped constant columns: {preprocessor.constant_cols}")
    if preprocessor.id_cols:
        logger.info(f"  [PREPROCESS] Dropped identifier columns: {preprocessor.id_cols}")
    if preprocessor.text_cols:
        logger.info(f"  [PREPROCESS] Dropped text columns: {preprocessor.text_cols}")

    if return_preprocessor:
        return X, y, feature_names, preprocessor
    return X, y, feature_names


# ==================== GLOBAL LOGGER ====================

logger = setup_logger('AutoML', log_file='./automl_outputs/automl.log')
