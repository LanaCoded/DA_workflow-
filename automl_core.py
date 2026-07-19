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

def auto_preprocess(df: pd.DataFrame, target_col: Optional[str] = None,
                    task_type: Optional[TaskType] = None) -> Tuple[np.ndarray, Optional[np.ndarray], List[str]]:
    """
    Automatic preprocessing: handle missing values, encode categoricals, scale numerics.

    Returns:
        X, y (or None for unsupervised), feature_names
    """
    df = df.copy()
    steps = []

    # Separate target
    y = None
    if target_col and target_col in df.columns:
        y = df[target_col].values
        df = df.drop(columns=[target_col])

    # Drop datetime columns (keep for timeseries separately)
    datetime_cols = df.select_dtypes(include=['datetime64']).columns.tolist()
    if datetime_cols:
        df = df.drop(columns=datetime_cols)
        steps.append(f"Dropped {len(datetime_cols)} datetime columns")

    # Drop columns that are 100% missing
    all_missing_cols = df.columns[df.isnull().all()].tolist()
    if all_missing_cols:
        df = df.drop(columns=all_missing_cols)
        steps.append(f"Dropped {len(all_missing_cols)} columns with 100% missing values")

    # Update columns lists after drops
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()

    # Drop constant columns (0 variance)
    constant_cols = [col for col in df.columns if df[col].nunique(dropna=False) <= 1]
    if constant_cols:
        df = df.drop(columns=constant_cols)
        numeric_cols = [c for c in numeric_cols if c not in constant_cols]
        cat_cols = [c for c in cat_cols if c not in constant_cols]
        steps.append(f"Dropped {len(constant_cols)} constant columns (zero variance)")

    # Handle missing values safely
    if df.isnull().any().any():
        for col in numeric_cols:
            if df[col].isnull().any():
                med = df[col].median()
                # Fallback to 0 if median is NaN
                df[col] = df[col].fillna(med if not pd.isna(med) else 0)
                
        for col in cat_cols:
            if df[col].isnull().any():
                mod = df[col].mode()
                val = mod.iloc[0] if not mod.empty else 'missing'
                df[col] = df[col].fillna(val)
        steps.append("Imputed missing values safely (median/0 for numeric, mode/'missing' for categorical)")

    # Outlier clipping for numeric columns (1st and 99th percentiles)
    if numeric_cols:
        # Clip values to the 1% and 99% quantiles to handle extreme real-world outliers
        lower_bounds = df[numeric_cols].quantile(0.01)
        upper_bounds = df[numeric_cols].quantile(0.99)
        # Using clip instead of boolean indexing for speed and safety
        df[numeric_cols] = df[numeric_cols].clip(lower=lower_bounds, upper=upper_bounds, axis=1)
        steps.append("Clipped numeric outliers at 1st and 99th percentiles")

    # Encode categorical columns
    if cat_cols:
        for col in cat_cols:
            n_unique = df[col].nunique()
            if n_unique <= 15:
                # One-hot encoding for low cardinality
                df = pd.get_dummies(df, columns=[col], drop_first=True)
            else:
                # Ordinal encoding (factorize) for high cardinality to prevent memory blowup
                df[col] = pd.factorize(df[col].astype(str))[0]
        steps.append(f"Encoded {len(cat_cols)} categorical columns (OHE for <=15 unique, Factorize for >15)")

    feature_names = df.columns.tolist()
    
    # If all features were dropped, create a dummy feature to prevent crashes
    if not feature_names:
        df['dummy_feature'] = 0.0
        feature_names = ['dummy_feature']
        steps.append("Added dummy feature because all real features were dropped")

    X = df.values.astype(np.float32)

    # Encode target if classification
    if y is not None and task_type in [TaskType.BINARY_CLASSIFICATION, TaskType.MULTICLASS_CLASSIFICATION]:
        y_arr = np.asarray(y)
        if y_arr.dtype == object or str(y.dtype) == 'category' or not np.issubdtype(y_arr.dtype, np.integer):
            le = LabelEncoder()
            y = le.fit_transform(y_arr.astype(str))
            steps.append("Encoded target labels")
        else:
            y = y_arr

    for step in steps:
        logging.getLogger('AutoML').info(f"  [PREPROCESS] {step}")

    return X, y, feature_names


# ==================== GLOBAL LOGGER ====================

logger = setup_logger('AutoML', log_file='./automl_outputs/automl.log')
