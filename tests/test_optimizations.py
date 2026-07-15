import pytest
import os
import shutil
import numpy as np
import pandas as pd
from automl_core import TaskType
from automl_core import FeatureSelector, DataPreprocessor
from automl_hyperparameter import OptunaSearchNode
from automl_orchestrator import AutoMLOrchestrator

def test_feature_selector():
    # Generate high dimensional dataset where last 10 features are pure noise
    rng = np.random.RandomState(42)
    X = rng.randn(100, 20)
    # Add 5 constant columns
    X_const = np.zeros((100, 5))
    X_full = np.hstack([X, X_const])
    
    # Target depends on first 3 features
    y = X[:, 0] * 2 + X[:, 1] - X[:, 2] + rng.randn(100) * 0.1
    
    selector = FeatureSelector(task_type=TaskType.REGRESSION, percentile=50, variance_threshold=0.01)
    selector.fit(X_full, y)
    
    # Check that it filtered out the constant columns and selected some features
    assert len(selector.selected_indices) < 25
    assert selector.var_threshold is not None
    X_transformed = selector.transform(X_full)
    assert X_transformed.shape[1] == len(selector.selected_indices)

def test_preprocessor_percentile_selection():
    # Make dataframe with 35 columns (should trigger dynamic feature selection)
    rng = np.random.RandomState(42)
    X = rng.randn(100, 35)
    df = pd.DataFrame(X, columns=[f"f_{i}" for i in range(35)])
    df['target'] = X[:, 0] * 2 + rng.randn(100) * 0.1
    
    preprocessor = DataPreprocessor(target_col='target', task_type=TaskType.REGRESSION, select_percentile=85)
    preprocessor.fit(df)
    X_trans = preprocessor.transform(df)
    
    # Preprocessor should have applied feature selection (keeping 85% of features)
    assert X_trans.shape[1] < 35
    assert preprocessor.feature_selector is not None

def test_optuna_pruning():
    rng = np.random.RandomState(42)
    X = rng.randn(50, 4)
    y = X[:, 0] * 2.0 + rng.randn(50) * 0.1
    
    # Mocking standard sklearn regressor class
    from sklearn.linear_model import Ridge
    
    node = OptunaSearchNode(n_trials=4, cv=3, scoring='neg_mean_squared_error')
    result = node.optimize(Ridge, 'Ridge Regression', {'random_state': 42}, X, y)
    
    assert result.best_score is not None
    assert result.best_params is not None
    assert result.n_trials == 4

def test_orchestrator_disk_caching():
    # Clean cache if exists
    cache_dir = "./automl_outputs/cache"
    try:
        if os.path.exists(cache_dir):
            shutil.rmtree(cache_dir)
    except PermissionError:
        pass
        
    orchestrator = AutoMLOrchestrator(budget='fast', hpo_method='random', hpo_trials=1, disk_caching=True)
    
    # Create simple synthetic dataset
    from sklearn.datasets import make_classification
    X, y = make_classification(n_samples=50, n_features=4, random_state=42)
    df = pd.DataFrame(X, columns=['f1', 'f2', 'f3', 'f4'])
    df['target'] = y
    
    state = orchestrator.run({
        'df': df, 
        'target_col': 'target', 
        'task_type': TaskType.BINARY_CLASSIFICATION
    }, include_hpo=True, include_benchmark=True)
    
    # Ensure splits are saved as disk path strings pointing to existing .npy files
    assert isinstance(state['X_train'], str)
    assert state['X_train'].endswith('.npy')
    assert os.path.exists(state['X_train'])
    
    # Test memory mapping load works
    X_train_arr = orchestrator._load_data_split(state['X_train'])
    assert isinstance(X_train_arr, np.ndarray)
    assert X_train_arr.shape[0] > 0
    
    # Clean cache
    try:
        if os.path.exists(cache_dir):
            shutil.rmtree(cache_dir)
    except PermissionError:
        pass
