import pytest
import pandas as pd
import numpy as np
from automl_core import TaskType, DataType, DatasetProfile, profile_dataset, auto_preprocess

def test_task_type_enum():
    assert TaskType.BINARY_CLASSIFICATION.value == 'binary_classification'
    assert TaskType.MULTICLASS_CLASSIFICATION.value == 'multiclass_classification'
    assert TaskType.REGRESSION.value == 'regression'

def test_auto_profile():
    # Create a dummy dataframe
    df = pd.DataFrame({
        'age': [25, 30, np.nan, 45, 50],
        'salary': [50000.0, 60000.0, 75000.0, np.nan, 120000.0],
        'job': ['engineer', 'doctor', 'engineer', 'artist', 'doctor'],
        'target': [0, 1, 0, 1, 1]
    })
    
    profile = profile_dataset(df, target_col='target')
    
    assert profile.n_samples == 5
    assert profile.n_features == 4  # Includes target in basic count
    assert profile.n_missing == 2
    assert profile.missing_percentage == 10.0  # 2 missing out of 20 total cells
    assert profile.n_numeric == 3
    assert profile.n_categorical == 1
    assert profile.detected_data_type == DataType.TABULAR

def test_auto_preprocess():
    df = pd.DataFrame({
        'age': [25, 30, np.nan, 45, 50],
        'salary': [50000.0, 60000.0, 75000.0, np.nan, 120000.0],
        'job': ['engineer', 'doctor', 'engineer', 'artist', 'doctor'],
        'target': [0, 1, 0, 1, 1]
    })
    
    # Run auto_preprocess
    X, y, feature_names = auto_preprocess(df, target_col='target', task_type=TaskType.BINARY_CLASSIFICATION)
    
    # Assert X has no missing values
    assert not np.isnan(X).any()
    
    # Assert y is extracted
    assert y is not None
    assert len(y) == 5
    
    # Assert categorical was one-hot encoded (engineer, doctor, artist -> 3 categories)
    # pd.get_dummies with drop_first=True will drop one, leaving 2 job columns + age + salary = 4 features
    assert X.shape[1] == 4
    assert len(feature_names) == 4
