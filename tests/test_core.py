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
    # OneHotEncoder keeps all 3 categories -> 3 job columns + age + salary = 5 features
    assert X.shape[1] == 5
    assert len(feature_names) == 5

def test_data_preprocessor_robustness():
    from automl_core import DataPreprocessor, TaskType
    # Create a complex dummy dataframe with date, constant, high cardinality IDs, text, and categories
    df = pd.DataFrame({
        'order_id': [f'ID-{i}' for i in range(100)], # ID (high cardinality)
        'order_date': ['01-01-2019', '02-01-2019'] * 50, # Datetime strings
        'constant_feat': [42.0] * 100, # Constant feature
        'salary': [50000.0, 60000.0, np.nan, 80000.0, 90000.0] * 20, # Numeric with NaN
        'category_feat': ['A', 'B', 'C', 'A', 'B'] * 20, # Low cardinality category
        'target': [10.5, 15.2, 20.1, 8.5, 12.0] * 20 # Continuous target
    })
    
    preprocessor = DataPreprocessor(target_col='target', task_type=TaskType.REGRESSION)
    preprocessor.fit(df)
    
    # Assert fitted state
    assert 'constant_feat' in preprocessor.constant_cols
    assert 'order_id' in preprocessor.id_cols
    assert 'order_date' in preprocessor.date_cols
    assert 'salary' in preprocessor.numeric_cols
    assert 'category_feat' in preprocessor.cat_cols
    
    # Transform
    X = preprocessor.transform(df)
    
    # Features should include:
    # salary (1)
    # order_date_day, order_date_dayofweek (2) (year, month, hour are constant and dropped)
    # category_feat (OneHotEncoded -> 3 categories -> 3 dummy features)
    # Total features = 1 + 2 + 3 = 6 features
    assert X.shape[1] == 6
    assert not np.isnan(X).any()
    
    # Verify transform on new data works and handles unseen categories without crashing
    new_df = pd.DataFrame({
        'order_id': ['ID-999'],
        'order_date': ['03-01-2019'],
        'constant_feat': [42.0],
        'salary': [np.nan],
        'category_feat': ['NEW_UNSEEN'], # Unseen category!
    })
    X_new = preprocessor.transform(new_df)
    assert X_new.shape[1] == 6
    assert not np.isnan(X_new).any()
