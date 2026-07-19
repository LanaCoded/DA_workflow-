import pytest
from automl.models.ml import ClassificationModelFactory, RegressionModelFactory
from automl.core import TaskType

def test_ml_factory_classification():
    # Test instantiating a classification model
    models = ClassificationModelFactory.get_all_models()
    assert 'random_forest' in models
    model = models['random_forest']
    assert type(model).__name__ == 'RandomForestClassifier'

def test_ml_factory_regression():
    # Test instantiating a regression model
    models = RegressionModelFactory.get_all_models()
    assert 'xgboost' in models or 'random_forest' in models
    if 'xgboost' in models:
        assert type(models['xgboost']).__name__ == 'XGBRegressor'
    elif 'random_forest' in models:
        assert type(models['random_forest']).__name__ == 'RandomForestRegressor'
