import pytest
import os
import uuid
from sklearn.linear_model import LogisticRegression
from automl.serving.registry import ModelRegistry

def test_registry_registration(tmp_path):
    registry = ModelRegistry(registry_dir=str(tmp_path))
    
    # Create dummy model
    model = LogisticRegression()
    
    model_id = registry.register_model(
        model_obj=model,
        model_name="test_log_reg",
        task_type="binary_classification",
        framework="sklearn",
        metrics={"accuracy": 0.9},
        features=["f1", "f2"],
        target="target"
    )
    
    assert model_id is not None
    
    # Check if files were created
    model_dir = tmp_path / model_id
    assert model_dir.exists()
    assert (model_dir / "model.pkl").exists()
    assert (tmp_path / "registry_metadata.json").exists()
    
def test_registry_production_setting(tmp_path):
    registry = ModelRegistry(registry_dir=str(tmp_path))
    model = LogisticRegression()
    model_id = registry.register_model(
        model_obj=model,
        model_name="test_log_reg",
        task_type="binary_classification",
        framework="sklearn",
        metrics={"accuracy": 0.9},
        features=["f1"],
        target="target"
    )
    
    registry.set_production_model(model_id)
    
    # Load production model metadata
    meta = registry.get_production_model(task_type="binary_classification")
    assert meta is not None
    assert meta.model_id == model_id
    assert meta.metrics["accuracy"] == 0.9
    
    # Load physical artifacts
    artifacts = registry.load_model_artifacts(model_id)
    assert "model" in artifacts
