"""
tests/test_export.py — Model Export Engine Unit Tests
"""

import sys
import os
import shutil
import pytest
import numpy as np
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from automl_export import ModelExporter


@pytest.fixture
def tmp_model_dir():
    dir_path = Path("./automl_outputs/test_models")
    if dir_path.exists():
        shutil.rmtree(dir_path)
    yield str(dir_path)
    if dir_path.exists():
        shutil.rmtree(dir_path)


def test_export_joblib_always_works(tmp_model_dir):
    exporter = ModelExporter(output_dir=tmp_model_dir)
    model = LogisticRegression()
    # Create simple binary dataset to fit model
    X = np.random.randn(10, 4)
    y = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1])
    model.fit(X, y)

    paths = exporter.export_all(
        model=model,
        model_name="logreg_test",
        task_type="binary_classification",
        feature_count=4,
        formats=["joblib"]
    )

    assert paths["joblib"] is not None
    assert Path(paths["joblib"]).exists()
    assert paths["onnx"] is None


def test_export_onnx_graceful_fallback(tmp_model_dir):
    exporter = ModelExporter(output_dir=tmp_model_dir)
    model = LogisticRegression()
    X = np.random.randn(10, 4)
    y = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1])
    model.fit(X, y)

    # Regardless of whether ONNX is installed, export_all should not crash
    paths = exporter.export_all(
        model=model,
        model_name="logreg_test_onnx",
        task_type="binary_classification",
        feature_count=4,
        formats=["joblib", "onnx"],
        X_sample=X
    )

    assert paths["joblib"] is not None
    assert Path(paths["joblib"]).exists()
    # If ONNX is installed, paths["onnx"] will be string path, otherwise None
    # Either way, no exception was raised, satisfying graceful fallback
    if paths["onnx"] is not None:
        assert Path(paths["onnx"]).exists()
