"""
tests/test_inspector.py — Model Inspector Unit Tests
"""

import sys
import os
import shutil
import pytest
import numpy as np
from pathlib import Path
from sklearn.linear_model import LogisticRegression, LinearRegression
from automl_inspector import ModelInspector, SOTABenchmarkLookup, Severity


@pytest.fixture
def tmp_eval_dir():
    dir_path = Path("./automl_outputs/test_eval_inspect")
    if dir_path.exists():
        shutil.rmtree(dir_path)
    yield str(dir_path)
    if dir_path.exists():
        shutil.rmtree(dir_path)


def test_sota_benchmark_lookup():
    lookup = SOTABenchmarkLookup()
    # Test built-in/yaml loaded value
    achievable, top, direction = lookup.get_threshold("binary_classification", "roc_auc")
    assert achievable == 0.85
    assert top == 0.98
    assert direction == "maximize"


def test_sota_benchmark_overrides():
    # User override
    lookup = SOTABenchmarkLookup(user_thresholds={"roc_auc": 0.95})
    achievable, top, direction = lookup.get_threshold("binary_classification", "roc_auc")
    assert achievable == 0.95
    assert top is None


def test_inspector_checks_overfitting(tmp_eval_dir):
    inspector = ModelInspector(output_dir=tmp_eval_dir)

    model = LogisticRegression()
    X = np.random.randn(10, 4)
    y = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1])
    model.fit(X, y)

    metrics = {"accuracy": 0.70}
    # Artificially high training performance to trigger overfitting warning
    train_metrics = {"accuracy": 0.95}

    report = inspector.inspect(
        model=model,
        task_type="binary_classification",
        model_name="LogReg",
        metrics=metrics,
        X_train=X, y_train=y,
        X_test=X, y_test=y,
        train_metrics=train_metrics
    )

    assert report.overall_severity in (Severity.WARNING, Severity.CRITICAL)
    findings_names = [f.check_name for f in report.findings]
    assert "overfitting" in findings_names


def test_inspector_saves_reports(tmp_eval_dir):
    inspector = ModelInspector(output_dir=tmp_eval_dir)
    model = LinearRegression()
    X = np.random.randn(10, 4)
    y = np.random.randn(10)
    model.fit(X, y)

    metrics = {"r2": 0.85}
    report = inspector.inspect(
        model=model,
        task_type="regression",
        model_name="LinReg",
        metrics=metrics,
        X_train=X, y_train=y,
        X_test=X, y_test=y
    )

    paths = inspector.save_report(report)
    assert "markdown" in paths
    assert "json" in paths
    assert Path(paths["markdown"]).exists()
    assert Path(paths["json"]).exists()
