"""
tests/test_pytorch_datasets.py — Comprehensive Dataset Registry Tests
======================================================================
Validates the DatasetRegistry across all categories:
    - Registry integrity (counts, metadata, availability flags)
    - Vision dataset loading (MNIST, CIFAR-10, FakeData)
    - Tabular/sklearn dataset loading (iris, breast_cancer, synthetics)
    - Text dataset loading (synthetic sentiment, 20newsgroups)
    - Audio dataset loading (synthetic audio features)
    - Time-series dataset loading (synthetic seasonal)
    - AutoML pipeline integration (end-to-end graph execution on loaded data)
"""

import pytest
import numpy as np
import pandas as pd
import os
import sys

from automl_pytorch_datasets import (
    DatasetRegistry, DatasetCategory, DatasetTaskType,
    DatasetInfo, LoadedDataset, list_all_datasets,
)


# ═══════════════════════════════════════════════════════════════════════════
#  FIXTURES
# ═══════════════════════════════════════════════════════════════════════════

@pytest.fixture(scope="module")
def registry(tmp_path_factory):
    """Create a shared registry instance for all tests in this module."""
    data_root = str(tmp_path_factory.mktemp("datasets"))
    return DatasetRegistry(data_root=data_root)


# ═══════════════════════════════════════════════════════════════════════════
#  1. REGISTRY INTEGRITY TESTS
# ═══════════════════════════════════════════════════════════════════════════

class TestRegistryIntegrity:
    """Verify the registry structure, metadata, and enumeration."""

    def test_registry_has_datasets(self, registry):
        """Registry should contain a significant number of datasets."""
        all_ds = registry.list_datasets()
        assert len(all_ds) >= 30, f"Expected 30+ datasets, got {len(all_ds)}"

    def test_registry_has_all_categories(self, registry):
        """Every DatasetCategory should have at least one registered dataset."""
        summary = registry.get_summary()
        for cat in DatasetCategory:
            assert summary[cat.value]["total"] > 0, \
                f"Category '{cat.value}' has no datasets registered"

    def test_vision_category_count(self, registry):
        """Vision category should have 20+ datasets."""
        vision = registry.list_datasets("vision")
        assert len(vision) >= 20, f"Expected 20+ vision datasets, got {len(vision)}"

    def test_tabular_category_count(self, registry):
        """Tabular category should have 10+ datasets."""
        tabular = registry.list_datasets("tabular")
        assert len(tabular) >= 10, f"Expected 10+ tabular datasets, got {len(tabular)}"

    def test_text_category_count(self, registry):
        """Text category should have at least 2 datasets."""
        text = registry.list_datasets("text")
        assert len(text) >= 2

    def test_audio_category_count(self, registry):
        """Audio category should have at least 1 available dataset."""
        audio = registry.list_available("audio")
        assert len(audio) >= 1  # synthetic_audio is always available

    def test_timeseries_category_count(self, registry):
        """Time-series category should have at least 2 datasets."""
        ts = registry.list_datasets("timeseries")
        assert len(ts) >= 2

    def test_dataset_info_fields(self, registry):
        """Each DatasetInfo should have required metadata."""
        for ds in registry.list_datasets():
            assert isinstance(ds, DatasetInfo)
            assert ds.name, "Dataset name cannot be empty"
            assert isinstance(ds.category, DatasetCategory)
            assert isinstance(ds.task_type, DatasetTaskType)
            assert ds.source_library, "source_library cannot be empty"
            assert ds.source_class, "source_class cannot be empty"

    def test_get_info_by_name(self, registry):
        """Should retrieve dataset info by canonical name."""
        info = registry.get_info("iris")
        assert info is not None
        assert info.name == "iris"
        assert info.n_classes == 3
        assert info.source_library == "sklearn"

    def test_get_info_case_insensitive(self, registry):
        """Name lookup should be case-insensitive."""
        info = registry.get_info("IRIS")
        assert info is not None
        assert info.name == "iris"

    def test_unknown_dataset_raises(self, registry):
        """Loading an unknown dataset should raise ValueError."""
        with pytest.raises(ValueError, match="not found"):
            registry.load("nonexistent_dataset_xyz")

    def test_list_all_datasets_function(self):
        """Module-level list_all_datasets() should return categorized dict."""
        result = list_all_datasets()
        assert isinstance(result, dict)
        assert "vision" in result
        assert "tabular" in result
        assert "iris" in result["tabular"]


# ═══════════════════════════════════════════════════════════════════════════
#  2. TABULAR / SKLEARN DATASET TESTS
# ═══════════════════════════════════════════════════════════════════════════

class TestTabularDatasets:
    """Test loading of sklearn bundled and synthetic datasets."""

    def test_load_iris(self, registry):
        """Iris dataset should load as a clean DataFrame."""
        result = registry.load("iris")
        assert isinstance(result, LoadedDataset)
        assert result.df is not None
        assert "target" in result.df.columns
        assert result.df.shape[0] == 150
        assert result.df.shape[1] == 5  # 4 features + target
        assert result.y_train is not None
        assert len(np.unique(result.y_train)) == 3

    def test_load_breast_cancer(self, registry):
        """Breast cancer dataset should load correctly."""
        result = registry.load("breast_cancer")
        assert result.df is not None
        assert result.df.shape[0] == 569
        assert result.df.shape[1] == 31  # 30 features + target
        assert len(np.unique(result.y_train)) == 2

    def test_load_wine(self, registry):
        """Wine dataset should load correctly."""
        result = registry.load("wine")
        assert result.df is not None
        assert result.df.shape[0] == 178
        assert len(np.unique(result.y_train)) == 3

    def test_load_digits(self, registry):
        """Digits dataset should load correctly."""
        result = registry.load("digits")
        assert result.df is not None
        assert result.df.shape[0] == 1797
        assert len(np.unique(result.y_train)) == 10

    def test_load_diabetes(self, registry):
        """Diabetes regression dataset should load correctly."""
        result = registry.load("diabetes")
        assert result.df is not None
        assert result.df.shape[0] == 442
        assert result.info.task_type == DatasetTaskType.REGRESSION

    def test_load_california_housing(self, registry):
        """California housing should download and load."""
        result = registry.load("california_housing")
        assert result.df is not None
        assert result.df.shape[0] == 20640

    def test_load_iris_with_subset(self, registry):
        """Subsetting should limit sample count."""
        result = registry.load("iris", subset_size=50)
        assert result.X_train.shape[0] == 50

    def test_synthetic_classification(self, registry):
        """Synthetic binary classification should generate clean data."""
        result = registry.load("synthetic_classification", subset_size=500)
        assert result.df is not None
        assert result.df.shape[0] == 500
        assert len(np.unique(result.y_train)) == 2

    def test_synthetic_multiclass(self, registry):
        """Synthetic multiclass should generate 5 classes."""
        result = registry.load("synthetic_multiclass", subset_size=500)
        assert result.df is not None
        assert len(np.unique(result.y_train)) == 5

    def test_synthetic_regression(self, registry):
        """Synthetic regression should generate continuous targets."""
        result = registry.load("synthetic_regression", subset_size=300)
        assert result.df is not None
        assert result.y_train.dtype in [np.float64, np.float32]

    def test_synthetic_blobs(self, registry):
        """Synthetic blobs should generate cluster data."""
        result = registry.load("synthetic_blobs", subset_size=200)
        assert result.df is not None
        assert len(np.unique(result.y_train)) == 4

    def test_synthetic_moons(self, registry):
        """Synthetic moons should create two classes."""
        result = registry.load("synthetic_moons")
        assert result.df is not None
        assert len(np.unique(result.y_train)) == 2

    def test_synthetic_circles(self, registry):
        """Synthetic circles should create two classes."""
        result = registry.load("synthetic_circles")
        assert result.df is not None
        assert len(np.unique(result.y_train)) == 2


# ═══════════════════════════════════════════════════════════════════════════
#  3. VISION DATASET TESTS
# ═══════════════════════════════════════════════════════════════════════════

class TestVisionDatasets:
    """Test loading of torchvision classification datasets."""

    def test_fake_data_loads_instantly(self, registry):
        """FakeData is synthetic and should load without download."""
        result = registry.load("fake_data", subset_size=50)
        assert result.X_train is not None
        assert result.y_train is not None
        assert result.X_train.shape[0] == 50
        assert result.df is not None
        assert "target" in result.df.columns

    def test_fake_data_has_correct_shape(self, registry):
        """FakeData images should be 3-channel tensors."""
        result = registry.load("fake_data", subset_size=10)
        # Images should be (N, C, H, W) after ToTensor
        assert len(result.X_train.shape) == 4
        assert result.X_train.shape[1] == 3  # RGB channels

    def test_vision_registry_metadata_complete(self, registry):
        """All vision datasets should have image_size or description."""
        for ds in registry.list_datasets("vision"):
            assert ds.description, f"{ds.name} missing description"
            assert ds.n_classes is not None or ds.task_type in [
                DatasetTaskType.SEGMENTATION, DatasetTaskType.OBJECT_DETECTION
            ], f"{ds.name} missing n_classes"


# ═══════════════════════════════════════════════════════════════════════════
#  4. TEXT DATASET TESTS
# ═══════════════════════════════════════════════════════════════════════════

class TestTextDatasets:
    """Test loading of text / NLP datasets."""

    def test_synthetic_sentiment(self, registry):
        """Synthetic sentiment should produce text + labels."""
        result = registry.load("synthetic_sentiment", subset_size=100)
        assert result.df is not None
        assert "text" in result.df.columns
        assert "target" in result.df.columns
        assert result.df.shape[0] == 100
        assert len(np.unique(result.df["target"])) == 2

    def test_synthetic_sentiment_text_content(self, registry):
        """Sentiment texts should be non-empty strings."""
        result = registry.load("synthetic_sentiment", subset_size=20)
        texts = result.df["text"].tolist()
        assert all(isinstance(t, str) and len(t) > 0 for t in texts)


# ═══════════════════════════════════════════════════════════════════════════
#  5. AUDIO DATASET TESTS
# ═══════════════════════════════════════════════════════════════════════════

class TestAudioDatasets:
    """Test loading of audio datasets."""

    def test_synthetic_audio_loads(self, registry):
        """Synthetic audio should produce feature arrays + labels."""
        result = registry.load("synthetic_audio", subset_size=100)
        assert result.X_train is not None
        assert result.y_train is not None
        assert result.X_train.shape == (100, 20)
        assert len(np.unique(result.y_train)) == 3

    def test_synthetic_audio_dataframe(self, registry):
        """Synthetic audio should produce a clean DataFrame."""
        result = registry.load("synthetic_audio", subset_size=50)
        assert result.df is not None
        assert "mfcc_0" in result.df.columns
        assert "spectral_centroid" in result.df.columns
        assert "target" in result.df.columns

    def test_unavailable_torchaudio_datasets(self, registry):
        """torchaudio datasets should be marked unavailable if lib missing."""
        import importlib
        has_torchaudio = importlib.util.find_spec("torchaudio") is not None
        speechcmds = registry.get_info("speechcommands")
        assert speechcmds.is_available == has_torchaudio


# ═══════════════════════════════════════════════════════════════════════════
#  6. TIME-SERIES DATASET TESTS
# ═══════════════════════════════════════════════════════════════════════════

class TestTimeseriesDatasets:
    """Test loading of time-series datasets."""

    def test_synthetic_seasonal(self, registry):
        """Synthetic seasonal should produce date-indexed DataFrame."""
        result = registry.load("synthetic_seasonal")
        assert result.df is not None
        assert "date" in result.df.columns
        assert "value" in result.df.columns
        assert result.df.shape[0] == 500

    def test_synthetic_multivariate_ts(self, registry):
        """Multivariate time-series should have multiple channels."""
        result = registry.load("synthetic_multivariate_ts")
        assert result.df is not None
        assert "date" in result.df.columns
        assert "channel_0" in result.df.columns
        assert "channel_4" in result.df.columns
        assert result.df.shape[0] == 1000

    def test_timeseries_subset(self, registry):
        """Subsetting should reduce time-series length."""
        result = registry.load("synthetic_seasonal", subset_size=100)
        assert result.df.shape[0] == 100


# ═══════════════════════════════════════════════════════════════════════════
#  7. AUTOML PIPELINE INTEGRATION TESTS
# ═══════════════════════════════════════════════════════════════════════════

class TestAutoMLIntegration:
    """End-to-end tests: load dataset → run through AutoML orchestrator."""

    def test_iris_through_orchestrator(self, registry):
        """Iris dataset should pass through the full orchestrator graph."""
        from automl_core import TaskType
        from automl_orchestrator import AutoMLOrchestrator

        result = registry.load("iris")
        df = result.df

        orchestrator = AutoMLOrchestrator(budget="fast", hpo_method="random", hpo_trials=2)
        state = orchestrator.run(
            {"df": df, "target_col": "target", "task_type": TaskType.MULTICLASS_CLASSIFICATION},
            include_hpo=False, include_benchmark=True,
        )

        assert state["model"] is not None
        assert "accuracy" in state.get("metrics", {}) or "f1" in state.get("metrics", {})

    def test_breast_cancer_through_orchestrator(self, registry):
        """Breast cancer should produce a trained binary classifier."""
        from automl_core import TaskType
        from automl_orchestrator import AutoMLOrchestrator

        result = registry.load("breast_cancer")
        df = result.df

        orchestrator = AutoMLOrchestrator(budget="fast", hpo_method="random", hpo_trials=2)
        state = orchestrator.run(
            {"df": df, "target_col": "target", "task_type": TaskType.BINARY_CLASSIFICATION},
            include_hpo=True, include_benchmark=True,
        )

        assert state["model"] is not None
        metrics = state.get("metrics", {})
        # Breast cancer with any reasonable model should exceed 0.85 accuracy
        assert metrics.get("accuracy", 0) > 0.85 or metrics.get("roc_auc", 0) > 0.85

    def test_synthetic_regression_through_orchestrator(self, registry):
        """Synthetic regression should produce a trained regressor."""
        from automl_core import TaskType
        from automl_orchestrator import AutoMLOrchestrator

        result = registry.load("synthetic_regression", subset_size=500)
        df = result.df

        orchestrator = AutoMLOrchestrator(budget="fast")
        state = orchestrator.run(
            {"df": df, "target_col": "target", "task_type": TaskType.REGRESSION},
            include_hpo=False, include_benchmark=True,
        )

        assert state["model"] is not None
        assert "r2" in state.get("metrics", {}) or "mse" in state.get("metrics", {})

    def test_synthetic_audio_through_orchestrator(self, registry):
        """Synthetic audio features should train a classifier through the pipeline."""
        from automl_core import TaskType
        from automl_orchestrator import AutoMLOrchestrator

        result = registry.load("synthetic_audio", subset_size=200)
        df = result.df

        orchestrator = AutoMLOrchestrator(budget="fast")
        state = orchestrator.run(
            {"df": df, "target_col": "target", "task_type": TaskType.MULTICLASS_CLASSIFICATION},
            include_hpo=False, include_benchmark=True,
        )

        assert state["model"] is not None
