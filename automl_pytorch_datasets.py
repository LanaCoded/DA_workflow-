"""
automl_pytorch_datasets.py — Universal Dataset Registry & Loader
=================================================================
Enterprise-grade registry of ALL available PyTorch (torchvision),
scikit-learn, and synthetic dataset sources.

Categories:
    VISION      — Image classification, detection, segmentation
    TEXT        — NLP / sentiment / text classification
    AUDIO       — Audio / speech datasets
    TABULAR     — Classic ML tabular datasets (sklearn + synthetic)
    TIMESERIES  — Temporal / sequential datasets

Each entry provides:
    - Canonical name (lowercase, underscored)
    - Source library & class/function name
    - Task type mapping to AutoML TaskType
    - Metadata (n_classes, default image_size, description)
    - A load() function returning a standardised output

Usage:
    from automl_pytorch_datasets import DatasetRegistry
    registry = DatasetRegistry()
    registry.list_datasets("vision")
    df, meta = registry.load("cifar10", subset_size=500)
"""

from __future__ import annotations

import logging
import os
import tempfile
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

logger = logging.getLogger("AutoML")

# ── Optional dependency flags ────────────────────────────────────────────────

try:
    import torch
    from torch.utils.data import Dataset
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

try:
    import torchvision
    import torchvision.datasets as tv_datasets
    import torchvision.transforms as transforms
    HAS_TORCHVISION = True
except ImportError:
    HAS_TORCHVISION = False

try:
    import torchaudio
    HAS_TORCHAUDIO = True
except ImportError:
    HAS_TORCHAUDIO = False

try:
    import torchtext
    HAS_TORCHTEXT = True
except ImportError:
    HAS_TORCHTEXT = False

try:
    import sklearn.datasets as sk_datasets
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False


# ── Enums & Data Classes ─────────────────────────────────────────────────────

class DatasetCategory(str, Enum):
    """High-level dataset categories."""
    VISION = "vision"
    TEXT = "text"
    AUDIO = "audio"
    TABULAR = "tabular"
    TIMESERIES = "timeseries"


class DatasetTaskType(str, Enum):
    """Task types that datasets map to."""
    BINARY_CLASSIFICATION = "binary_classification"
    MULTICLASS_CLASSIFICATION = "multiclass_classification"
    REGRESSION = "regression"
    CLUSTERING = "clustering"
    OBJECT_DETECTION = "object_detection"
    SEGMENTATION = "segmentation"
    TEXT_CLASSIFICATION = "text_classification"
    AUDIO_CLASSIFICATION = "audio_classification"
    TIMESERIES_FORECASTING = "timeseries_forecasting"
    IMAGE_GENERATION = "image_generation"
    STEREO_MATCHING = "stereo_matching"
    OPTICAL_FLOW = "optical_flow"


@dataclass
class DatasetInfo:
    """Metadata for a registered dataset."""
    name: str
    category: DatasetCategory
    task_type: DatasetTaskType
    source_library: str                    # 'torchvision', 'sklearn', 'synthetic', etc.
    source_class: str                      # e.g. 'CIFAR10', 'load_iris'
    n_classes: Optional[int] = None
    n_samples: Optional[int] = None
    n_features: Optional[int] = None
    image_size: Optional[Tuple[int, ...]] = None
    description: str = ""
    requires_download: bool = False
    download_size_mb: Optional[float] = None
    is_available: bool = True              # False if dependency missing
    tags: List[str] = field(default_factory=list)


@dataclass
class LoadedDataset:
    """Standardised output from loading a dataset."""
    name: str
    info: DatasetInfo
    df: Optional[pd.DataFrame] = None           # Tabular / flattened representation
    X_train: Optional[Any] = None               # Raw feature arrays or image paths
    y_train: Optional[Any] = None
    X_test: Optional[Any] = None
    y_test: Optional[Any] = None
    target_col: str = "target"
    feature_cols: Optional[List[str]] = None
    raw_train_dataset: Optional[Any] = None     # Original PyTorch Dataset object
    raw_test_dataset: Optional[Any] = None


# ── Dataset Registry ─────────────────────────────────────────────────────────

class DatasetRegistry:
    """
    Enterprise Dataset Registry.
    Catalogues all available datasets from PyTorch ecosystem and sklearn,
    with a unified load() interface.
    """

    # Shared download root — avoids re-downloading across runs
    DEFAULT_DATA_ROOT = os.environ.get(
        "AUTOML_DATA_ROOT",
        str(Path("./automl_outputs/datasets").resolve())
    )

    def __init__(self, data_root: Optional[str] = None):
        self.data_root = data_root or self.DEFAULT_DATA_ROOT
        os.makedirs(self.data_root, exist_ok=True)
        self._registry: Dict[str, DatasetInfo] = {}
        self._loaders: Dict[str, Callable] = {}
        self._register_all()

    # ── Public API ────────────────────────────────────────────────────────

    def list_datasets(self, category: Optional[str] = None) -> List[DatasetInfo]:
        """List all registered datasets, optionally filtered by category."""
        datasets = list(self._registry.values())
        if category:
            cat = DatasetCategory(category.lower())
            datasets = [d for d in datasets if d.category == cat]
        return datasets

    def list_available(self, category: Optional[str] = None) -> List[DatasetInfo]:
        """List datasets that can actually be loaded in this environment."""
        return [d for d in self.list_datasets(category) if d.is_available]

    def get_info(self, name: str) -> Optional[DatasetInfo]:
        """Get metadata for a dataset by name."""
        return self._registry.get(name.lower())

    def get_summary(self) -> Dict[str, Dict[str, int]]:
        """Summarise registry counts by category."""
        summary: Dict[str, Dict[str, int]] = {}
        for cat in DatasetCategory:
            datasets = [d for d in self._registry.values() if d.category == cat]
            summary[cat.value] = {
                "total": len(datasets),
                "available": sum(1 for d in datasets if d.is_available),
            }
        return summary

    def load(
        self,
        name: str,
        subset_size: Optional[int] = None,
        split: str = "both",          # 'train', 'test', 'both'
        as_dataframe: bool = True,
        download: bool = True,
    ) -> LoadedDataset:
        """
        Load a dataset by name.

        Args:
            name:          Canonical dataset name (case-insensitive).
            subset_size:   Limit number of samples per split (for quick testing).
            split:         Which split to load — 'train', 'test', or 'both'.
            as_dataframe:  If True, convert to pandas DataFrame where possible.
            download:      If True, download if not cached locally.

        Returns:
            LoadedDataset with standardised fields.
        """
        key = name.lower()
        if key not in self._registry:
            available = list(self._registry.keys())
            raise ValueError(
                f"Dataset '{name}' not found. Available: {available[:20]}..."
            )

        info = self._registry[key]
        if not info.is_available:
            raise ImportError(
                f"Dataset '{name}' requires '{info.source_library}' which is not installed."
            )

        loader = self._loaders[key]
        result = loader(
            info=info,
            data_root=self.data_root,
            subset_size=subset_size,
            split=split,
            as_dataframe=as_dataframe,
            download=download,
        )
        return result

    # ── Registration Engine ───────────────────────────────────────────────

    def _register(self, info: DatasetInfo, loader: Callable):
        """Register a dataset with its loader function."""
        self._registry[info.name] = info
        self._loaders[info.name] = loader

    def _register_all(self):
        """Register all known datasets from all sources."""
        self._register_vision_datasets()
        self._register_sklearn_datasets()
        self._register_text_datasets()
        self._register_audio_datasets()
        self._register_timeseries_datasets()

    # ───────────────────────────────────────────────────────────────────────
    #  VISION DATASETS (torchvision)
    # ───────────────────────────────────────────────────────────────────────

    def _register_vision_datasets(self):
        """Register all torchvision image classification datasets."""

        # ── Core benchmark datasets (small, fast to download) ─────────
        vision_datasets = [
            DatasetInfo(
                name="mnist", category=DatasetCategory.VISION,
                task_type=DatasetTaskType.MULTICLASS_CLASSIFICATION,
                source_library="torchvision", source_class="MNIST",
                n_classes=10, n_samples=70000, image_size=(1, 28, 28),
                description="Handwritten digit recognition (0-9)",
                requires_download=True, download_size_mb=11,
                is_available=HAS_TORCHVISION,
                tags=["benchmark", "grayscale", "small"],
            ),
            DatasetInfo(
                name="fashion_mnist", category=DatasetCategory.VISION,
                task_type=DatasetTaskType.MULTICLASS_CLASSIFICATION,
                source_library="torchvision", source_class="FashionMNIST",
                n_classes=10, n_samples=70000, image_size=(1, 28, 28),
                description="Fashion product images (10 categories)",
                requires_download=True, download_size_mb=26,
                is_available=HAS_TORCHVISION,
                tags=["benchmark", "grayscale", "small"],
            ),
            DatasetInfo(
                name="kmnist", category=DatasetCategory.VISION,
                task_type=DatasetTaskType.MULTICLASS_CLASSIFICATION,
                source_library="torchvision", source_class="KMNIST",
                n_classes=10, n_samples=70000, image_size=(1, 28, 28),
                description="Kuzushiji-MNIST: Japanese character classification",
                requires_download=True, download_size_mb=18,
                is_available=HAS_TORCHVISION,
                tags=["benchmark", "grayscale", "small"],
            ),
            DatasetInfo(
                name="emnist", category=DatasetCategory.VISION,
                task_type=DatasetTaskType.MULTICLASS_CLASSIFICATION,
                source_library="torchvision", source_class="EMNIST",
                n_classes=47, n_samples=131600, image_size=(1, 28, 28),
                description="Extended MNIST: handwritten letters + digits",
                requires_download=True, download_size_mb=263,
                is_available=HAS_TORCHVISION,
                tags=["benchmark", "grayscale", "medium"],
            ),
            DatasetInfo(
                name="qmnist", category=DatasetCategory.VISION,
                task_type=DatasetTaskType.MULTICLASS_CLASSIFICATION,
                source_library="torchvision", source_class="QMNIST",
                n_classes=10, n_samples=120000, image_size=(1, 28, 28),
                description="QMNIST: Extended MNIST with additional samples",
                requires_download=True, download_size_mb=55,
                is_available=HAS_TORCHVISION,
                tags=["benchmark", "grayscale", "medium"],
            ),
            DatasetInfo(
                name="cifar10", category=DatasetCategory.VISION,
                task_type=DatasetTaskType.MULTICLASS_CLASSIFICATION,
                source_library="torchvision", source_class="CIFAR10",
                n_classes=10, n_samples=60000, image_size=(3, 32, 32),
                description="10-class color image classification (32x32)",
                requires_download=True, download_size_mb=170,
                is_available=HAS_TORCHVISION,
                tags=["benchmark", "color", "small"],
            ),
            DatasetInfo(
                name="cifar100", category=DatasetCategory.VISION,
                task_type=DatasetTaskType.MULTICLASS_CLASSIFICATION,
                source_library="torchvision", source_class="CIFAR100",
                n_classes=100, n_samples=60000, image_size=(3, 32, 32),
                description="100-class color image classification (32x32)",
                requires_download=True, download_size_mb=170,
                is_available=HAS_TORCHVISION,
                tags=["benchmark", "color", "small"],
            ),
            DatasetInfo(
                name="svhn", category=DatasetCategory.VISION,
                task_type=DatasetTaskType.MULTICLASS_CLASSIFICATION,
                source_library="torchvision", source_class="SVHN",
                n_classes=10, n_samples=99289, image_size=(3, 32, 32),
                description="Street View House Numbers digit classification",
                requires_download=True, download_size_mb=450,
                is_available=HAS_TORCHVISION,
                tags=["benchmark", "color", "medium"],
            ),
            DatasetInfo(
                name="stl10", category=DatasetCategory.VISION,
                task_type=DatasetTaskType.MULTICLASS_CLASSIFICATION,
                source_library="torchvision", source_class="STL10",
                n_classes=10, n_samples=13000, image_size=(3, 96, 96),
                description="Higher-resolution (96x96) version of CIFAR-10",
                requires_download=True, download_size_mb=2640,
                is_available=HAS_TORCHVISION,
                tags=["benchmark", "color", "large"],
            ),

            # ── Fine-grained / specialty classification ────────────────
            DatasetInfo(
                name="flowers102", category=DatasetCategory.VISION,
                task_type=DatasetTaskType.MULTICLASS_CLASSIFICATION,
                source_library="torchvision", source_class="Flowers102",
                n_classes=102, n_samples=8189,
                description="102 flower species fine-grained classification",
                requires_download=True, download_size_mb=330,
                is_available=HAS_TORCHVISION,
                tags=["fine-grained", "color", "medium"],
            ),
            DatasetInfo(
                name="food101", category=DatasetCategory.VISION,
                task_type=DatasetTaskType.MULTICLASS_CLASSIFICATION,
                source_library="torchvision", source_class="Food101",
                n_classes=101, n_samples=101000,
                description="101 food categories, 1000 images each",
                requires_download=True, download_size_mb=5000,
                is_available=HAS_TORCHVISION,
                tags=["fine-grained", "color", "large"],
            ),
            DatasetInfo(
                name="oxford_pets", category=DatasetCategory.VISION,
                task_type=DatasetTaskType.MULTICLASS_CLASSIFICATION,
                source_library="torchvision", source_class="OxfordIIITPet",
                n_classes=37, n_samples=7349,
                description="37 pet breed classification",
                requires_download=True, download_size_mb=800,
                is_available=HAS_TORCHVISION,
                tags=["fine-grained", "color", "medium"],
            ),
            DatasetInfo(
                name="fgvc_aircraft", category=DatasetCategory.VISION,
                task_type=DatasetTaskType.MULTICLASS_CLASSIFICATION,
                source_library="torchvision", source_class="FGVCAircraft",
                n_classes=100, n_samples=10000,
                description="100 aircraft model variants classification",
                requires_download=True, download_size_mb=2750,
                is_available=HAS_TORCHVISION,
                tags=["fine-grained", "color", "large"],
            ),
            DatasetInfo(
                name="stanford_cars", category=DatasetCategory.VISION,
                task_type=DatasetTaskType.MULTICLASS_CLASSIFICATION,
                source_library="torchvision", source_class="StanfordCars",
                n_classes=196, n_samples=16185,
                description="196 car model classification",
                requires_download=True, download_size_mb=1950,
                is_available=HAS_TORCHVISION,
                tags=["fine-grained", "color", "large"],
            ),
            DatasetInfo(
                name="dtd", category=DatasetCategory.VISION,
                task_type=DatasetTaskType.MULTICLASS_CLASSIFICATION,
                source_library="torchvision", source_class="DTD",
                n_classes=47, n_samples=5640,
                description="Describable Textures Dataset (47 texture classes)",
                requires_download=True, download_size_mb=600,
                is_available=HAS_TORCHVISION,
                tags=["texture", "color", "medium"],
            ),
            DatasetInfo(
                name="gtsrb", category=DatasetCategory.VISION,
                task_type=DatasetTaskType.MULTICLASS_CLASSIFICATION,
                source_library="torchvision", source_class="GTSRB",
                n_classes=43, n_samples=51839,
                description="German Traffic Sign Recognition Benchmark",
                requires_download=True, download_size_mb=650,
                is_available=HAS_TORCHVISION,
                tags=["traffic", "color", "medium"],
            ),
            DatasetInfo(
                name="eurosat", category=DatasetCategory.VISION,
                task_type=DatasetTaskType.MULTICLASS_CLASSIFICATION,
                source_library="torchvision", source_class="EuroSAT",
                n_classes=10, n_samples=27000, image_size=(3, 64, 64),
                description="Sentinel-2 satellite land use classification",
                requires_download=True, download_size_mb=90,
                is_available=HAS_TORCHVISION,
                tags=["satellite", "color", "medium"],
            ),
            DatasetInfo(
                name="rendered_sst2", category=DatasetCategory.VISION,
                task_type=DatasetTaskType.BINARY_CLASSIFICATION,
                source_library="torchvision", source_class="RenderedSST2",
                n_classes=2, n_samples=9613,
                description="Rendered SST2 sentiment as image classification",
                requires_download=True, download_size_mb=500,
                is_available=HAS_TORCHVISION,
                tags=["text-as-image", "color", "medium"],
            ),
            DatasetInfo(
                name="pcam", category=DatasetCategory.VISION,
                task_type=DatasetTaskType.BINARY_CLASSIFICATION,
                source_library="torchvision", source_class="PCAM",
                n_classes=2, n_samples=327680, image_size=(3, 96, 96),
                description="PatchCamelyon: histopathology cancer detection",
                requires_download=True, download_size_mb=7500,
                is_available=HAS_TORCHVISION,
                tags=["medical", "color", "large"],
            ),
            DatasetInfo(
                name="country211", category=DatasetCategory.VISION,
                task_type=DatasetTaskType.MULTICLASS_CLASSIFICATION,
                source_library="torchvision", source_class="Country211",
                n_classes=211, n_samples=43200,
                description="Geolocation: classify country from photos",
                requires_download=True, download_size_mb=3000,
                is_available=HAS_TORCHVISION,
                tags=["geolocation", "color", "large"],
            ),
            DatasetInfo(
                name="sun397", category=DatasetCategory.VISION,
                task_type=DatasetTaskType.MULTICLASS_CLASSIFICATION,
                source_library="torchvision", source_class="SUN397",
                n_classes=397, n_samples=108753,
                description="Scene Understanding: 397 scene categories",
                requires_download=True, download_size_mb=37000,
                is_available=HAS_TORCHVISION,
                tags=["scene", "color", "very-large"],
            ),
            DatasetInfo(
                name="caltech101", category=DatasetCategory.VISION,
                task_type=DatasetTaskType.MULTICLASS_CLASSIFICATION,
                source_library="torchvision", source_class="Caltech101",
                n_classes=101, n_samples=9146,
                description="101 object category classification",
                requires_download=True, download_size_mb=138,
                is_available=HAS_TORCHVISION,
                tags=["objects", "color", "medium"],
            ),
            DatasetInfo(
                name="caltech256", category=DatasetCategory.VISION,
                task_type=DatasetTaskType.MULTICLASS_CLASSIFICATION,
                source_library="torchvision", source_class="Caltech256",
                n_classes=257, n_samples=30607,
                description="256 object category classification + clutter",
                requires_download=True, download_size_mb=1200,
                is_available=HAS_TORCHVISION,
                tags=["objects", "color", "large"],
            ),
            DatasetInfo(
                name="usps", category=DatasetCategory.VISION,
                task_type=DatasetTaskType.MULTICLASS_CLASSIFICATION,
                source_library="torchvision", source_class="USPS",
                n_classes=10, n_samples=9298, image_size=(1, 16, 16),
                description="US Postal Service handwritten digit recognition",
                requires_download=True, download_size_mb=7,
                is_available=HAS_TORCHVISION,
                tags=["benchmark", "grayscale", "small"],
            ),
            DatasetInfo(
                name="semeion", category=DatasetCategory.VISION,
                task_type=DatasetTaskType.MULTICLASS_CLASSIFICATION,
                source_library="torchvision", source_class="SEMEION",
                n_classes=10, n_samples=1593, image_size=(1, 16, 16),
                description="Semeion Handwritten Digit (Italian postal codes)",
                requires_download=True, download_size_mb=1,
                is_available=HAS_TORCHVISION,
                tags=["benchmark", "grayscale", "small"],
            ),
            DatasetInfo(
                name="omniglot", category=DatasetCategory.VISION,
                task_type=DatasetTaskType.MULTICLASS_CLASSIFICATION,
                source_library="torchvision", source_class="Omniglot",
                n_classes=1623, n_samples=32460, image_size=(1, 105, 105),
                description="Few-shot learning benchmark (1623 characters)",
                requires_download=True, download_size_mb=18,
                is_available=HAS_TORCHVISION,
                tags=["few-shot", "grayscale", "medium"],
            ),

            # ── Synthetic / procedural ─────────────────────────────────
            DatasetInfo(
                name="fake_data", category=DatasetCategory.VISION,
                task_type=DatasetTaskType.MULTICLASS_CLASSIFICATION,
                source_library="torchvision", source_class="FakeData",
                n_classes=10, n_samples=1000, image_size=(3, 224, 224),
                description="Procedurally generated random images (testing)",
                requires_download=False,
                is_available=HAS_TORCHVISION,
                tags=["synthetic", "testing", "instant"],
            ),
        ]

        for ds_info in vision_datasets:
            self._register(ds_info, self._load_torchvision_dataset)

    # ───────────────────────────────────────────────────────────────────────
    #  SKLEARN / TABULAR DATASETS
    # ───────────────────────────────────────────────────────────────────────

    def _register_sklearn_datasets(self):
        """Register all sklearn built-in and synthetic datasets."""

        tabular_datasets = [
            # ── Built-in (bundled, no download) ────────────────────────
            DatasetInfo(
                name="iris", category=DatasetCategory.TABULAR,
                task_type=DatasetTaskType.MULTICLASS_CLASSIFICATION,
                source_library="sklearn", source_class="load_iris",
                n_classes=3, n_samples=150, n_features=4,
                description="Iris flower species classification (3 classes)",
                is_available=HAS_SKLEARN,
                tags=["classic", "small", "bundled"],
            ),
            DatasetInfo(
                name="breast_cancer", category=DatasetCategory.TABULAR,
                task_type=DatasetTaskType.BINARY_CLASSIFICATION,
                source_library="sklearn", source_class="load_breast_cancer",
                n_classes=2, n_samples=569, n_features=30,
                description="Breast cancer Wisconsin diagnostic (binary)",
                is_available=HAS_SKLEARN,
                tags=["medical", "small", "bundled"],
            ),
            DatasetInfo(
                name="wine", category=DatasetCategory.TABULAR,
                task_type=DatasetTaskType.MULTICLASS_CLASSIFICATION,
                source_library="sklearn", source_class="load_wine",
                n_classes=3, n_samples=178, n_features=13,
                description="Wine cultivar classification (3 classes)",
                is_available=HAS_SKLEARN,
                tags=["classic", "small", "bundled"],
            ),
            DatasetInfo(
                name="digits", category=DatasetCategory.TABULAR,
                task_type=DatasetTaskType.MULTICLASS_CLASSIFICATION,
                source_library="sklearn", source_class="load_digits",
                n_classes=10, n_samples=1797, n_features=64,
                description="Handwritten digits 8x8 pixel arrays (tabular)",
                is_available=HAS_SKLEARN,
                tags=["classic", "small", "bundled"],
            ),
            DatasetInfo(
                name="diabetes", category=DatasetCategory.TABULAR,
                task_type=DatasetTaskType.REGRESSION,
                source_library="sklearn", source_class="load_diabetes",
                n_samples=442, n_features=10,
                description="Diabetes disease progression regression",
                is_available=HAS_SKLEARN,
                tags=["medical", "small", "bundled"],
            ),
            DatasetInfo(
                name="linnerud", category=DatasetCategory.TABULAR,
                task_type=DatasetTaskType.REGRESSION,
                source_library="sklearn", source_class="load_linnerud",
                n_samples=20, n_features=3,
                description="Linnerud physiological and exercise dataset",
                is_available=HAS_SKLEARN,
                tags=["health", "tiny", "bundled"],
            ),
            DatasetInfo(
                name="california_housing", category=DatasetCategory.TABULAR,
                task_type=DatasetTaskType.REGRESSION,
                source_library="sklearn", source_class="fetch_california_housing",
                n_samples=20640, n_features=8,
                description="California housing median prices regression",
                requires_download=True, download_size_mb=0.5,
                is_available=HAS_SKLEARN,
                tags=["real-estate", "medium", "downloadable"],
            ),

            # ── Synthetic generators ───────────────────────────────────
            DatasetInfo(
                name="synthetic_classification", category=DatasetCategory.TABULAR,
                task_type=DatasetTaskType.BINARY_CLASSIFICATION,
                source_library="sklearn", source_class="make_classification",
                n_classes=2, n_samples=2000, n_features=20,
                description="Synthetic binary classification (configurable)",
                is_available=HAS_SKLEARN,
                tags=["synthetic", "instant", "configurable"],
            ),
            DatasetInfo(
                name="synthetic_multiclass", category=DatasetCategory.TABULAR,
                task_type=DatasetTaskType.MULTICLASS_CLASSIFICATION,
                source_library="sklearn", source_class="make_classification",
                n_classes=5, n_samples=2000, n_features=20,
                description="Synthetic multiclass classification (5 classes)",
                is_available=HAS_SKLEARN,
                tags=["synthetic", "instant", "configurable"],
            ),
            DatasetInfo(
                name="synthetic_regression", category=DatasetCategory.TABULAR,
                task_type=DatasetTaskType.REGRESSION,
                source_library="sklearn", source_class="make_regression",
                n_samples=2000, n_features=20,
                description="Synthetic regression with configurable noise",
                is_available=HAS_SKLEARN,
                tags=["synthetic", "instant", "configurable"],
            ),
            DatasetInfo(
                name="synthetic_blobs", category=DatasetCategory.TABULAR,
                task_type=DatasetTaskType.CLUSTERING,
                source_library="sklearn", source_class="make_blobs",
                n_classes=4, n_samples=1000, n_features=6,
                description="Synthetic gaussian blobs for clustering",
                is_available=HAS_SKLEARN,
                tags=["synthetic", "instant", "clustering"],
            ),
            DatasetInfo(
                name="synthetic_moons", category=DatasetCategory.TABULAR,
                task_type=DatasetTaskType.BINARY_CLASSIFICATION,
                source_library="sklearn", source_class="make_moons",
                n_classes=2, n_samples=1000, n_features=2,
                description="Two interleaving half circles (non-linear)",
                is_available=HAS_SKLEARN,
                tags=["synthetic", "instant", "non-linear"],
            ),
            DatasetInfo(
                name="synthetic_circles", category=DatasetCategory.TABULAR,
                task_type=DatasetTaskType.BINARY_CLASSIFICATION,
                source_library="sklearn", source_class="make_circles",
                n_classes=2, n_samples=1000, n_features=2,
                description="Concentric circles (non-linear boundary)",
                is_available=HAS_SKLEARN,
                tags=["synthetic", "instant", "non-linear"],
            ),
            DatasetInfo(
                name="synthetic_swiss_roll", category=DatasetCategory.TABULAR,
                task_type=DatasetTaskType.REGRESSION,
                source_library="sklearn", source_class="make_swiss_roll",
                n_samples=1000, n_features=3,
                description="Swiss roll manifold for dim-reduction testing",
                is_available=HAS_SKLEARN,
                tags=["synthetic", "instant", "manifold"],
            ),
            DatasetInfo(
                name="synthetic_s_curve", category=DatasetCategory.TABULAR,
                task_type=DatasetTaskType.REGRESSION,
                source_library="sklearn", source_class="make_s_curve",
                n_samples=1000, n_features=3,
                description="S-curve manifold for dim-reduction testing",
                is_available=HAS_SKLEARN,
                tags=["synthetic", "instant", "manifold"],
            ),
        ]

        for ds_info in tabular_datasets:
            if ds_info.source_class.startswith("make_"):
                self._register(ds_info, self._load_sklearn_synthetic)
            else:
                self._register(ds_info, self._load_sklearn_bundled)

    # ───────────────────────────────────────────────────────────────────────
    #  TEXT DATASETS
    # ───────────────────────────────────────────────────────────────────────

    def _register_text_datasets(self):
        """Register NLP / text datasets — with graceful unavailability."""

        text_datasets = [
            DatasetInfo(
                name="20newsgroups", category=DatasetCategory.TEXT,
                task_type=DatasetTaskType.TEXT_CLASSIFICATION,
                source_library="sklearn", source_class="fetch_20newsgroups",
                n_classes=20, n_samples=18846,
                description="20 Newsgroups text classification",
                requires_download=True, download_size_mb=14,
                is_available=HAS_SKLEARN,
                tags=["nlp", "classification", "medium"],
            ),
            DatasetInfo(
                name="synthetic_sentiment", category=DatasetCategory.TEXT,
                task_type=DatasetTaskType.TEXT_CLASSIFICATION,
                source_library="synthetic", source_class="make_sentiment",
                n_classes=2, n_samples=800,
                description="Synthetic positive/negative sentiment reviews",
                is_available=True,
                tags=["nlp", "synthetic", "instant"],
            ),
        ]
        for ds_info in text_datasets:
            if ds_info.source_class == "fetch_20newsgroups":
                self._register(ds_info, self._load_20newsgroups)
            elif ds_info.source_class == "make_sentiment":
                self._register(ds_info, self._load_synthetic_sentiment)

    # ───────────────────────────────────────────────────────────────────────
    #  AUDIO DATASETS (torchaudio)
    # ───────────────────────────────────────────────────────────────────────

    def _register_audio_datasets(self):
        """Register audio datasets — with graceful unavailability."""

        audio_datasets = [
            DatasetInfo(
                name="speechcommands", category=DatasetCategory.AUDIO,
                task_type=DatasetTaskType.AUDIO_CLASSIFICATION,
                source_library="torchaudio", source_class="SPEECHCOMMANDS",
                n_classes=35, n_samples=105829,
                description="Google Speech Commands keyword spotting",
                requires_download=True, download_size_mb=2400,
                is_available=HAS_TORCHAUDIO,
                tags=["speech", "keyword", "large"],
            ),
            DatasetInfo(
                name="yesno", category=DatasetCategory.AUDIO,
                task_type=DatasetTaskType.AUDIO_CLASSIFICATION,
                source_library="torchaudio", source_class="YESNO",
                n_classes=2, n_samples=60,
                description="Hebrew yes/no audio classification",
                requires_download=True, download_size_mb=4.2,
                is_available=HAS_TORCHAUDIO,
                tags=["speech", "binary", "small"],
            ),
            # Synthetic audio fallback (always available)
            DatasetInfo(
                name="synthetic_audio", category=DatasetCategory.AUDIO,
                task_type=DatasetTaskType.AUDIO_CLASSIFICATION,
                source_library="synthetic", source_class="make_audio",
                n_classes=3, n_samples=300,
                description="Synthetic audio waveform classification",
                is_available=HAS_TORCH,  # Only needs base torch
                tags=["synthetic", "instant", "fallback"],
            ),
        ]

        for ds_info in audio_datasets:
            if ds_info.source_library == "synthetic":
                self._register(ds_info, self._load_synthetic_audio)
            else:
                self._register(ds_info, self._load_torchaudio_dataset)

    # ───────────────────────────────────────────────────────────────────────
    #  TIME-SERIES DATASETS
    # ───────────────────────────────────────────────────────────────────────

    def _register_timeseries_datasets(self):
        """Register time-series datasets."""

        ts_datasets = [
            DatasetInfo(
                name="synthetic_seasonal", category=DatasetCategory.TIMESERIES,
                task_type=DatasetTaskType.TIMESERIES_FORECASTING,
                source_library="synthetic", source_class="make_seasonal",
                n_samples=500,
                description="Synthetic seasonal time-series with trend + noise",
                is_available=True,
                tags=["synthetic", "instant", "forecasting"],
            ),
            DatasetInfo(
                name="synthetic_multivariate_ts", category=DatasetCategory.TIMESERIES,
                task_type=DatasetTaskType.TIMESERIES_FORECASTING,
                source_library="synthetic", source_class="make_multivariate_ts",
                n_samples=1000, n_features=5,
                description="Synthetic multivariate time-series (5 channels)",
                is_available=True,
                tags=["synthetic", "instant", "multivariate"],
            ),
        ]

        for ds_info in ts_datasets:
            self._register(ds_info, self._load_synthetic_timeseries)

    # ═══════════════════════════════════════════════════════════════════════
    #  LOADER IMPLEMENTATIONS
    # ═══════════════════════════════════════════════════════════════════════

    def _load_torchvision_dataset(self, *, info: DatasetInfo, data_root: str,
                                   subset_size: Optional[int], split: str,
                                   as_dataframe: bool, download: bool) -> LoadedDataset:
        """Load any torchvision classification dataset."""
        ds_cls = getattr(tv_datasets, info.source_class)
        to_tensor = transforms.ToTensor()

        # Special-case datasets that use different constructor signatures
        kwargs_train: Dict[str, Any] = {"root": data_root, "transform": to_tensor}
        kwargs_test: Dict[str, Any] = {"root": data_root, "transform": to_tensor}

        has_train_split = info.source_class not in [
            "Flowers102", "DTD", "FGVCAircraft", "StanfordCars",
            "EuroSAT", "GTSRB", "RenderedSST2", "Country211",
            "SUN397", "Caltech101", "Caltech256", "PCAM",
            "Food101", "OxfordIIITPet", "Imagenette",
        ]

        if info.source_class == "FakeData":
            train_ds = ds_cls(size=subset_size or 100, image_size=info.image_size or (3, 32, 32),
                              num_classes=info.n_classes or 10, transform=to_tensor)
            test_ds = None
        elif info.source_class == "SVHN":
            kwargs_train.update({"split": "train", "download": download})
            kwargs_test.update({"split": "test", "download": download})
            train_ds = ds_cls(**kwargs_train)
            test_ds = ds_cls(**kwargs_test) if split in ("both", "test") else None
        elif info.source_class == "EMNIST":
            kwargs_train.update({"split": "balanced", "train": True, "download": download})
            kwargs_test.update({"split": "balanced", "train": False, "download": download})
            train_ds = ds_cls(**kwargs_train) if split in ("both", "train") else None
            test_ds = ds_cls(**kwargs_test) if split in ("both", "test") else None
        elif info.source_class == "STL10":
            kwargs_train.update({"split": "train", "download": download})
            kwargs_test.update({"split": "test", "download": download})
            train_ds = ds_cls(**kwargs_train) if split in ("both", "train") else None
            test_ds = ds_cls(**kwargs_test) if split in ("both", "test") else None
        elif info.source_class in ["Flowers102", "DTD", "FGVCAircraft",
                                    "EuroSAT", "GTSRB", "RenderedSST2",
                                    "Country211", "Food101", "OxfordIIITPet"]:
            kwargs_train.update({"split": "train", "download": download})
            kwargs_test.update({"split": "test", "download": download})
            train_ds = ds_cls(**kwargs_train) if split in ("both", "train") else None
            test_ds = ds_cls(**kwargs_test) if split in ("both", "test") else None
        elif info.source_class in ["StanfordCars"]:
            kwargs_train.update({"split": "train", "download": download})
            kwargs_test.update({"split": "test", "download": download})
            train_ds = ds_cls(**kwargs_train) if split in ("both", "train") else None
            test_ds = ds_cls(**kwargs_test) if split in ("both", "test") else None
        elif info.source_class in ["Caltech101", "Caltech256"]:
            kwargs_train.update({"download": download})
            train_ds = ds_cls(**kwargs_train)
            test_ds = None
        elif info.source_class in ["SUN397", "PCAM"]:
            kwargs_train.update({"split": "train", "download": download})
            train_ds = ds_cls(**kwargs_train)
            test_ds = None
        elif info.source_class == "Omniglot":
            kwargs_train.update({"background": True, "download": download})
            kwargs_test.update({"background": False, "download": download})
            train_ds = ds_cls(**kwargs_train)
            test_ds = ds_cls(**kwargs_test) if split in ("both", "test") else None
        elif info.source_class in ["SEMEION", "USPS"]:
            kwargs_train.update({"train": True, "download": download})
            kwargs_test.update({"train": False, "download": download})
            train_ds = ds_cls(**kwargs_train)
            test_ds = ds_cls(**kwargs_test) if split in ("both", "test") else None
        else:
            # Standard datasets: MNIST, FashionMNIST, KMNIST, QMNIST, CIFAR10, CIFAR100
            kwargs_train.update({"train": True, "download": download})
            kwargs_test.update({"train": False, "download": download})
            train_ds = ds_cls(**kwargs_train) if split in ("both", "train") else None
            test_ds = ds_cls(**kwargs_test) if split in ("both", "test") else None

        # Subset if requested
        if subset_size and train_ds is not None:
            indices = list(range(min(subset_size, len(train_ds))))
            train_ds = torch.utils.data.Subset(train_ds, indices)
        if subset_size and test_ds is not None:
            indices = list(range(min(subset_size, len(test_ds))))
            test_ds = torch.utils.data.Subset(test_ds, indices)

        # Convert to arrays
        X_train, y_train = self._extract_vision_data(train_ds) if train_ds else (None, None)
        X_test, y_test = self._extract_vision_data(test_ds) if test_ds else (None, None)

        # Build DataFrame representation (flattened pixels for small images)
        df = None
        if as_dataframe and X_train is not None:
            df = self._vision_to_dataframe(X_train, y_train, info)

        return LoadedDataset(
            name=info.name, info=info, df=df,
            X_train=X_train, y_train=y_train,
            X_test=X_test, y_test=y_test,
            target_col="target",
            raw_train_dataset=train_ds,
            raw_test_dataset=test_ds,
        )

    @staticmethod
    def _extract_vision_data(dataset) -> Tuple[np.ndarray, np.ndarray]:
        """Extract images and labels from a PyTorch vision dataset as numpy arrays."""
        images, labels = [], []
        max_extract = min(len(dataset), 10000)  # Cap extraction for large datasets
        for i in range(max_extract):
            img, label = dataset[i]
            if isinstance(img, torch.Tensor):
                images.append(img.numpy())
            else:
                images.append(np.array(img))
            labels.append(int(label) if not isinstance(label, int) else label)
        return np.array(images), np.array(labels)

    @staticmethod
    def _vision_to_dataframe(X: np.ndarray, y: np.ndarray, info: DatasetInfo) -> pd.DataFrame:
        """Convert image arrays to a flat DataFrame (for small images)."""
        n = X.shape[0]
        flat = X.reshape(n, -1)
        n_pixels = flat.shape[1]

        # Only create pixel columns for small images (avoid memory blow-up)
        if n_pixels <= 4096:
            cols = [f"pixel_{i}" for i in range(n_pixels)]
            df = pd.DataFrame(flat, columns=cols)
        else:
            # For large images, store a summary instead
            df = pd.DataFrame({
                "mean_r": flat[:, :n_pixels // 3].mean(axis=1) if n_pixels > 3 else flat.mean(axis=1),
                "mean_g": flat[:, n_pixels // 3: 2 * n_pixels // 3].mean(axis=1) if n_pixels > 3 else 0,
                "mean_b": flat[:, 2 * n_pixels // 3:].mean(axis=1) if n_pixels > 3 else 0,
                "std": flat.std(axis=1),
                "min": flat.min(axis=1),
                "max": flat.max(axis=1),
            })
        df["target"] = y
        return df

    # ── sklearn loaders ───────────────────────────────────────────────────

    def _load_sklearn_bundled(self, *, info: DatasetInfo, data_root: str,
                               subset_size: Optional[int], split: str,
                               as_dataframe: bool, download: bool) -> LoadedDataset:
        """Load a built-in sklearn dataset."""
        loader_fn = getattr(sk_datasets, info.source_class)
        data = loader_fn()

        X = data.data
        y = data.target if hasattr(data, 'target') else None
        feature_names = list(data.feature_names) if hasattr(data, 'feature_names') else [
            f"feat_{i}" for i in range(X.shape[1])
        ]

        if subset_size:
            X = X[:subset_size]
            if y is not None:
                y = y[:subset_size]

        df = None
        if as_dataframe:
            df = pd.DataFrame(X, columns=feature_names)
            if y is not None:
                df["target"] = y

        return LoadedDataset(
            name=info.name, info=info, df=df,
            X_train=X, y_train=y,
            target_col="target",
            feature_cols=feature_names,
        )

    def _load_sklearn_synthetic(self, *, info: DatasetInfo, data_root: str,
                                 subset_size: Optional[int], split: str,
                                 as_dataframe: bool, download: bool) -> LoadedDataset:
        """Load a synthetic sklearn dataset."""
        n_samples = subset_size or info.n_samples or 1000
        gen_fn = getattr(sk_datasets, info.source_class)

        if info.source_class == "make_classification":
            n_classes = info.n_classes or 2
            X, y = gen_fn(
                n_samples=n_samples, n_features=info.n_features or 20,
                n_informative=max(2, (info.n_features or 20) // 2),
                n_classes=n_classes,
                n_clusters_per_class=1,
                random_state=42,
            )
        elif info.source_class == "make_regression":
            X, y = gen_fn(
                n_samples=n_samples, n_features=info.n_features or 20,
                n_informative=max(2, (info.n_features or 20) // 2),
                noise=10.0, random_state=42,
            )
        elif info.source_class == "make_blobs":
            X, y = gen_fn(
                n_samples=n_samples, n_features=info.n_features or 6,
                centers=info.n_classes or 4, random_state=42,
            )
        elif info.source_class == "make_moons":
            X, y = gen_fn(n_samples=n_samples, noise=0.1, random_state=42)
        elif info.source_class == "make_circles":
            X, y = gen_fn(n_samples=n_samples, noise=0.05, factor=0.5, random_state=42)
        elif info.source_class in ("make_swiss_roll", "make_s_curve"):
            X, y = gen_fn(n_samples=n_samples, random_state=42)
        else:
            X, y = gen_fn(n_samples=n_samples, random_state=42)

        feature_names = [f"feat_{i}" for i in range(X.shape[1])]

        df = None
        if as_dataframe:
            df = pd.DataFrame(X, columns=feature_names)
            df["target"] = y

        return LoadedDataset(
            name=info.name, info=info, df=df,
            X_train=X, y_train=y,
            target_col="target",
            feature_cols=feature_names,
        )

    # ── Text loaders ──────────────────────────────────────────────────────

    def _load_20newsgroups(self, *, info: DatasetInfo, data_root: str,
                            subset_size: Optional[int], split: str,
                            as_dataframe: bool, download: bool) -> LoadedDataset:
        """Load the 20 Newsgroups dataset."""
        train = sk_datasets.fetch_20newsgroups(
            subset="train", data_home=data_root, remove=("headers", "footers", "quotes")
        )
        test = sk_datasets.fetch_20newsgroups(
            subset="test", data_home=data_root, remove=("headers", "footers", "quotes")
        )

        X_train = train.data[:subset_size] if subset_size else train.data
        y_train = train.target[:subset_size] if subset_size else train.target
        X_test = test.data[:subset_size] if subset_size else test.data
        y_test = test.target[:subset_size] if subset_size else test.target

        df = None
        if as_dataframe:
            df = pd.DataFrame({"text": X_train, "target": y_train})

        return LoadedDataset(
            name=info.name, info=info, df=df,
            X_train=X_train, y_train=y_train,
            X_test=X_test, y_test=y_test,
            target_col="target",
        )

    def _load_synthetic_sentiment(self, *, info: DatasetInfo, data_root: str,
                                   subset_size: Optional[int], split: str,
                                   as_dataframe: bool, download: bool) -> LoadedDataset:
        """Generate synthetic sentiment data."""
        from automl_pipeline import make_nlp_data
        n = subset_size or info.n_samples or 800
        df = make_nlp_data(n_samples=n)
        df = df.rename(columns={"label": "target"})

        return LoadedDataset(
            name=info.name, info=info, df=df,
            X_train=df["text"].tolist(),
            y_train=df["target"].values,
            target_col="target",
        )

    # ── Audio loaders ─────────────────────────────────────────────────────

    def _load_torchaudio_dataset(self, *, info: DatasetInfo, data_root: str,
                                  subset_size: Optional[int], split: str,
                                  as_dataframe: bool, download: bool) -> LoadedDataset:
        """Load a torchaudio dataset (if torchaudio is available)."""
        if not HAS_TORCHAUDIO:
            raise ImportError(f"torchaudio is required for '{info.name}'")

        # torchaudio-specific loading
        ds_cls = getattr(torchaudio.datasets, info.source_class)
        train_ds = ds_cls(root=data_root, download=download)

        if subset_size:
            indices = list(range(min(subset_size, len(train_ds))))
            train_ds = torch.utils.data.Subset(train_ds, indices)

        return LoadedDataset(
            name=info.name, info=info,
            raw_train_dataset=train_ds,
            target_col="target",
        )

    def _load_synthetic_audio(self, *, info: DatasetInfo, data_root: str,
                               subset_size: Optional[int], split: str,
                               as_dataframe: bool, download: bool) -> LoadedDataset:
        """Generate synthetic audio waveform features."""
        n = subset_size or info.n_samples or 300
        rng = np.random.RandomState(42)

        # Simulate audio features: MFCCs (13 coefficients), spectral centroid, etc.
        n_features = 20
        X = rng.randn(n, n_features).astype(np.float32)
        y = rng.randint(0, info.n_classes or 3, size=n)

        # Add class-specific structure
        for cls in range(info.n_classes or 3):
            mask = y == cls
            X[mask] += rng.randn(n_features) * 0.5

        feature_names = [f"mfcc_{i}" for i in range(13)] + [
            "spectral_centroid", "spectral_bandwidth", "spectral_rolloff",
            "zero_crossing_rate", "rms_energy", "chroma_mean", "tempo"
        ]

        df = None
        if as_dataframe:
            df = pd.DataFrame(X, columns=feature_names)
            df["target"] = y

        return LoadedDataset(
            name=info.name, info=info, df=df,
            X_train=X, y_train=y,
            target_col="target",
            feature_cols=feature_names,
        )

    # ── Time-series loaders ───────────────────────────────────────────────

    def _load_synthetic_timeseries(self, *, info: DatasetInfo, data_root: str,
                                    subset_size: Optional[int], split: str,
                                    as_dataframe: bool, download: bool) -> LoadedDataset:
        """Generate synthetic time-series datasets."""
        n = subset_size or info.n_samples or 500
        rng = np.random.RandomState(42)
        t = np.arange(n)

        if info.source_class == "make_multivariate_ts":
            n_channels = info.n_features or 5
            data = {}
            dates = pd.date_range(start="2022-01-01", periods=n, freq="h")
            data["date"] = dates
            for ch in range(n_channels):
                trend = 0.01 * t * (ch + 1)
                seasonal = 3 * np.sin(2 * np.pi * t / 24 + ch)
                noise = rng.randn(n) * 0.3
                data[f"channel_{ch}"] = trend + seasonal + noise + 10 * (ch + 1)
            df = pd.DataFrame(data)
            target_col = f"channel_0"
        else:
            trend = 0.02 * t
            seasonal = 5 * np.sin(2 * np.pi * t / 24) + 2 * np.sin(2 * np.pi * t / 7)
            noise = rng.randn(n) * 0.5
            y = trend + seasonal + noise + 20
            dates = pd.date_range(start="2022-01-01", periods=n, freq="h")
            df = pd.DataFrame({"date": dates, "value": y})
            target_col = "value"

        return LoadedDataset(
            name=info.name, info=info, df=df,
            target_col=target_col,
        )


# ── Module-level convenience ─────────────────────────────────────────────────

def get_dataset_registry(data_root: Optional[str] = None) -> DatasetRegistry:
    """Factory function to create a DatasetRegistry instance."""
    return DatasetRegistry(data_root=data_root)


def list_all_datasets() -> Dict[str, List[str]]:
    """Quick summary of all registered datasets grouped by category."""
    reg = DatasetRegistry()
    result: Dict[str, List[str]] = {}
    for cat in DatasetCategory:
        datasets = reg.list_datasets(cat.value)
        result[cat.value] = [d.name for d in datasets]
    return result


def print_dataset_catalog():
    """Print a formatted catalog of all datasets."""
    reg = DatasetRegistry()
    summary = reg.get_summary()
    print("\n" + "=" * 72)
    print("  Enterprise AutoML — Dataset Catalog")
    print("=" * 72)
    for cat_name, counts in summary.items():
        print(f"\n  [{cat_name.upper()}]  {counts['available']}/{counts['total']} available")
        datasets = reg.list_datasets(cat_name)
        for ds in datasets:
            status = "OK" if ds.is_available else "MISSING"
            dl = f"  ({ds.download_size_mb}MB)" if ds.download_size_mb else ""
            print(f"    [{status}] {ds.name:<30} {ds.task_type.value:<35} {ds.description[:40]}{dl}")
    print("=" * 72 + "\n")


if __name__ == "__main__":
    print_dataset_catalog()
