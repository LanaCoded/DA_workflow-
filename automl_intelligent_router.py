"""
AutoML Intelligent Router — Extended
Routes datasets to appropriate models based on:
- Dataset profile (size, complexity, data type)
- Task type (regression, classification, clustering, NLP, CV, time-series, DL tabular)
- Available libraries
Returns an ordered list of recommended models with rationale.
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass
import logging

from automl_core import (
    logger,
    DatasetProfile, DatasetComplexity, DataType,
    TaskType, ModelCategory,
)

# ─── Optional availability flags ────────────────────────────────────────────
try:
    import xgboost; HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False

try:
    import lightgbm; HAS_LIGHTGBM = True
except ImportError:
    HAS_LIGHTGBM = False

try:
    import catboost; HAS_CATBOOST = True
except ImportError:
    HAS_CATBOOST = False

try:
    import torch; HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

try:
    from transformers import AutoTokenizer; HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False

try:
    from statsmodels.tsa.arima.model import ARIMA; HAS_STATSMODELS = True
except ImportError:
    HAS_STATSMODELS = False

try:
    from prophet import Prophet; HAS_PROPHET = True
except ImportError:
    try:
        from fbprophet import Prophet; HAS_PROPHET = True
    except ImportError:
        HAS_PROPHET = False

try:
    import optuna; HAS_OPTUNA = True
except ImportError:
    HAS_OPTUNA = False

try:
    from umap import UMAP; HAS_UMAP = True
except ImportError:
    HAS_UMAP = False

try:
    from hdbscan import HDBSCAN; HAS_HDBSCAN = True
except ImportError:
    HAS_HDBSCAN = False


# ==================== RECOMMENDATION DATA CLASS ====================

@dataclass
class ModelRecommendation:
    """A single model recommendation with rationale."""
    name: str
    category: ModelCategory
    priority: int            # Lower = higher priority
    rationale: str
    hyperparameters: Dict[str, Any]
    estimated_training_time: str
    requires_gpu: bool = False
    library: str = 'sklearn'
    is_available: bool = True


# ==================== INTELLIGENT ROUTER ====================

class IntelligentRouter:
    """Routes datasets to best-fit models based on profile and task type."""

    def __init__(self):
        self.logger = logger

    def recommend(
        self,
        profile: DatasetProfile,
        task_type: TaskType,
        budget: str = 'medium',        # 'fast', 'medium', 'full'
        include_dl: bool = True,
        include_ensembles: bool = True,
    ) -> List[ModelRecommendation]:
        """
        Generate ordered list of model recommendations.
        Args:
            profile: DatasetProfile from profiling step
            task_type: TaskType enum
            budget: 'fast' | 'medium' | 'full'
            include_dl: Include deep learning models
            include_ensembles: Include ensemble models
        Returns:
            Sorted list of ModelRecommendation (priority ascending)
        """
        self._log_profile(profile, task_type)

        recommendations: List[ModelRecommendation] = []

        # Route by task type and data modality
        if task_type == TaskType.REGRESSION:
            recommendations = self._recommend_regression(profile, budget, include_dl, include_ensembles)

        elif task_type == TaskType.BINARY_CLASSIFICATION:
            recommendations = self._recommend_classification(profile, task_type, budget, include_dl, include_ensembles)

        elif task_type == TaskType.MULTICLASS_CLASSIFICATION:
            recommendations = self._recommend_classification(profile, task_type, budget, include_dl, include_ensembles)

        elif task_type == TaskType.MULTILABEL_CLASSIFICATION:
            recommendations = self._recommend_multilabel(profile, budget, include_dl)

        elif task_type == TaskType.CLUSTERING:
            recommendations = self._recommend_clustering(profile, budget)

        elif task_type == TaskType.DIMENSIONALITY_REDUCTION:
            recommendations = self._recommend_dim_reduction(profile)

        elif task_type == TaskType.TIMESERIES_FORECASTING:
            recommendations = self._recommend_timeseries(profile, budget, include_dl)

        elif task_type == TaskType.NLP:
            recommendations = self._recommend_nlp(profile, budget, include_dl)

        elif task_type == TaskType.COMPUTER_VISION:
            recommendations = self._recommend_cv(profile, budget, include_dl)

        elif task_type == TaskType.TABULAR_DL:
            recommendations = self._recommend_tabular_dl(profile, budget)

        else:
            self.logger.warning(f"No routing logic for task type: {task_type}")
            recommendations = self._recommend_regression(profile, budget, include_dl, include_ensembles)

        # Filter unavailable
        recommendations = [r for r in recommendations if r.is_available]

        # Limit by budget
        if budget == 'fast':
            recommendations = recommendations[:3]
        elif budget == 'medium':
            recommendations = recommendations[:6]

        self._log_recommendations(recommendations)
        return sorted(recommendations, key=lambda x: x.priority)

    # ─── Regression ───────────────────────────────────────────────────────────

    def _recommend_regression(self, profile: DatasetProfile, budget: str,
                               include_dl: bool, include_ensembles: bool) -> List[ModelRecommendation]:
        recs = []
        is_small = profile.complexity in [DatasetComplexity.SIMPLE, DatasetComplexity.MODERATE]

        # Always include linear models
        recs.append(ModelRecommendation(
            name='ridge_regression', category=ModelCategory.LINEAR, priority=1,
            rationale='Fast, regularized baseline for regression',
            hyperparameters={'alpha': 1.0},
            estimated_training_time='< 1s', library='sklearn'
        ))

        if is_small:
            recs.append(ModelRecommendation(
                name='lasso_regression', category=ModelCategory.LINEAR, priority=2,
                rationale='Feature selection + regression (sparse data)',
                hyperparameters={'alpha': 0.1, 'max_iter': 2000},
                estimated_training_time='< 1s', library='sklearn'
            ))
            recs.append(ModelRecommendation(
                name='svr', category=ModelCategory.LINEAR, priority=3,
                rationale='SVM for small/medium regression tasks',
                hyperparameters={'kernel': 'rbf', 'C': 1.0},
                estimated_training_time='< 5s', library='sklearn'
            ))
            recs.append(ModelRecommendation(
                name='knn_regressor', category=ModelCategory.LINEAR, priority=4,
                rationale='Non-parametric, good for small dense datasets',
                hyperparameters={'n_neighbors': 5},
                estimated_training_time='< 1s', library='sklearn'
            ))

        recs.append(ModelRecommendation(
            name='random_forest', category=ModelCategory.ENSEMBLE, priority=5,
            rationale='Strong ensemble, handles non-linearity and missing data well',
            hyperparameters={'n_estimators': 100, 'random_state': 42},
            estimated_training_time='10-30s', library='sklearn'
        ))

        recs.append(ModelRecommendation(
            name='gradient_boosting', category=ModelCategory.ENSEMBLE, priority=6,
            rationale='Powerful sequential boosting for regression',
            hyperparameters={'n_estimators': 100, 'learning_rate': 0.1},
            estimated_training_time='20-60s', library='sklearn'
        ))

        if HAS_XGBOOST:
            recs.append(ModelRecommendation(
                name='xgboost', category=ModelCategory.ENSEMBLE, priority=7,
                rationale='State-of-the-art gradient boosting',
                hyperparameters={'n_estimators': 100, 'learning_rate': 0.1, 'tree_method': 'hist'},
                estimated_training_time='10-40s', library='xgboost'
            ))

        if HAS_LIGHTGBM:
            recs.append(ModelRecommendation(
                name='lightgbm', category=ModelCategory.ENSEMBLE, priority=8,
                rationale='Fast gradient boosting with leaf-wise growth',
                hyperparameters={'n_estimators': 100, 'learning_rate': 0.1, 'verbose': -1},
                estimated_training_time='5-20s', library='lightgbm'
            ))

        if HAS_CATBOOST:
            recs.append(ModelRecommendation(
                name='catboost', category=ModelCategory.ENSEMBLE, priority=9,
                rationale='Best for categorical-heavy datasets',
                hyperparameters={'iterations': 100, 'learning_rate': 0.1},
                estimated_training_time='15-45s', library='catboost'
            ))

        if include_ensembles:
            recs.append(ModelRecommendation(
                name='stacking_regressor', category=ModelCategory.ENSEMBLE, priority=10,
                rationale='Stacked ensemble of diverse models for maximum accuracy',
                hyperparameters={'cv': 5},
                estimated_training_time='2-10 min', library='sklearn'
            ))

        if include_dl and HAS_TORCH and not is_small:
            recs.append(ModelRecommendation(
                name='deep_mlp', category=ModelCategory.DEEP_LEARNING, priority=11,
                rationale='Deep neural network for complex feature interactions',
                hyperparameters={'hidden_dim': 256, 'n_layers': 4, 'epochs': 100, 'dropout': 0.3},
                estimated_training_time='1-5 min', library='torch', requires_gpu=False
            ))
            recs.append(ModelRecommendation(
                name='residual_mlp', category=ModelCategory.DEEP_LEARNING, priority=12,
                rationale='Residual connections prevent vanishing gradient in deep nets',
                hyperparameters={'hidden_dim': 256, 'n_blocks': 4, 'epochs': 100},
                estimated_training_time='2-8 min', library='torch', requires_gpu=False
            ))

        return recs

    # ─── Classification ───────────────────────────────────────────────────────

    def _recommend_classification(self, profile: DatasetProfile, task_type: TaskType,
                                   budget: str, include_dl: bool,
                                   include_ensembles: bool) -> List[ModelRecommendation]:
        recs = []
        is_small = profile.complexity in [DatasetComplexity.SIMPLE, DatasetComplexity.MODERATE]
        n_classes = profile.n_classes
        is_imbalanced = profile.class_imbalance_ratio and profile.class_imbalance_ratio > 5

        recs.append(ModelRecommendation(
            name='logistic_regression', category=ModelCategory.LINEAR, priority=1,
            rationale='Fast, interpretable linear baseline',
            hyperparameters={'C': 1.0, 'max_iter': 2000, 'class_weight': 'balanced' if is_imbalanced else None},
            estimated_training_time='< 2s', library='sklearn'
        ))

        recs.append(ModelRecommendation(
            name='random_forest', category=ModelCategory.ENSEMBLE, priority=2,
            rationale='Robust to noise, handles imbalanced classes with class_weight',
            hyperparameters={'n_estimators': 100, 'class_weight': 'balanced' if is_imbalanced else None},
            estimated_training_time='10-30s', library='sklearn'
        ))

        if is_small:
            recs.append(ModelRecommendation(
                name='naive_bayes', category=ModelCategory.LINEAR, priority=3,
                rationale='Fast probabilistic baseline, great for text-like features',
                hyperparameters={}, estimated_training_time='< 1s', library='sklearn'
            ))
            recs.append(ModelRecommendation(
                name='knn', category=ModelCategory.LINEAR, priority=4,
                rationale='Instance-based, good for structured local patterns',
                hyperparameters={'n_neighbors': 5}, estimated_training_time='< 1s', library='sklearn'
            ))
            recs.append(ModelRecommendation(
                name='svm', category=ModelCategory.LINEAR, priority=5,
                rationale='Powerful for small, high-dimensional data',
                hyperparameters={'kernel': 'rbf', 'probability': True, 'C': 1.0},
                estimated_training_time='< 30s', library='sklearn'
            ))

        recs.append(ModelRecommendation(
            name='gradient_boosting', category=ModelCategory.ENSEMBLE, priority=6,
            rationale='Sequential boosting with high accuracy',
            hyperparameters={'n_estimators': 100, 'learning_rate': 0.1},
            estimated_training_time='20-60s', library='sklearn'
        ))

        if HAS_XGBOOST:
            recs.append(ModelRecommendation(
                name='xgboost', category=ModelCategory.ENSEMBLE, priority=7,
                rationale='Best-in-class gradient boosting, handles imbalance with scale_pos_weight',
                hyperparameters={'n_estimators': 100, 'learning_rate': 0.1, 'use_label_encoder': False},
                estimated_training_time='10-40s', library='xgboost'
            ))

        if HAS_LIGHTGBM:
            recs.append(ModelRecommendation(
                name='lightgbm', category=ModelCategory.ENSEMBLE, priority=8,
                rationale='Fastest gradient boosting for large datasets',
                hyperparameters={'n_estimators': 100, 'num_leaves': 31, 'verbose': -1},
                estimated_training_time='5-20s', library='lightgbm'
            ))

        if HAS_CATBOOST:
            recs.append(ModelRecommendation(
                name='catboost', category=ModelCategory.ENSEMBLE, priority=9,
                rationale='Native categorical feature support',
                hyperparameters={'iterations': 100, 'verbose': 0},
                estimated_training_time='15-45s', library='catboost'
            ))

        if include_ensembles:
            recs.append(ModelRecommendation(
                name='stacking_classifier', category=ModelCategory.ENSEMBLE, priority=10,
                rationale='Stacked ensemble maximizes classification accuracy',
                hyperparameters={'cv': 5}, estimated_training_time='2-10 min', library='sklearn'
            ))

        if include_dl and HAS_TORCH and not is_small:
            recs.append(ModelRecommendation(
                name='deep_mlp', category=ModelCategory.DEEP_LEARNING, priority=11,
                rationale='Deep neural net for complex classification',
                hyperparameters={'hidden_dim': 256, 'n_layers': 4, 'epochs': 100, 'dropout': 0.3},
                estimated_training_time='2-10 min', library='torch', requires_gpu=False
            ))
            recs.append(ModelRecommendation(
                name='attention_mlp', category=ModelCategory.DEEP_LEARNING, priority=12,
                rationale='Attention mechanism learns feature importance end-to-end',
                hyperparameters={'hidden_dim': 256, 'n_heads': 4, 'epochs': 100},
                estimated_training_time='3-12 min', library='torch', requires_gpu=False
            ))
            if n_classes > 2 and profile.n_features > 20:
                recs.append(ModelRecommendation(
                    name='ft_transformer', category=ModelCategory.DEEP_LEARNING, priority=13,
                    rationale='Feature tokenizer transformer - state-of-the-art for tabular data',
                    hyperparameters={'d_model': 64, 'n_heads': 4, 'n_layers': 3, 'epochs': 100},
                    estimated_training_time='5-15 min', library='torch', requires_gpu=False
                ))

        return recs

    # ─── Multi-Label ──────────────────────────────────────────────────────────

    def _recommend_multilabel(self, profile: DatasetProfile, budget: str,
                               include_dl: bool) -> List[ModelRecommendation]:
        from sklearn.multiclass import OneVsRestClassifier
        recs = [
            ModelRecommendation(
                name='random_forest', category=ModelCategory.ENSEMBLE, priority=1,
                rationale='Random forest natively supports multi-output',
                hyperparameters={'n_estimators': 100, 'n_jobs': -1},
                estimated_training_time='15-60s', library='sklearn'
            ),
            ModelRecommendation(
                name='extra_trees', category=ModelCategory.ENSEMBLE, priority=2,
                rationale='Faster alternative to RF for multilabel',
                hyperparameters={'n_estimators': 100, 'n_jobs': -1},
                estimated_training_time='10-40s', library='sklearn'
            ),
        ]
        if HAS_XGBOOST:
            recs.append(ModelRecommendation(
                name='xgboost', category=ModelCategory.ENSEMBLE, priority=3,
                rationale='XGBoost with multi-output wrapper',
                hyperparameters={'n_estimators': 100},
                estimated_training_time='20-60s', library='xgboost'
            ))
        if include_dl and HAS_TORCH:
            recs.append(ModelRecommendation(
                name='multilabel_net', category=ModelCategory.DEEP_LEARNING, priority=4,
                rationale='Sigmoid output network — treats each label independently',
                hyperparameters={'hidden_dim': 256, 'epochs': 100, 'dropout': 0.3},
                estimated_training_time='3-10 min', library='torch'
            ))
        return recs

    # ─── Clustering ───────────────────────────────────────────────────────────

    def _recommend_clustering(self, profile: DatasetProfile, budget: str) -> List[ModelRecommendation]:
        is_large = profile.n_samples > 50000
        recs = [
            ModelRecommendation(
                name='kmeans', category=ModelCategory.UNSUPERVISED, priority=1,
                rationale='Fast, scalable, good for convex clusters',
                hyperparameters={'n_clusters': 3, 'n_init': 10},
                estimated_training_time='< 30s', library='sklearn'
            ),
        ]
        if is_large:
            recs.append(ModelRecommendation(
                name='minibatch_kmeans', category=ModelCategory.UNSUPERVISED, priority=2,
                rationale='Mini-batch K-Means for very large datasets',
                hyperparameters={'n_clusters': 3, 'n_init': 5},
                estimated_training_time='< 10s', library='sklearn'
            ))
        else:
            recs.extend([
                ModelRecommendation(
                    name='dbscan', category=ModelCategory.UNSUPERVISED, priority=3,
                    rationale='Density-based, finds arbitrary shapes, detects noise',
                    hyperparameters={'eps': 0.5, 'min_samples': 5},
                    estimated_training_time='5-60s', library='sklearn'
                ),
                ModelRecommendation(
                    name='agglomerative', category=ModelCategory.UNSUPERVISED, priority=4,
                    rationale='Hierarchical clustering, no cluster count assumption',
                    hyperparameters={'n_clusters': 3, 'linkage': 'ward'},
                    estimated_training_time='< 30s', library='sklearn'
                ),
                ModelRecommendation(
                    name='gaussian_mixture', category=ModelCategory.UNSUPERVISED, priority=5,
                    rationale='Soft clustering with probabilistic membership',
                    hyperparameters={'n_components': 3},
                    estimated_training_time='< 30s', library='sklearn'
                ),
            ])
            if HAS_HDBSCAN:
                recs.append(ModelRecommendation(
                    name='hdbscan', category=ModelCategory.UNSUPERVISED, priority=6,
                    rationale='Hierarchical DBSCAN, robust to noise and varying density',
                    hyperparameters={'min_cluster_size': 5},
                    estimated_training_time='10-120s', library='hdbscan'
                ))
        return recs

    # ─── Dimensionality Reduction ─────────────────────────────────────────────

    def _recommend_dim_reduction(self, profile: DatasetProfile) -> List[ModelRecommendation]:
        recs = [
            ModelRecommendation(
                name='pca', category=ModelCategory.UNSUPERVISED, priority=1,
                rationale='Linear dimensionality reduction, fast and interpretable',
                hyperparameters={'n_components': 2},
                estimated_training_time='< 5s', library='sklearn'
            ),
            ModelRecommendation(
                name='tsne', category=ModelCategory.UNSUPERVISED, priority=2,
                rationale='Non-linear, best for visualization (2D/3D)',
                hyperparameters={'n_components': 2, 'perplexity': 30},
                estimated_training_time='1-10 min', library='sklearn'
            ),
            ModelRecommendation(
                name='kernel_pca', category=ModelCategory.UNSUPERVISED, priority=3,
                rationale='Non-linear kernel PCA for complex manifolds',
                hyperparameters={'n_components': 2, 'kernel': 'rbf'},
                estimated_training_time='30s-5min', library='sklearn'
            ),
        ]
        if HAS_UMAP:
            recs.insert(1, ModelRecommendation(
                name='umap', category=ModelCategory.UNSUPERVISED, priority=2,
                rationale='UMAP: faster than t-SNE, preserves global structure better',
                hyperparameters={'n_components': 2, 'n_neighbors': 15},
                estimated_training_time='< 2 min', library='umap'
            ))
        return recs

    # ─── Time-Series ─────────────────────────────────────────────────────────

    def _recommend_timeseries(self, profile: DatasetProfile, budget: str,
                               include_dl: bool) -> List[ModelRecommendation]:
        recs = []
        n = profile.n_samples

        if HAS_STATSMODELS:
            recs.append(ModelRecommendation(
                name='arima', category=ModelCategory.STATISTICAL, priority=1,
                rationale='Classic time-series model for stationary data',
                hyperparameters={'order': (1, 1, 1)},
                estimated_training_time='< 30s', library='statsmodels'
            ))
            recs.append(ModelRecommendation(
                name='exponential_smoothing', category=ModelCategory.STATISTICAL, priority=2,
                rationale='Holt-Winters for trend + seasonal data',
                hyperparameters={'trend': 'add', 'seasonal': 'add', 'seasonal_periods': 12},
                estimated_training_time='< 10s', library='statsmodels'
            ))
            if n > 1000:
                recs.append(ModelRecommendation(
                    name='sarima', category=ModelCategory.STATISTICAL, priority=3,
                    rationale='Seasonal ARIMA for multi-seasonal patterns',
                    hyperparameters={'order': (1, 1, 1), 'seasonal_order': (1, 1, 1, 12)},
                    estimated_training_time='30-120s', library='statsmodels'
                ))

        if HAS_PROPHET:
            recs.append(ModelRecommendation(
                name='prophet', category=ModelCategory.STATISTICAL, priority=4,
                rationale='Facebook Prophet — robust to outliers, easy to configure',
                hyperparameters={'yearly_seasonality': True, 'weekly_seasonality': True},
                estimated_training_time='30-90s', library='prophet'
            ))

        # ML-based
        recs.append(ModelRecommendation(
            name='gb_forecaster', category=ModelCategory.ENSEMBLE, priority=5,
            rationale='Gradient boosting with lag features for non-linear patterns',
            hyperparameters={'lags': 24}, estimated_training_time='10-30s', library='sklearn'
        ))
        if HAS_XGBOOST:
            recs.append(ModelRecommendation(
                name='xgboost_forecaster', category=ModelCategory.ENSEMBLE, priority=6,
                rationale='XGBoost with lag features, best for complex non-linear forecasting',
                hyperparameters={'lags': 24}, estimated_training_time='10-30s', library='xgboost'
            ))
        if HAS_LIGHTGBM:
            recs.append(ModelRecommendation(
                name='lightgbm_forecaster', category=ModelCategory.ENSEMBLE, priority=7,
                rationale='Fastest gradient boosting forecaster',
                hyperparameters={'lags': 24}, estimated_training_time='5-20s', library='lightgbm'
            ))

        # DL-based
        if include_dl and HAS_TORCH and n >= 200:
            recs.append(ModelRecommendation(
                name='lstm_forecaster', category=ModelCategory.DEEP_LEARNING, priority=8,
                rationale='LSTM memory architecture — captures long-range temporal dependencies',
                hyperparameters={'lags': 24, 'hidden_dim': 64, 'epochs': 50},
                estimated_training_time='2-10 min', library='torch'
            ))
            recs.append(ModelRecommendation(
                name='gru_forecaster', category=ModelCategory.DEEP_LEARNING, priority=9,
                rationale='GRU — lighter than LSTM with comparable accuracy',
                hyperparameters={'lags': 24, 'hidden_dim': 64, 'epochs': 50},
                estimated_training_time='2-8 min', library='torch'
            ))
            recs.append(ModelRecommendation(
                name='transformer_forecaster', category=ModelCategory.DEEP_LEARNING, priority=10,
                rationale='Transformer with multi-head attention for complex temporal patterns',
                hyperparameters={'lags': 24, 'd_model': 64, 'n_heads': 4, 'epochs': 50},
                estimated_training_time='3-12 min', library='torch'
            ))

        return recs

    # ─── NLP ─────────────────────────────────────────────────────────────────

    def _recommend_nlp(self, profile: DatasetProfile, budget: str,
                        include_dl: bool) -> List[ModelRecommendation]:
        recs = [
            ModelRecommendation(
                name='tfidf_logreg', category=ModelCategory.NLP, priority=1,
                rationale='TF-IDF + LogReg baseline — fast, interpretable',
                hyperparameters={'max_features': 20000, 'C': 1.0},
                estimated_training_time='< 30s', library='sklearn'
            ),
        ]
        if include_dl and HAS_TORCH:
            recs.append(ModelRecommendation(
                name='lstm_text', category=ModelCategory.NLP, priority=2,
                rationale='LSTM text classifier with learned embeddings',
                hyperparameters={'embed_dim': 128, 'hidden_dim': 256, 'epochs': 20},
                estimated_training_time='2-10 min', library='torch'
            ))
            recs.append(ModelRecommendation(
                name='bilstm_text', category=ModelCategory.NLP, priority=3,
                rationale='Bidirectional LSTM — captures left and right context',
                hyperparameters={'embed_dim': 128, 'hidden_dim': 256, 'epochs': 20},
                estimated_training_time='3-12 min', library='torch'
            ))
            recs.append(ModelRecommendation(
                name='transformer_text', category=ModelCategory.NLP, priority=4,
                rationale='Transformer encoder with self-attention for text classification',
                hyperparameters={'embed_dim': 128, 'n_heads': 4, 'n_layers': 3, 'epochs': 20},
                estimated_training_time='5-20 min', library='torch'
            ))
        if include_dl and HAS_TRANSFORMERS and HAS_TORCH:
            recs.append(ModelRecommendation(
                name='distilbert', category=ModelCategory.NLP, priority=5,
                rationale='DistilBERT fine-tuning — 97% BERT accuracy at 60% size',
                hyperparameters={'epochs': 3, 'lr': 2e-5, 'batch_size': 16},
                estimated_training_time='10-30 min', library='transformers', requires_gpu=False
            ))
            recs.append(ModelRecommendation(
                name='bert', category=ModelCategory.NLP, priority=6,
                rationale='Full BERT fine-tuning — highest accuracy for NLP classification',
                hyperparameters={'epochs': 3, 'lr': 2e-5, 'batch_size': 16},
                estimated_training_time='20-60 min', library='transformers', requires_gpu=True
            ))
        return recs

    # ─── Computer Vision ──────────────────────────────────────────────────────

    def _recommend_cv(self, profile: DatasetProfile, budget: str,
                      include_dl: bool) -> List[ModelRecommendation]:
        recs = []
        if not HAS_TORCH:
            self.logger.warning("PyTorch not available — cannot recommend CV models")
            return recs

        recs.append(ModelRecommendation(
            name='simple_cnn', category=ModelCategory.COMPUTER_VISION, priority=1,
            rationale='Lightweight CNN — fast training, good for small datasets',
            hyperparameters={'input_channels': 3, 'epochs': 50},
            estimated_training_time='5-20 min', library='torch'
        ))
        recs.append(ModelRecommendation(
            name='resnet18', category=ModelCategory.COMPUTER_VISION, priority=2,
            rationale='ResNet-18 — standard deep learning baseline for image classification',
            hyperparameters={'pretrained': True, 'epochs': 30},
            estimated_training_time='10-60 min', library='torch/torchvision'
        ))
        recs.append(ModelRecommendation(
            name='densenet121', category=ModelCategory.COMPUTER_VISION, priority=3,
            rationale='DenseNet-121 — dense connections improve gradient flow',
            hyperparameters={'pretrained': True, 'epochs': 30},
            estimated_training_time='15-60 min', library='torch/torchvision'
        ))
        recs.append(ModelRecommendation(
            name='efficientnet_b0', category=ModelCategory.COMPUTER_VISION, priority=4,
            rationale='EfficientNet-B0 — compound scaling for best accuracy/compute tradeoff',
            hyperparameters={'pretrained': True, 'epochs': 30},
            estimated_training_time='10-50 min', library='torch/torchvision', requires_gpu=True
        ))
        recs.append(ModelRecommendation(
            name='vit', category=ModelCategory.COMPUTER_VISION, priority=5,
            rationale='Vision Transformer — attention-based state-of-the-art',
            hyperparameters={'image_size': 32, 'patch_size': 4, 'd_model': 128, 'epochs': 50},
            estimated_training_time='20-90 min', library='torch', requires_gpu=True
        ))
        return recs

    # ─── Tabular DL ───────────────────────────────────────────────────────────

    def _recommend_tabular_dl(self, profile: DatasetProfile, budget: str) -> List[ModelRecommendation]:
        if not HAS_TORCH:
            return []
        recs = [
            ModelRecommendation(
                name='simple_mlp', category=ModelCategory.DEEP_LEARNING, priority=1,
                rationale='Basic MLP — fastest deep learning baseline for tabular data',
                hyperparameters={'hidden_dim': 128, 'epochs': 50},
                estimated_training_time='1-3 min', library='torch'
            ),
            ModelRecommendation(
                name='tabnet', category=ModelCategory.DEEP_LEARNING, priority=2,
                rationale='TabNet — attention-based sequential attention for tabular data',
                hyperparameters={'n_steps': 3, 'epochs': 100},
                estimated_training_time='2-8 min', library='torch'
            ),
            ModelRecommendation(
                name='ft_transformer', category=ModelCategory.DEEP_LEARNING, priority=3,
                rationale='Feature Tokenizer + Transformer — leading tabular DL architecture',
                hyperparameters={'d_model': 64, 'n_heads': 4, 'n_layers': 3, 'epochs': 100},
                estimated_training_time='3-12 min', library='torch'
            ),
            ModelRecommendation(
                name='tab_transformer', category=ModelCategory.DEEP_LEARNING, priority=4,
                rationale='TabTransformer — transformer on categorical + MLP on numeric',
                hyperparameters={'d_model': 64, 'n_heads': 4, 'epochs': 100},
                estimated_training_time='3-12 min', library='torch'
            ),
            ModelRecommendation(
                name='residual_mlp', category=ModelCategory.DEEP_LEARNING, priority=5,
                rationale='Deep MLP with residual skip connections',
                hyperparameters={'hidden_dim': 256, 'n_blocks': 4, 'epochs': 100},
                estimated_training_time='2-8 min', library='torch'
            ),
        ]
        return recs

    # ─── Helpers ─────────────────────────────────────────────────────────────

    def _log_profile(self, profile: DatasetProfile, task_type: TaskType):
        self.logger.info(f"\n{'='*60}")
        self.logger.info(f"  Routing: {task_type.value}")
        self.logger.info(f"  Samples: {profile.n_samples:,}  |  Features: {profile.n_features}")
        self.logger.info(f"  Complexity: {profile.complexity.value}")
        self.logger.info(f"  Data Type: {profile.detected_data_type.value}")
        self.logger.info(f"  Missing: {profile.missing_percentage:.1f}%")
        if profile.class_imbalance_ratio:
            self.logger.info(f"  Class Imbalance: {profile.class_imbalance_ratio:.1f}x")
        self.logger.info(f"{'='*60}")

    def _log_recommendations(self, recs: List[ModelRecommendation]):
        self.logger.info(f"\n  [REPORT] Top {len(recs)} Recommended Models:")
        for i, r in enumerate(recs, 1):
            gpu = " [GPU]" if r.requires_gpu else ""
            self.logger.info(f"    {i:2d}. {r.name:<30} ({r.category.value}){gpu}")
            self.logger.info(f"         -> {r.rationale}")
        print()
