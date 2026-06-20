"""
AutoML Traditional ML Models - Regression, Classification, Clustering, Dimensionality Reduction
Extended with Stacking/Voting ensembles, RFE, and complete model coverage
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional, Tuple
from abc import ABC, abstractmethod
import warnings

from sklearn.linear_model import (
    LinearRegression, Ridge, Lasso, ElasticNet, BayesianRidge,
    HuberRegressor, SGDRegressor, PassiveAggressiveRegressor,
    LogisticRegression, SGDClassifier, Perceptron, PassiveAggressiveClassifier
)
from sklearn.ensemble import (
    RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor,
    HistGradientBoostingRegressor, AdaBoostRegressor, VotingRegressor, StackingRegressor,
    RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier,
    HistGradientBoostingClassifier, AdaBoostClassifier, VotingClassifier, StackingClassifier
)
from sklearn.svm import SVC, SVR, LinearSVC, LinearSVR
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.naive_bayes import GaussianNB, MultinomialNB, BernoulliNB
from sklearn.gaussian_process import GaussianProcessClassifier, GaussianProcessRegressor

# Clustering
from sklearn.cluster import (
    KMeans, MiniBatchKMeans, DBSCAN, AgglomerativeClustering,
    SpectralClustering, Birch
)
from sklearn.mixture import GaussianMixture

# Dimensionality Reduction
from sklearn.decomposition import (
    PCA, IncrementalPCA, KernelPCA, TruncatedSVD, FastICA
)
from sklearn.manifold import TSNE
from sklearn.feature_selection import (
    SelectKBest, f_classif, f_regression, mutual_info_classif,
    RFE, RFECV
)
from sklearn.pipeline import Pipeline

# Optional libraries
try:
    import xgboost as xgb
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False

try:
    import lightgbm as lgb
    HAS_LIGHTGBM = True
except ImportError:
    HAS_LIGHTGBM = False

try:
    import catboost as cb
    HAS_CATBOOST = True
except ImportError:
    HAS_CATBOOST = False

try:
    from umap import UMAP
    HAS_UMAP = True
except ImportError:
    HAS_UMAP = False

try:
    from hdbscan import HDBSCAN
    HAS_HDBSCAN = True
except ImportError:
    HAS_HDBSCAN = False

warnings.filterwarnings('ignore')


# ==================== REGRESSION MODELS ====================

class RegressionModelFactory:
    """Factory for creating regression models."""

    @staticmethod
    def get_simple_models() -> Dict[str, Any]:
        """Get regression models for simple/small datasets."""
        return {
            'linear_regression': LinearRegression(),
            'ridge_regression': Ridge(alpha=1.0, random_state=42),
            'lasso_regression': Lasso(alpha=1.0, random_state=42, max_iter=2000),
            'elasticnet': ElasticNet(alpha=1.0, l1_ratio=0.5, random_state=42, max_iter=2000),
            'bayesian_ridge': BayesianRidge(),
            'huber_regressor': HuberRegressor(epsilon=1.35, max_iter=2000),
            'sgd_regressor': SGDRegressor(loss='squared_error', random_state=42, max_iter=2000),
            'passive_aggressive': PassiveAggressiveRegressor(random_state=42, max_iter=2000),
        }

    @staticmethod
    def get_complex_models() -> Dict[str, Any]:
        """Get regression models for large/complex datasets."""
        models: Dict[str, Any] = {
            'random_forest': RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
            'extra_trees': ExtraTreesRegressor(n_estimators=100, random_state=42, n_jobs=-1),
            'gradient_boosting': GradientBoostingRegressor(n_estimators=100, random_state=42),
            'hist_gradient_boosting': HistGradientBoostingRegressor(max_iter=100, random_state=42),
            'adaboost': AdaBoostRegressor(n_estimators=50, random_state=42),
        }

        if HAS_XGBOOST:
            models['xgboost'] = xgb.XGBRegressor(
                n_estimators=100, random_state=42, tree_method='hist',
                device='cpu', verbosity=0
            )

        if HAS_LIGHTGBM:
            models['lightgbm'] = lgb.LGBMRegressor(
                n_estimators=100, random_state=42, verbose=-1
            )

        if HAS_CATBOOST:
            models['catboost'] = cb.CatBoostRegressor(
                iterations=100, random_state=42, verbose=0
            )

        return models

    @staticmethod
    def get_ensemble_models() -> Dict[str, Any]:
        """Get stacking and voting ensemble regression models."""
        base = [
            ('rf', RandomForestRegressor(n_estimators=50, random_state=42, n_jobs=-1)),
            ('gb', GradientBoostingRegressor(n_estimators=50, random_state=42)),
            ('ridge', Ridge(alpha=1.0, random_state=42)),
        ]

        if HAS_XGBOOST:
            base.append(('xgb', xgb.XGBRegressor(n_estimators=50, random_state=42, verbosity=0)))

        models: Dict[str, Any] = {
            'voting_regressor': VotingRegressor(estimators=base[:3]),
            'stacking_regressor': StackingRegressor(
                estimators=base[:3],
                final_estimator=Ridge(alpha=1.0),
                cv=5
            ),
        }
        return models

    @staticmethod
    def get_all_models() -> Dict[str, Any]:
        """Get all available regression models."""
        models = RegressionModelFactory.get_simple_models()
        models.update(RegressionModelFactory.get_complex_models())
        models.update(RegressionModelFactory.get_ensemble_models())
        models.update({
            'svr': SVR(kernel='rbf'),
            'linear_svr': LinearSVR(random_state=42, max_iter=5000),
            'knn_regressor': KNeighborsRegressor(n_neighbors=5, n_jobs=-1),
            'decision_tree': DecisionTreeRegressor(random_state=42),
            'gaussian_process': GaussianProcessRegressor(random_state=42),
        })
        return models

    @staticmethod
    def get_available_model_names() -> Dict[str, List[str]]:
        """Return categorized list of available model names."""
        simple = list(RegressionModelFactory.get_simple_models().keys())
        complex_ = list(RegressionModelFactory.get_complex_models().keys())
        ensembles = list(RegressionModelFactory.get_ensemble_models().keys())
        return {'simple': simple, 'complex': complex_, 'ensemble': ensembles}


# ==================== CLASSIFICATION MODELS ====================

class ClassificationModelFactory:
    """Factory for creating classification models."""

    @staticmethod
    def get_simple_models() -> Dict[str, Any]:
        """Get classification models for simple/small datasets."""
        return {
            'logistic_regression': LogisticRegression(random_state=42, max_iter=2000, n_jobs=-1),
            'naive_bayes': GaussianNB(),
            'knn': KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
            'decision_tree': DecisionTreeClassifier(random_state=42),
            'linear_svm': LinearSVC(random_state=42, max_iter=5000),
            'sgd_classifier': SGDClassifier(loss='log_loss', random_state=42, max_iter=2000, n_jobs=-1),
            'perceptron': Perceptron(random_state=42, max_iter=2000, n_jobs=-1),
            'passive_aggressive': PassiveAggressiveClassifier(random_state=42, max_iter=2000, n_jobs=-1),
        }

    @staticmethod
    def get_complex_models() -> Dict[str, Any]:
        """Get classification models for large/complex datasets."""
        models: Dict[str, Any] = {
            'random_forest': RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
            'extra_trees': ExtraTreesClassifier(n_estimators=100, random_state=42, n_jobs=-1),
            'gradient_boosting': GradientBoostingClassifier(n_estimators=100, random_state=42),
            'hist_gradient_boosting': HistGradientBoostingClassifier(max_iter=100, random_state=42),
            'adaboost': AdaBoostClassifier(n_estimators=50, random_state=42),
            'svm': SVC(kernel='rbf', probability=True, random_state=42),
        }

        if HAS_XGBOOST:
            models['xgboost'] = xgb.XGBClassifier(
                n_estimators=100, random_state=42, tree_method='hist',
                device='cpu', eval_metric='logloss', verbosity=0
            )

        if HAS_LIGHTGBM:
            models['lightgbm'] = lgb.LGBMClassifier(
                n_estimators=100, random_state=42, verbose=-1
            )

        if HAS_CATBOOST:
            models['catboost'] = cb.CatBoostClassifier(
                iterations=100, random_state=42, verbose=0
            )

        return models

    @staticmethod
    def get_ensemble_models() -> Dict[str, Any]:
        """Get stacking and voting ensemble classification models."""
        base = [
            ('rf', RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1)),
            ('gb', GradientBoostingClassifier(n_estimators=50, random_state=42)),
            ('lr', LogisticRegression(random_state=42, max_iter=1000)),
        ]

        if HAS_XGBOOST:
            base.append(('xgb', xgb.XGBClassifier(
                n_estimators=50, random_state=42, verbosity=0, eval_metric='logloss'
            )))

        models: Dict[str, Any] = {
            'voting_classifier_soft': VotingClassifier(estimators=base[:3], voting='soft'),
            'voting_classifier_hard': VotingClassifier(estimators=base[:3], voting='hard'),
            'stacking_classifier': StackingClassifier(
                estimators=base[:3],
                final_estimator=LogisticRegression(random_state=42, max_iter=1000),
                cv=5,
                n_jobs=-1
            ),
        }
        return models

    @staticmethod
    def get_all_models() -> Dict[str, Any]:
        """Get all available classification models."""
        models = ClassificationModelFactory.get_simple_models()
        models.update(ClassificationModelFactory.get_complex_models())
        models.update(ClassificationModelFactory.get_ensemble_models())
        models.update({
            'gaussian_process': GaussianProcessClassifier(random_state=42, n_jobs=-1),
        })
        return models

    @staticmethod
    def get_available_model_names() -> Dict[str, List[str]]:
        """Return categorized list of available model names."""
        simple = list(ClassificationModelFactory.get_simple_models().keys())
        complex_ = list(ClassificationModelFactory.get_complex_models().keys())
        ensembles = list(ClassificationModelFactory.get_ensemble_models().keys())
        return {'simple': simple, 'complex': complex_, 'ensemble': ensembles}


# ==================== CLUSTERING MODELS ====================

class ClusteringModelFactory:
    """Factory for creating clustering models."""

    @staticmethod
    def get_all_models(n_clusters: int = 3) -> Dict[str, Any]:
        """Get all available clustering models."""
        models: Dict[str, Any] = {
            'kmeans': KMeans(n_clusters=n_clusters, random_state=42, n_init=10),
            'minibatch_kmeans': MiniBatchKMeans(n_clusters=n_clusters, random_state=42, n_init=10),
            'dbscan': DBSCAN(eps=0.5, min_samples=5),
            'agglomerative': AgglomerativeClustering(n_clusters=n_clusters),
            'spectral': SpectralClustering(n_clusters=n_clusters, random_state=42, n_jobs=-1),
            'gaussian_mixture': GaussianMixture(n_components=n_clusters, random_state=42),
            'birch': Birch(n_clusters=n_clusters),
        }

        if HAS_HDBSCAN:
            models['hdbscan'] = HDBSCAN(min_cluster_size=5)

        return models

    @staticmethod
    def get_fast_models(n_clusters: int = 3) -> Dict[str, Any]:
        """Get fast clustering models for large datasets."""
        return {
            'kmeans': KMeans(n_clusters=n_clusters, random_state=42, n_init=5),
            'minibatch_kmeans': MiniBatchKMeans(n_clusters=n_clusters, random_state=42),
            'birch': Birch(n_clusters=n_clusters),
        }


# ==================== DIMENSIONALITY REDUCTION ====================

class DimensionalityReductionFactory:
    """Factory for dimensionality reduction models."""

    @staticmethod
    def get_all_models(n_components: int = 2) -> Dict[str, Any]:
        """Get all available dimensionality reduction models."""
        models: Dict[str, Any] = {
            'pca': PCA(n_components=n_components, random_state=42),
            'incremental_pca': IncrementalPCA(n_components=n_components),
            'kernel_pca': KernelPCA(n_components=n_components, random_state=42, kernel='rbf'),
            'truncated_svd': TruncatedSVD(n_components=n_components, random_state=42),
            'fastica': FastICA(n_components=n_components, random_state=42, max_iter=1000),
            'tsne': TSNE(n_components=n_components, random_state=42, perplexity=30, n_jobs=-1),
        }

        if HAS_UMAP:
            models['umap'] = UMAP(n_components=n_components, random_state=42)

        return models

    @staticmethod
    def get_fast_models(n_components: int = 2) -> Dict[str, Any]:
        """Get fast dimensionality reduction models."""
        models: Dict[str, Any] = {
            'pca': PCA(n_components=n_components, random_state=42),
            'truncated_svd': TruncatedSVD(n_components=n_components, random_state=42),
        }
        if HAS_UMAP:
            models['umap'] = UMAP(n_components=n_components, random_state=42)
        return models


# ==================== FEATURE SELECTION ====================

class FeatureSelectionFactory:
    """Factory for feature selection models."""

    @staticmethod
    def select_best_regression_features(X: np.ndarray, y: np.ndarray, k: int = 10) -> Tuple[np.ndarray, np.ndarray]:
        """Select best k features for regression using f-score."""
        k = min(k, X.shape[1])
        selector = SelectKBest(score_func=f_regression, k=k)
        X_new = selector.fit_transform(X, y)
        selected = selector.get_support(indices=True)
        return X_new, selected

    @staticmethod
    def select_best_classification_features(X: np.ndarray, y: np.ndarray, k: int = 10) -> Tuple[np.ndarray, np.ndarray]:
        """Select best k features for classification using f-score."""
        k = min(k, X.shape[1])
        selector = SelectKBest(score_func=f_classif, k=k)
        X_new = selector.fit_transform(X, y)
        selected = selector.get_support(indices=True)
        return X_new, selected

    @staticmethod
    def select_mutual_information_features(X: np.ndarray, y: np.ndarray, k: int = 10,
                                          classification: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        """Select best k features using mutual information."""
        k = min(k, X.shape[1])
        score_func = mutual_info_classif if classification else f_regression
        selector = SelectKBest(score_func=score_func, k=k)
        X_new = selector.fit_transform(X, y)
        selected = selector.get_support(indices=True)
        return X_new, selected

    @staticmethod
    def rfe_selection(X: np.ndarray, y: np.ndarray, n_features: int = 10,
                      task: str = 'classification') -> Tuple[np.ndarray, np.ndarray]:
        """Recursive Feature Elimination."""
        n_features = min(n_features, X.shape[1])
        if task == 'classification':
            estimator = RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1)
        else:
            estimator = RandomForestRegressor(n_estimators=50, random_state=42, n_jobs=-1)

        selector = RFE(estimator=estimator, n_features_to_select=n_features, step=1)
        X_new = selector.fit_transform(X, y)
        selected = selector.get_support(indices=True)
        return X_new, selected


# ==================== MODEL WRAPPER ====================

class ModelWrapper:
    """Wrapper for models with a unified interface."""

    def __init__(self, model: Any, model_type: str, task_type: str = ''):
        self.model = model
        self.model_type = model_type
        self.task_type = task_type
        self.is_fitted = False
        self.training_score_: Optional[float] = None

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None, **kwargs) -> 'ModelWrapper':
        """Fit the model."""
        if y is not None:
            self.model.fit(X, y, **kwargs)
        else:
            self.model.fit(X, **kwargs)
        self.is_fitted = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")
        return self.model.predict(X)

    def predict_proba(self, X: np.ndarray) -> Optional[np.ndarray]:
        """Predict probabilities (if supported)."""
        if hasattr(self.model, 'predict_proba'):
            return self.model.predict_proba(X)
        return None

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Compute score."""
        if hasattr(self.model, 'score'):
            return float(self.model.score(X, y))
        return 0.0

    def get_feature_importance(self) -> Optional[np.ndarray]:
        """Get feature importance if available."""
        if hasattr(self.model, 'feature_importances_'):
            return self.model.feature_importances_
        if hasattr(self.model, 'coef_'):
            coef = self.model.coef_
            return np.abs(coef).mean(axis=0) if coef.ndim > 1 else np.abs(coef)
        return None

    def get_params(self) -> Dict[str, Any]:
        """Get model parameters."""
        if hasattr(self.model, 'get_params'):
            return self.model.get_params()
        return {}

    def __repr__(self) -> str:
        return f"ModelWrapper(model={self.model_type}, fitted={self.is_fitted})"


# ==================== CAPABILITY REGISTRY ====================

AVAILABLE_LIBRARIES = {
    'xgboost': HAS_XGBOOST,
    'lightgbm': HAS_LIGHTGBM,
    'catboost': HAS_CATBOOST,
    'umap': HAS_UMAP,
    'hdbscan': HAS_HDBSCAN,
}


def get_capability_summary() -> str:
    """Return a summary of available ML libraries."""
    lines = ["=== Available ML Libraries ==="]
    for lib, available in AVAILABLE_LIBRARIES.items():
        status = "OK" if available else "X"
        lines.append(f"  [{status}] {lib}")
    return "\n".join(lines)
