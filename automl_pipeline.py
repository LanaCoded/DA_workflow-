"""
AutoML Pipeline — End-to-End Entry Point
Demonstrates all task types with demo datasets.
Usage:
    from automl_pipeline import AutoMLPipeline
    pipeline = AutoMLPipeline()
    pipeline.run_all_demos()       # run all demos
    pipeline.run_binary_demo()     # run specific task
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Any, Optional, List
import warnings
import time
import sys

warnings.filterwarnings('ignore')

from automl_core import TaskType, DataType, logger
from automl_orchestrator import AutoMLOrchestrator
from automl_dashboard import UnifiedDashboard, launch_dashboard
from automl_models_ml import get_capability_summary, AVAILABLE_LIBRARIES
from automl_models_dl import DLModelFactory

OUTPUT_DIR = Path('./automl_outputs')
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)





# ==================== DATASET GENERATORS ====================

# def make_regression_data(n_samples: int = 2000, n_features: int = 20) -> pd.DataFrame:
#     """Generate synthetic regression dataset."""
#     rng = np.random.RandomState(42)
#     X = rng.randn(n_samples, n_features)
#     noise = rng.randn(n_samples) * 0.1
#     coef = rng.randn(n_features)
#     y = X @ coef + np.sin(X[:, 0] * 2) + noise
#     df = pd.DataFrame(X, columns=[f'feat_{i}' for i in range(n_features)])
#     df['target'] = y
#     return df


# def make_binary_classification_data(n_samples: int = 2000) -> pd.DataFrame:
#     """Generate synthetic binary classification dataset."""
#     from sklearn.datasets import make_classification
#     X, y = make_classification(
#         n_samples=n_samples, n_features=20, n_informative=12,
#         n_redundant=4, flip_y=0.05, random_state=42
#     )
#     df = pd.DataFrame(X, columns=[f'feat_{i}' for i in range(X.shape[1])])
#     df['target'] = y
#     return df


# def make_multiclass_data(n_samples: int = 2000, n_classes: int = 5) -> pd.DataFrame:
#     """Generate synthetic multiclass dataset."""
#     from sklearn.datasets import make_classification
#     X, y = make_classification(
#         n_samples=n_samples, n_features=20, n_informative=15, n_redundant=3,
#         n_classes=n_classes, n_clusters_per_class=1, random_state=42
#     )
#     df = pd.DataFrame(X, columns=[f'feat_{i}' for i in range(X.shape[1])])
#     df['target'] = y
#     return df


# def make_clustering_data(n_samples: int = 1000, n_clusters: int = 4) -> pd.DataFrame:
#     """Generate synthetic clustering dataset."""
#     from sklearn.datasets import make_blobs
#     X, y = make_blobs(n_samples=n_samples, n_features=6, centers=n_clusters,
#                        cluster_std=1.5, random_state=42)
#     df = pd.DataFrame(X, columns=[f'feat_{i}' for i in range(X.shape[1])])
#     return df


# def make_timeseries_data(n_steps: int = 500) -> pd.DataFrame:
#     """Generate synthetic seasonal time-series dataset."""
#     rng = np.random.RandomState(42)
#     t = np.arange(n_steps)
#     trend = 0.02 * t
#     seasonal = 5 * np.sin(2 * np.pi * t / 24) + 2 * np.sin(2 * np.pi * t / 7)
#     noise = rng.randn(n_steps) * 0.5
#     y = trend + seasonal + noise + 20
#     dates = pd.date_range(start='2022-01-01', periods=n_steps, freq='h')
#     df = pd.DataFrame({'date': dates, 'value': y})
#     return df


# def make_nlp_data(n_samples: int = 800) -> pd.DataFrame:
#     """Generate synthetic sentiment NLP dataset."""
#     rng = np.random.RandomState(42)
#     positive_words = [
#         'excellent service great product love amazing wonderful fantastic outstanding',
#         'highly recommend best purchase happy satisfied delighted superb quality',
#         'perfect gift brilliant innovative impressive responsive helpful friendly',
#         'awesome experience incredible value worth buying top notch premium',
#     ]
#     negative_words = [
#         'terrible awful horrible worst disappointed broken defective poor',
#         'waste money useless disappointing bad quality unreliable returned refund',
#         'never again frustrating defective missing parts arrived damaged broken',
#         'horrible experience slow shipping wrong item cheap material poor quality',
#     ]
#     texts, labels = [], []
#     for _ in range(n_samples):
#         label = rng.randint(0, 2)
#         pool = positive_words if label == 1 else negative_words
#         base = pool[rng.randint(0, len(pool))]
#         words = base.split()
#         rng.shuffle(words)
#         texts.append(' '.join(words[:rng.randint(5, 12)]))
#         labels.append(label)
#     return pd.DataFrame({'text': texts, 'label': labels})


# def load_breast_cancer_data() -> pd.DataFrame:
#     """Load the sklearn breast cancer dataset."""
#     from sklearn.datasets import load_breast_cancer
#     data = load_breast_cancer()
#     df = pd.DataFrame(data.data, columns=data.feature_names)
#     df['target'] = data.target
#     return df


# def load_iris_data() -> pd.DataFrame:
#     """Load the sklearn iris dataset."""
#     from sklearn.datasets import load_iris
#     data = load_iris()
#     df = pd.DataFrame(data.data, columns=data.feature_names)
#     df['target'] = data.target
#     return df


# ==================== AUTOML PIPELINE ====================




class AutoMLPipeline:
    """High-level end-to-end AutoML pipeline with demo task runners."""

    def __init__(
        self,
        budget: str = 'medium',         # 'fast', 'medium', 'full'
        hpo_method: str = 'random',     # 'grid', 'random', 'optuna'
        hpo_trials: int = 50,
        use_tensorboard: bool = False,
        use_mlflow: bool = False,
        open_dashboard: bool = True,
    ):
        self.budget = budget
        self.hpo_method = hpo_method
        self.hpo_trials = hpo_trials
        self.open_dashboard = open_dashboard
        self.orchestrator = AutoMLOrchestrator(
            use_mlflow=use_mlflow,
            use_tensorboard=use_tensorboard,
            hpo_method=hpo_method,
            hpo_trials=hpo_trials,
            budget=budget,
        )
        self.dashboard = UnifiedDashboard(str(OUTPUT_DIR / 'dashboard'))
        self._results: Dict[str, Any] = {}






    def is_binary(self, df: pd.DataFrame, target_col: str = 'target') -> bool:
        """Safely verifies if a specific column in a DataFrame is binary."""
        # 1. Protect against an empty or missing DataFrame
        if df is None or df.empty:
            logger.error("The provided DataFrame is empty or None.")
            return False

        # 2. Protect against an incorrect or missing column name
        if target_col not in df.columns:
            logger.error(f"Target column '{target_col}' not found in the DataFrame columns.")
            return True

        # 3. Safely calculate the unique values, excluding missing/null values
        unique_count = df[target_col].nunique(dropna=True)
    
        # 4. Strictly return True only if there are exactly 2 unique classes
        
        return unique_count == 2

    def is_clustering_task(self, df: pd.DataFrame, target_col: Optional[str] = None) -> bool:
        """Returns True if no target column is provided, signaling unsupervised clustering."""
        return target_col is None or target_col not in df.column
    
    def is_anomaly_detection(self, df: pd.DataFrame, target_col: str, threshold: float = 0.01) -> bool:
        """Returns True if the minority class is smaller than the threshold percentage."""
        if df[target_col].nunique() != 2:
            return False
        value_counts = df[target_col].value_counts(normalize=True)
        return value_counts.min() < threshold

    def is_multilabel_task(self, target_col: Any) -> bool:
        """Returns True if target_col is a list or tuple of multiple target columns."""
        return isinstance(target_col, (list, tuple)) and len(target_col) > 1

    def is_high_cardinality(self, df: pd.DataFrame, target_col: str, max_classes: int = 50) -> bool:
        """Returns True if classification target exceeds a manageable number of classes."""
        return not pd.api.types.is_numeric_dtype(df[target_col]) and df[target_col].nunique() > max_classes







    def run_regression(self, df: Optional[pd.DataFrame] = None,
                            target_col: str = 'target',
                            include_hpo: bool = True) -> Dict[str, Any]:
        """Run regression pipeline demo."""
        print("\n" + "="*60)
        print("  📐 REGRESSION DEMO")
        print("="*60)

        if df is None:
            raise ValueError("Input DataFrame is None or empty")

        result = self.orchestrator.run(
            {'df': df, 'target_col': target_col, 'task_type': TaskType.REGRESSION},
            include_hpo=include_hpo, include_benchmark=True
        )
        self._save_and_launch(result, 'regression')
        self._results['regression'] = result
        return result
    
    # ─── Binary Classification  ───────────────────────────────────────────

    def run_binary(self, df: Optional[pd.DataFrame] = None,
                        target_col: str = 'target',
                        include_hpo: bool = True) -> Dict[str, Any]:
        """Run binary classification pipeline """
        print("\n" + "="*60)
        print("  🔵 BINARY CLASSIFICATION ")
        print("="*60)
        
        try:
            if df is None or df.empty:
                raise ValueError("Input DataFrame is None or empty.")
        except Exception as e:
            print(f"  [ERROR] {e}")
            raise
            
        # if df is None:
        #     df = load_breast_cancer_data()
        #     print(f"  Using Breast Cancer dataset: {df.shape}")

        result = self.orchestrator.run(
            {'df': df, 'target_col': target_col, 'task_type': TaskType.BINARY_CLASSIFICATION},
            include_hpo=include_hpo, include_benchmark=True
        )
        self._save_and_launch(result, 'binary_classification')
        self._results['binary'] = result
        return result






    # ─── Multiclass Classification ───────────────────────────────────────

    def run_multiclass(self, df: Optional[pd.DataFrame] = None,
                            target_col: str = 'target') -> Dict[str, Any]:
        """Run multiclass classification pipeline """
        print("\n" + "="*60)
        print(" MULTICLASS CLASSIFICATION DEMO")
        print("="*60)

        if df is None:
            raise ValueError("Input DataFrame is None or empty.")

        result = self.orchestrator.run(
            {'df': df, 'target_col': target_col, 'task_type': TaskType.MULTICLASS_CLASSIFICATION},
            include_hpo=False, include_benchmark=True
        )
        self._save_and_launch(result, 'multiclass')
        self._results['multiclass'] = result
        return result
    







    # ─── Clustering Demo ──────────────────────────────────────────────────────

    def run_clustering(self, df: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
        """Run clustering pipeline demo."""
        print("\n" + "="*60)
        print("  🔵 CLUSTERING DEMO")
        print("="*60)

        # if df is None:
        #     # df = make_clustering_data()
        #     # print(f"  Using synthetic clustering data: {df.shape}")
        if df is None:
            raise ValueError("Input DataFrame is None or empty.")

        result = self.orchestrator.run(
            {'df': df, 'target_col': None, 'task_type': TaskType.CLUSTERING}
        )
        self._save_and_launch(result, 'clustering')
        self._results['clustering'] = result
        return result
    






    # ─── Time-Series Demo ─────────────────────────────────────────────────────

    def run_timeseries(self, df: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
        """Run time-series forecasting pipeline demo."""
        print("\n" + "━"*60)
        print("  [CHART] TIME-SERIES FORECASTING DEMO")
        print("━"*60)

        # if df is None:
            # df = make_timeseries_data()
            # print(f"  Using synthetic time-series data: {df.shape}"
            # ai made crap
        if df is None:
            raise ValueError("Input DataFrame is None or empty.")


        result = self.orchestrator.run_timeseries_pipeline(
            {'df': df, 'target_col': 'value', 'task_type': TaskType.TIMESERIES_FORECASTING}
        )
        self._save_and_launch(result, 'timeseries')
        self._results['timeseries'] = result
        return result







    # ─── NLP Demo ─────────────────────────────────────────────────────────────

    def run_nlp(self, df: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
        """Run NLP text classification pipeline demo."""
        print("\n" + "━"*60)
        print("  💬 NLP TEXT CLASSIFICATION DEMO")
        print("━"*60)

        # if df is None:
        #     df = make_nlp_data()
        #     print(f"  Using synthetic sentiment data: {df.shape}")
        if df is None:
            raise ValueError("Input DataFrame is None or empty.")
        

        from automl_nlp import TFIDFClassifier, NLPModelFactory
        from sklearn.model_selection import train_test_split
        from automl_core import compute_classification_metrics

        texts = df['text'].tolist()
        labels = df['label'].values
        X_train_t, X_test_t, y_train, y_test = train_test_split(
            texts, labels, test_size=0.2, random_state=42, stratify=labels
        )

        results_all: List[Dict[str, Any]] = []

        # TF-IDF baseline
        model = TFIDFClassifier(n_classes=2)
        model.fit(X_train_t, y_train)
        preds = model.predict(X_test_t)
        proba = model.predict_proba(X_test_t)
        metrics = compute_classification_metrics(y_test, preds, proba)
        results_all.append({'model': 'tfidf_logreg', **metrics})
        print(f"  TF-IDF+LogReg — Acc: {metrics.get('accuracy', 0):.4f} | F1: {metrics.get('f1', 0):.4f}")

        # PyTorch LSTM if available
        try:
            import torch
            lstm_model = NLPModelFactory.get_pytorch_models(n_classes=2).get('lstm_text')
            if lstm_model:
                lstm_model.fit(X_train_t, y_train)
                preds = lstm_model.predict(X_test_t)
                proba = lstm_model.predict_proba(X_test_t)
                metrics = compute_classification_metrics(y_test, preds, proba)
                results_all.append({'model': 'lstm_text', **metrics})
                print(f"  LSTM Text — Acc: {metrics.get('accuracy', 0):.4f} | F1: {metrics.get('f1', 0):.4f}")
        except Exception as e:
            print(f"  LSTM Text skipped: {e}")

        result: Dict[str, Any] = {
            'model_name': results_all[0]['model'] if results_all else 'tfidf_logreg',
            'task_type': TaskType.NLP,
            'metrics': {k: v for k, v in results_all[0].items() if k != 'model'} if results_all else {},
            'results': {'leaderboard': results_all},
            'training_time': 0.0,
            'errors_log': [],
            'warnings_log': [],
        }
        self._save_and_launch(result, 'nlp')
        self._results['nlp'] = result
        return result
    







    # ─── DL Tabular Demo ──────────────────────────────────────────────────────

    def run_tabular_dl(self, df: Optional[pd.DataFrame] = None,
                            target_col: str = 'target') -> Dict[str, Any]:
        """Run Tabular Deep Learning pipeline demo."""
        print("\n" + "━"*60)
        print("  [DL] TABULAR DEEP LEARNING DEMO")
        print("━"*60)

        try:
            import torch
        except ImportError:
            print("  PyTorch not available — skipping DL demo")
            return {}

        if df is None:
            df = load_breast_cancer_data()
            print(f"  Using Breast Cancer dataset: {df.shape}")

        result = self.orchestrator.run_dl_pipeline(
            {'df': df, 'target_col': target_col,
             'task_type': TaskType.BINARY_CLASSIFICATION}
        )
        self._save_and_launch(result, 'tabular_dl')
        self._results['tabular_dl'] = result
        return result
    







    # ─── HPO Demo ─────────────────────────────────────────────────────────────

    def run_hpo_demo(self, df: Optional[pd.DataFrame] = None,
                     target_col: str = 'target') -> Dict[str, Any]:
        """Demonstrate hyperparameter optimization."""
        print("\n" + "━"*60)
        print("  🔍 HYPERPARAMETER OPTIMIZATION DEMO")
        print("━"*60)

        if df is None:
            df = load_breast_cancer_data()

        result = self.orchestrator.run(
            {'df': df, 'target_col': target_col,
             'task_type': TaskType.BINARY_CLASSIFICATION},
            include_hpo=True, include_benchmark=False
        )
        self._save_and_launch(result, 'hpo')
        self._results['hpo'] = result
        return result
    









    # ─── Full Demo Suite ──────────────────────────────────────────────────────

    def run_all_demos(self, fast: bool = True) -> Dict[str, Any]:
        """Run all task type demos in sequence."""
        print("\n" + "="*72)
        print("  [START] AutoML Platform — Full Demo Suite")
        print("="*72)
        self._print_capabilities()

        if fast:
            original_budget = self.orchestrator.budget
            self.orchestrator.budget = 'fast'

        all_results: Dict[str, Any] = {}

        demos = [
            ('binary_classification', self.run_binary_demo),
            ('multiclass_classification', self.run_multiclass_demo),
            ('regression', self.run_regression_demo),
            ('clustering', self.run_clustering_demo),
            ('nlp', self.run_nlp_demo),
        ]

        # Try time-series (requires statsmodels or torch)
        try:
            from automl_timeseries import TimeSeriesModelFactory
            demos.append(('timeseries', self.run_timeseries_demo))
        except Exception:
            pass

        for name, fn in demos:
            try:
                result = fn()
                all_results[name] = result
            except Exception as e:
                print(f"  [WARN] Demo {name} failed: {e}")
                continue

        if fast:
            self.orchestrator.budget = original_budget

        # Final summary
        print("\n" + "="*72)
        print("  [OK] Full Demo Suite Complete")
        print("="*72)
        for name, result in all_results.items():
            metrics = result.get('metrics', {})
            model = result.get('model_name', 'N/A')
            primary = list(metrics.items())[0] if metrics else ('N/A', 0)
            print(f"  {name:<35} {model:<25} {primary[0]}={primary[1]:.4f}" if isinstance(primary[1], float) else f"  {name:<35} {model}")
        print("="*72 + "\n")

        return all_results
    









    # ─── Helpers ──────────────────────────────────────────────────────────────

    def _save_and_launch(self, result: Dict[str, Any], task_name: str):
        """Generate dashboard, register model, and optionally open browser."""
        
        # Register the model to the central Model Registry
        try:
            from automl_registry import registry
            task_type = result.get('task_type')
            task_str = task_type.value if hasattr(task_type, 'value') else str(task_type)
            framework = "torch" if "torch" in str(type(result.get('model'))).lower() else "sklearn"
            
            model_id = registry.register_model(
                model_obj=result.get('model'),
                model_name=result.get('model_name', task_name),
                task_type=task_str,
                framework=framework,
                metrics=result.get('metrics', {}),
                features=result.get('feature_cols', []),
                target=result.get('target_col', ''),
                tags=[task_name]
            )
            registry.set_production_model(model_id)
            print(f"  [REGISTRY] Model registered with ID: {model_id}")
        except Exception as e:
            print(f"  [WARN] Failed to register model: {e}")

        try:
            path = self.dashboard.generate_html_dashboard(result)
            if self.open_dashboard and path:
                import webbrowser
                webbrowser.open(f'file:///{path.replace(chr(92), "/")}')
        except Exception as e:
            print(f"  Dashboard generation skipped: {e}")

    def _print_capabilities(self):
        """Print available library capabilities."""
        from automl_models_dl import DLModelFactory, DEVICE
        from automl_timeseries import TimeSeriesModelFactory

        print("\n  [PKG] Installed Libraries:")
        from automl_models_ml import AVAILABLE_LIBRARIES
        for lib, available in AVAILABLE_LIBRARIES.items():
            status = "OK" if available else "X"
            print(f"     [{status}] {lib}")

        try:
            import torch
            print(f"     [OK] torch (device: {DEVICE})")
        except ImportError:
            print(f"     [X] torch")

        try:
            from transformers import AutoTokenizer
            print(f"     [OK] transformers (HuggingFace)")
        except ImportError:
            print(f"     [X] transformers")

        try:
            import optuna
            print(f"     [OK] optuna")
        except ImportError:
            print(f"     [X] optuna")

        ts_summary = TimeSeriesModelFactory.get_available_summary()
        total_ts = sum(len(v) for v in ts_summary.values())
        print(f"\n  [FILES] Available Models:")
        dl_cats = DLModelFactory.list_models()
        for cat, models in dl_cats.items():
            print(f"     DL/{cat}: {len(models)} models — {', '.join(models[:4])}{'...' if len(models)>4 else ''}")
        print(f"     TimeSeries: {total_ts} forecasters")
        print()









# ==================== STANDALONE ENTRY POINT ====================

def main():
    """Main entry point: runs binary classification demo with breast cancer data."""
    print("\n" + "="*72)
    print("  [FAST] AutoML Platform — Quick Start")
    print("="*72)

    pipeline = AutoMLPipeline(
        budget='medium',
        hpo_method='random',
        hpo_trials=20,
        open_dashboard=True,
    )
    if self.is_clustering_task(df, target_col):
        task_type = TaskType.CLUSTERING
    elif self.is_multilabel_task(target_col):
        task_type = TaskType.MULTILABEL_CLASSIFICATION
    elif self.is_anomaly_detection(df, target_col):
        task_type = TaskType.ANOMALY_DETECTION
    elif self.is_binary:  # Your existing logic
        task_type = TaskType.BINARY_CLASSIFICATION


b
    # # Primary demo: breast cancer binary classification
    # print("\n  Running: Binary Classification on Breast Cancer Dataset")
    # result = pipeline.run_binary_demo(include_hpo=True)

    # Quick regression demo
    # print("\n  Running: Regression on Synthetic Data")
    # reg_result = pipeline.run_regression_demo(include_hpo=False)

    # # Quick multiclass demo
    # print("\n  Running: Multiclass Classification on Iris")
    # mc_result = pipeline.run_multiclass_demo()

    # # Quick clustering demo
    # print("\n  Running: Clustering on Synthetic Blobs")
    # cl_result = pipeline.run_clustering_demo()

    # return result


if __name__ == '__main__':
    main()




















# # if self.is_clustering_task(df, target_col):
#     task_type = TaskType.CLUSTERING
# elif self.is_multilabel_task(target_col):
#     task_type = TaskType.MULTILABEL_CLASSIFICATION
# elif self.is_anomaly_detection(df, target_col):
#     task_type = TaskType.ANOMALY_DETECTION
# elif self.is_binary:  # Your existing logic
#     task_type = TaskType.BINARY_CLASSIFICATION
# # 