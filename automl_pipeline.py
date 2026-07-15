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

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

OUTPUT_DIR = Path('./automl_outputs')
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_breast_cancer_data() -> pd.DataFrame:
    """Load breast cancer dataset from sklearn."""
    from sklearn.datasets import load_breast_cancer
    data = load_breast_cancer()
    df = pd.DataFrame(data.data, columns=data.feature_names)
    df['target'] = data.target
    return df


def load_iris_data() -> pd.DataFrame:
    """Load iris dataset from sklearn."""
    from sklearn.datasets import load_iris
    data = load_iris()
    df = pd.DataFrame(data.data, columns=data.feature_names)
    df['target'] = data.target
    return df



# ==================== DATASET GENERATORS ====================

def make_regression_data(n_samples: int = 2000, n_features: int = 20) -> pd.DataFrame:
    """Generate synthetic regression dataset."""
    rng = np.random.RandomState(42)
    X = rng.randn(n_samples, n_features)
    noise = rng.randn(n_samples) * 0.1
    coef = rng.randn(n_features)
    y = X @ coef + np.sin(X[:, 0] * 2) + noise
    df = pd.DataFrame(X, columns=[f'feat_{i}' for i in range(n_features)])
    df['target'] = y
    return df


def make_binary_classification_data(n_samples: int = 2000) -> pd.DataFrame:
    """Generate synthetic binary classification dataset."""
    from sklearn.datasets import make_classification
    X, y = make_classification(
        n_samples=n_samples, n_features=20, n_informative=12,
        n_redundant=4, flip_y=0.05, random_state=42
    )
    df = pd.DataFrame(X, columns=[f'feat_{i}' for i in range(X.shape[1])])
    df['target'] = y
    return df


def make_multiclass_data(n_samples: int = 2000, n_classes: int = 5) -> pd.DataFrame:
    """Generate synthetic multiclass dataset."""
    from sklearn.datasets import make_classification
    X, y = make_classification(
        n_samples=n_samples, n_features=20, n_informative=15, n_redundant=3,
        n_classes=n_classes, n_clusters_per_class=1, random_state=42
    )
    df = pd.DataFrame(X, columns=[f'feat_{i}' for i in range(X.shape[1])])
    df['target'] = y
    return df


def make_clustering_data(n_samples: int = 1000, n_clusters: int = 4) -> pd.DataFrame:
    """Generate synthetic clustering dataset."""
    from sklearn.datasets import make_blobs
    X, y = make_blobs(n_samples=n_samples, n_features=6, centers=n_clusters,
                       cluster_std=1.5, random_state=42)
    df = pd.DataFrame(X, columns=[f'feat_{i}' for i in range(X.shape[1])])
    return df


def make_timeseries_data(n_steps: int = 500) -> pd.DataFrame:
    """Generate synthetic seasonal time-series dataset."""
    rng = np.random.RandomState(42)
    t = np.arange(n_steps)
    trend = 0.02 * t
    seasonal = 5 * np.sin(2 * np.pi * t / 24) + 2 * np.sin(2 * np.pi * t / 7)
    noise = rng.randn(n_steps) * 0.5
    y = trend + seasonal + noise + 20
    dates = pd.date_range(start='2022-01-01', periods=n_steps, freq='h')
    df = pd.DataFrame({'date': dates, 'value': y})
    return df


def make_nlp_data(n_samples: int = 800) -> pd.DataFrame:
    """Generate synthetic sentiment NLP dataset."""
    rng = np.random.RandomState(42)
    positive_words = [
        'excellent service great product love amazing wonderful fantastic outstanding',
        'highly recommend best purchase happy satisfied delighted superb quality',
        'perfect gift brilliant innovative impressive responsive helpful friendly',
        'awesome experience incredible value worth buying top notch premium',
    ]
    negative_words = [
        'terrible awful horrible worst disappointed broken defective poor',
        'waste money useless disappointing bad quality unreliable returned refund',
        'never again frustrating defective missing parts arrived damaged broken',
        'horrible experience slow shipping wrong item cheap material poor quality',
    ]
    texts, labels = [], []
    for _ in range(n_samples):
        label = rng.randint(0, 2)
        pool = positive_words if label == 1 else negative_words
        base = pool[rng.randint(0, len(pool))]
        words = base.split()
        rng.shuffle(words)
        texts.append(' '.join(words[:rng.randint(5, 12)]))
        labels.append(label)
    return pd.DataFrame({'text': texts, 'label': labels})

# ==================== AUTOML PIPELINE ====================

class AutoMLPipeline:
    """High-level end-to-end AutoML pipeline with demo task runners."""

    def __init__(
        self,
        budget: str = 'medium',         # 'fast', 'medium', 'full'
        hpo_method: str = 'random',     # 'grid', 'random', 'optuna'
        hpo_trials: int = 20,
        use_tensorboard: bool = False,
        use_mlflow: bool = False,
        open_dashboard: bool = True,
        disk_caching: bool = False,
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
            disk_caching=disk_caching,
        )
        self.dashboard = UnifiedDashboard(str(OUTPUT_DIR / 'dashboard'))
        self._results: Dict[str, Any] = {}

    def run_dataframe(self, df: pd.DataFrame, target_col: Optional[str] = None, task_type: Optional[TaskType] = None, include_hpo: bool = True, include_benchmark: bool = True) -> Dict[str, Any]:
        """Run pipeline on any user-provided dataframe, automatically identifying task type if needed."""
        print("\n" + "="*60)
        print("  [START] RUNNING AutoML ON USER DATAFRAME")
        print("="*60)
        
        if target_col is None:
            # Assume last column
            target_col = df.columns[-1]
            print(f"  [AUTO] No target column specified. Assuming last column: '{target_col}'")
            
        if target_col not in df.columns:
            raise ValueError(f"Target column '{target_col}' not found in dataframe columns: {list(df.columns)}")
            
        if task_type is None:
            # Infer task type based on target column values
            target_series = df[target_col].dropna()
            n_unique = target_series.nunique()
            is_numeric = np.issubdtype(target_series.dtype, np.number)
            
            # If not numeric, or small unique categories, or integer with low relative cardinality
            if not is_numeric or n_unique <= 10 or (is_numeric and np.all(target_series % 1 == 0) and n_unique / len(df) < 0.05):
                if n_unique == 2:
                    task_type = TaskType.BINARY_CLASSIFICATION
                else:
                    task_type = TaskType.MULTICLASS_CLASSIFICATION
            else:
                task_type = TaskType.REGRESSION
            print(f"  [AUTO] Inferred task type: {task_type.value}")
            
        result = self.orchestrator.run(
            {'df': df, 'target_col': target_col, 'task_type': task_type},
            include_hpo=include_hpo, include_benchmark=include_benchmark
        )
        self._save_and_launch(result, task_type.value)
        self._results['user_dataframe'] = result
        return result

    def run_file(
        self,
        file_path: str,
        task_description: str = "",
        target_col: Optional[str] = None,
        task_type: Optional[Union[str, TaskType]] = None,
        run_eda: bool = True,
        eda_mode: str = "full",
        interactive: bool = True,
        export_formats: Optional[List[str]] = None,
        groq_api_key: Optional[str] = None,
        user_thresholds: Optional[Dict[str, float]] = None,
    ) -> Dict[str, Any]:
        """
        Production-grade entry point to load a file, infer task, generate execution plan,
        run intelligent EDA, train the model, inspect performance, and export model.
        """
        print("\n" + "="*60)
        print("  [START] RUNNING AutoML ON FILE")
        print(f"  File: {file_path}")
        print("="*60)

        # 1. Ingestion
        from automl_ingestion import DataIngestionEngine
        ingestor = DataIngestionEngine()
        df = ingestor.load(file_path)

        # 2. Task Inference
        from automl_task_inferencer import TaskInferencer
        inferred_by = "user specified"
        
        if target_col is None and df is not None:
            # Assume last column
            target_col = df.columns[-1]
            print(f"  [AUTO] Target column assumed: '{target_col}'")

        if task_type is None:
            inferencer = TaskInferencer(groq_api_key=groq_api_key)
            inferred_task_str, conf, method = inferencer.infer(
                description=task_description,
                df=df,
                target_col=target_col
            )
            task_type_enum = TaskType(inferred_task_str)
            inferred_by = f"inferred via {method} (conf={conf:.2f})"
        else:
            if isinstance(task_type, str):
                task_type_enum = TaskType(task_type)
            else:
                task_type_enum = task_type
        
        print(f"  [TASK] Inferred task type: {task_type_enum.value} ({inferred_by})")

        # 3. Profiling & Recommendation
        from automl_core import profile_dataset
        profile = profile_dataset(df, target_col, task_type_enum)

        recommendations = self.orchestrator.router.recommend(
            profile, task_type_enum,
            budget=self.budget,
            include_dl=HAS_TORCH,
            include_ensembles=True
        )

        # 4. Plan generation
        from automl_planner import OrchestratorPlanner
        planner = OrchestratorPlanner(output_dir=str(OUTPUT_DIR / "plans"))

        # Retrieve SOTA reference for plan
        from automl_inspector import SOTABenchmarkLookup, ModelInspector
        sota_lookup = SOTABenchmarkLookup(user_thresholds=user_thresholds)
        primary_metric = ModelInspector._get_primary_metric(task_type_enum.value)
        sota_achievable, sota_top, _ = sota_lookup.get_threshold(task_type_enum.value, primary_metric)
        sota_ref = f"{primary_metric.upper()} achievable ~ {sota_achievable}" if sota_achievable else "N/A"

        plan = planner.generate_plan(
            source_path=file_path,
            task_description=task_description,
            profile=profile,
            recommendations=recommendations,
            budget=self.budget,
            include_eda=run_eda,
            eda_mode=eda_mode,
            include_hpo=True,
            export_formats=export_formats or ["joblib"],
            include_inspection=True,
            sota_reference=sota_ref,
            inferred_from=inferred_by,
        )
        planner.display_plan(plan)
        plan_md_path, plan_json_path = planner.save_plan(plan)

        if not planner.confirm(plan, interactive=interactive):
            return {"status": "cancelled", "message": "Pipeline run cancelled by user."}

        # 5. EDA Execution
        eda_report = None
        if run_eda:
            from automl_eda_agent import EDAAgent
            eda_agent = EDAAgent(groq_api_key=groq_api_key, output_dir=str(OUTPUT_DIR / "eda"))
            eda_report = eda_agent.run(df, target_col=target_col, task_description=task_description, mode=eda_mode)

        # 6. Orchestration & Run
        initial_state = {
            'df': df,
            'target_col': target_col,
            'task_type': task_type_enum,
            'export_formats': export_formats or ["joblib"],
        }
        if eda_report:
            initial_state['eda_report'] = eda_report
            # Apply recommended feature selection if suggested
            if eda_report.recommended_features:
                cols_to_keep = list(set(eda_report.recommended_features + ([target_col] if target_col else [])))
                if all(c in df.columns for c in cols_to_keep) and len(cols_to_keep) > 0:
                    initial_state['df'] = df[cols_to_keep]

        result = self.orchestrator.run(
            initial_state,
            include_hpo=True,
            include_benchmark=True
        )

        # Save all output paths
        result["output_paths"] = {
            "plan_md": plan_md_path,
            "plan_json": plan_json_path,
        }
        if eda_report:
            result["eda_report"] = eda_report
            if eda_report.dashboard_path:
                result["output_paths"]["eda_dashboard"] = eda_report.dashboard_path
        if result.get("inspection_paths"):
            result["output_paths"].update(result["inspection_paths"])
        if result.get("lineage_paths"):
            result["output_paths"].update(result["lineage_paths"])

        # Launch unified dashboard
        self._save_and_launch(result, task_type_enum.value)
        self._results['user_file'] = result
        return result

    # ─── Regression Demo ──────────────────────────────────────────────────────

    def run_regression_demo(self, df: Optional[pd.DataFrame] = None,
                            target_col: str = 'target',
                            include_hpo: bool = True) -> Dict[str, Any]:
        """Run regression pipeline demo."""
        print("\n" + "="*60)
        print("  📐 REGRESSION DEMO")
        print("="*60)

        if df is None:
            df = make_regression_data()
            print(f"  Using synthetic regression data: {df.shape}")

        result = self.orchestrator.run(
            {'df': df, 'target_col': target_col, 'task_type': TaskType.REGRESSION},
            include_hpo=include_hpo, include_benchmark=True
        )
        self._save_and_launch(result, 'regression')
        self._results['regression'] = result
        return result

    # ─── Binary Classification Demo ───────────────────────────────────────────

    def run_binary_demo(self, df: Optional[pd.DataFrame] = None,
                        target_col: str = 'target',
                        include_hpo: bool = True) -> Dict[str, Any]:
        """Run binary classification pipeline demo."""
        print("\n" + "="*60)
        print("  🔵 BINARY CLASSIFICATION DEMO")
        print("="*60)

        if df is None:
            df = load_breast_cancer_data()
            print(f"  Using Breast Cancer dataset: {df.shape}")

        result = self.orchestrator.run(
            {'df': df, 'target_col': target_col, 'task_type': TaskType.BINARY_CLASSIFICATION},
            include_hpo=include_hpo, include_benchmark=True
        )
        self._save_and_launch(result, 'binary_classification')
        self._results['binary'] = result
        return result

    # ─── Multiclass Classification Demo ───────────────────────────────────────

    def run_multiclass_demo(self, df: Optional[pd.DataFrame] = None,
                            target_col: str = 'target') -> Dict[str, Any]:
        """Run multiclass classification pipeline demo."""
        print("\n" + "="*60)
        print("  🌈 MULTICLASS CLASSIFICATION DEMO")
        print("="*60)

        if df is None:
            df = load_iris_data()
            print(f"  Using Iris dataset: {df.shape}")

        result = self.orchestrator.run(
            {'df': df, 'target_col': target_col, 'task_type': TaskType.MULTICLASS_CLASSIFICATION},
            include_hpo=False, include_benchmark=True
        )
        self._save_and_launch(result, 'multiclass')
        self._results['multiclass'] = result
        return result

    # ─── Clustering Demo ──────────────────────────────────────────────────────

    def run_clustering_demo(self, df: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
        """Run clustering pipeline demo."""
        print("\n" + "="*60)
        print("  🔵 CLUSTERING DEMO")
        print("="*60)

        if df is None:
            df = make_clustering_data()
            print(f"  Using synthetic clustering data: {df.shape}")

        result = self.orchestrator.run(
            {'df': df, 'target_col': None, 'task_type': TaskType.CLUSTERING}
        )
        self._save_and_launch(result, 'clustering')
        self._results['clustering'] = result
        return result

    # ─── Time-Series Demo ─────────────────────────────────────────────────────

    def run_timeseries_demo(self, df: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
        """Run time-series forecasting pipeline demo."""
        print("\n" + "━"*60)
        print("  [CHART] TIME-SERIES FORECASTING DEMO")
        print("━"*60)

        if df is None:
            df = make_timeseries_data()
            print(f"  Using synthetic time-series data: {df.shape}")

        result = self.orchestrator.run_timeseries_pipeline(
            {'df': df, 'target_col': 'value', 'task_type': TaskType.TIMESERIES_FORECASTING}
        )
        self._save_and_launch(result, 'timeseries')
        self._results['timeseries'] = result
        return result

    # ─── NLP Demo ─────────────────────────────────────────────────────────────

    def run_nlp_demo(self, df: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
        """Run NLP text classification pipeline demo."""
        print("\n" + "━"*60)
        print("  💬 NLP TEXT CLASSIFICATION DEMO")
        print("━"*60)

        if df is None:
            df = make_nlp_data()
            print(f"  Using synthetic sentiment data: {df.shape}")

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

    def run_tabular_dl_demo(self, df: Optional[pd.DataFrame] = None,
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
                tags=[task_name],
                encoder_obj=result.get('preprocessor')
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

    # Primary demo: breast cancer binary classification
    print("\n  Running: Binary Classification on Breast Cancer Dataset")
    result = pipeline.run_binary_demo(include_hpo=True)

    # Quick regression demo
    print("\n  Running: Regression on Synthetic Data")
    reg_result = pipeline.run_regression_demo(include_hpo=False)

    # Quick multiclass demo
    print("\n  Running: Multiclass Classification on Iris")
    mc_result = pipeline.run_multiclass_demo()

    # Quick clustering demo
    print("\n  Running: Clustering on Synthetic Blobs")
    cl_result = pipeline.run_clustering_demo()

    return result


if __name__ == '__main__':
    main()
