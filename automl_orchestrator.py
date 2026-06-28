"""
AutoML Orchestrator — Extended LangGraph Workflow
Nodes: load -> profile -> route -> train_ml -> train_dl -> train_timeseries -> hpo -> benchmark -> evaluate -> report
All nodes integrate with TrainingMonitor, ExperimentTracker, and AutoEvaluator.
"""

import time
import uuid
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
from datetime import datetime
import warnings
import traceback

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler

# ─── Core imports ────────────────────────────────────────────────────────────
from automl_core import (
    AutoMLState, DatasetProfile, ModelConfig, TaskType, DataType,
    profile_dataset, validate_data, auto_preprocess,
    compute_classification_metrics, compute_regression_metrics,
    compute_clustering_metrics, compute_timeseries_metrics,
    save_model, logger
)
from automl_models_ml import (
    RegressionModelFactory, ClassificationModelFactory,
    ClusteringModelFactory, DimensionalityReductionFactory,
)
from automl_models_dl import DLModelFactory, get_loss_function, get_output_activation, DEVICE
from automl_intelligent_router import IntelligentRouter, ModelRecommendation
from automl_resilience import resilience_registry, CircuitBreakerError
from automl_training_monitor import (
    TrainingMonitor, TrainingVisualizer, EarlyStopping,
    ClassificationMonitor, RegressionMonitor, ClusteringMonitor,
    HPOVisualizationMonitor, TimeSeriesMonitor, MetricsLogCallback
)
from automl_experiment_tracker import MultiExperimentTracker
from automl_evaluation import AutoEvaluator
from automl_hyperparameter import (
    GridSearchNode, RandomSearchNode, OptunaSearchNode, HPOMonitor,
    HAS_OPTUNA
)
from automl_timeseries import TimeSeriesModelFactory

try:
    from automl_cv import CVDataLoaderFactory
except Exception:
    pass

# ─── Optional ────────────────────────────────────────────────────────────────
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

try:
    from langgraph.graph import StateGraph, END
    HAS_LANGGRAPH = True
except ImportError:
    HAS_LANGGRAPH = False

warnings.filterwarnings('ignore')

# ─── Global configuration ────────────────────────────────────────────────────
OUTPUT_DIR = Path('./automl_outputs')
MODELS_DIR = OUTPUT_DIR / 'models'
EVAL_DIR = OUTPUT_DIR / 'evaluation'
LOGS_DIR = OUTPUT_DIR / 'training_logs'
EXPERIMENTS_DIR = OUTPUT_DIR / 'experiments'

for d in [OUTPUT_DIR, MODELS_DIR, EVAL_DIR, LOGS_DIR, EXPERIMENTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)


# ==================== GRAPH NODES ====================

class AutoMLOrchestrator:
    """
    Production-grade AutoML orchestrator using LangGraph StateGraph.
    Supports: Regression, Binary/Multi/Multilabel Classification,
              Clustering, Dim-Reduction, Time-Series, NLP, CV, Tabular-DL.
    """

    def __init__(
        self,
        use_mlflow: bool = False,
        use_wandb: bool = False,
        use_tensorboard: bool = False,
        hpo_method: str = 'optuna',   # 'grid', 'random', 'optuna'
        hpo_trials: int = 50,
        budget: str = 'medium',       # 'fast', 'medium', 'full'
        test_size: float = 0.2,
        random_state: int = 42,
    ):
        self.router = IntelligentRouter()
        self.evaluator = AutoEvaluator(str(EVAL_DIR))
        self.tracker = MultiExperimentTracker(
            output_dir=str(EXPERIMENTS_DIR),
            use_mlflow=use_mlflow,
            use_wandb=use_wandb,
            use_tensorboard=use_tensorboard,
        )
        self.hpo_method = hpo_method
        self.hpo_trials = hpo_trials
        self.budget = budget
        self.test_size = test_size
        self.random_state = random_state
        self._graph = None

    # ─── Node: Load Data ──────────────────────────────────────────────────────

    def load_data(self, state: AutoMLState) -> AutoMLState:
        """Load and validate dataset."""
        logger.info("\n[Node: Load Data]")
        try:
            df = state.get('df')
            if isinstance(df, str):
                path = df
                if path.endswith('.csv'):
                    df = pd.read_csv(path)
                elif path.endswith('.parquet'):
                    df = pd.read_parquet(path)
                elif path.endswith('.json'):
                    df = pd.read_json(path)
                else:
                    raise ValueError(f"Unsupported file format: {path}")
                logger.info(f"  Loaded from file: {path}")
            elif isinstance(df, pd.DataFrame):
                logger.info(f"  Using provided DataFrame")
            else:
                raise ValueError("State must have 'df' as pd.DataFrame or file path string")

            is_valid, issues = validate_data(df)
            if issues:
                for issue in issues:
                    logger.warning(f"  [WARN] {issue}")

            logger.info(f"  Shape: {df.shape} | Columns: {list(df.columns[:10])}")

            state['df'] = df
            state['analysis_steps'] = [f"[{datetime.now().isoformat()}] Data loaded: shape={df.shape}"]
            state['warnings_log'] = [i for i in issues]
            state['errors_log'] = []
            state['results'] = {}
            state['metrics'] = {}
            state['recommendations'] = []

        except Exception as e:
            logger.error(f"  [ERROR] Load failed: {e}")
            state['errors_log'] = [str(e)]
        return state

    # ─── Node: Profile Dataset ────────────────────────────────────────────────

    def profile_data(self, state: AutoMLState) -> AutoMLState:
        """Profile dataset characteristics."""
        logger.info("\n[Node: Profile Data]")
        try:
            df: pd.DataFrame = state['df']
            target_col = state.get('target_col')
            task_type = state.get('task_type')

            profile = profile_dataset(df, target_col, task_type)

            logger.info(f"  Samples: {profile.n_samples:,} | Features: {profile.n_features}")
            logger.info(f"  Numeric: {profile.n_numeric} | Categorical: {profile.n_categorical} | Text: {profile.n_text}")
            logger.info(f"  Missing: {profile.missing_percentage:.1f}%")
            logger.info(f"  Complexity: {profile.complexity.value} | Data Type: {profile.detected_data_type.value}")
            if profile.class_imbalance_ratio:
                logger.info(f"  Class Imbalance Ratio: {profile.class_imbalance_ratio:.2f}x")

            state['dataset_profile'] = profile
            state['data_type'] = profile.detected_data_type
            state['analysis_steps'] = [f"[{datetime.now().isoformat()}] Profile complete: complexity={profile.complexity.value}"]

        except Exception as e:
            logger.error(f"  [ERROR] Profiling failed: {e}")
            state['errors_log'] = [str(e)]
        return state

    # ─── Node: Route / Recommend Models ───────────────────────────────────────

    def recommend_models(self, state: AutoMLState) -> AutoMLState:
        """Use IntelligentRouter to recommend models."""
        logger.info("\n[Node: Recommend Models]")
        try:
            profile: DatasetProfile = state['dataset_profile']
            task_type: TaskType = state['task_type']
            recommendations = self.router.recommend(
                profile, task_type,
                budget=self.budget,
                include_dl=HAS_TORCH,
                include_ensembles=True,
            )
            state['recommendations'] = recommendations
            state['analysis_steps'] = [f"[{datetime.now().isoformat()}] Routed: {len(recommendations)} models recommended"]

        except Exception as e:
            logger.error(f"  [ERROR] Routing failed: {e}")
            state['errors_log'] = [str(e)]
        return state

    # ─── Node: Preprocess ─────────────────────────────────────────────────────

    def preprocess(self, state: AutoMLState) -> AutoMLState:
        """Auto-preprocess: impute, encode, split."""
        logger.info("\n[Node: Preprocess]")
        try:
            df: pd.DataFrame = state['df']
            target_col = state.get('target_col')
            task_type = state.get('task_type')

            X, y, feature_names, preprocessor = auto_preprocess(df, target_col, task_type, return_preprocessor=True)
            state['feature_cols'] = feature_names
            state['preprocessor'] = preprocessor

            if y is not None:
                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=self.test_size,
                    random_state=self.random_state,
                    stratify=y if task_type in [TaskType.BINARY_CLASSIFICATION,
                                                TaskType.MULTICLASS_CLASSIFICATION] and len(np.unique(y)) < 50
                    else None
                )

                state['X_train'] = X_train
                state['X_test'] = X_test
                state['y_train'] = y_train
                state['y_test'] = y_test
                logger.info(f"  Train: {X_train.shape} | Test: {X_test.shape}")
            else:
                state['X_train'] = X
                logger.info(f"  Preprocessed (unsupervised): {X.shape}")

            state['analysis_steps'] = [f"[{datetime.now().isoformat()}] Preprocessing complete: {len(feature_names)} features"]

        except Exception as e:
            logger.error(f"  [ERROR] Preprocessing failed: {e}")
            state['errors_log'] = [str(e)]
        return state

    # ─── Node: Train ML Model ─────────────────────────────────────────────────

    def train_ml_model(self, state: AutoMLState) -> AutoMLState:
        """Train the top-recommended ML model."""
        logger.info("\n[Node: Train ML Model]")
        try:
            task_type: TaskType = state['task_type']
            recommendations: List[ModelRecommendation] = state.get('recommendations', [])
            X_train = state['X_train']
            y_train = state.get('y_train')
            X_test = state.get('X_test')
            y_test = state.get('y_test')

            # Pick first non-DL recommendation
            rec = None
            for r in recommendations:
                if r.library not in ['torch', 'transformers']:
                    rec = r
                    break
            if rec is None and recommendations:
                rec = recommendations[0]
            if rec is None:
                raise ValueError("No model recommendations available")

            model_name = rec.name
            logger.info(f"  Training: {model_name}")

            model = self._create_ml_model(model_name, task_type, y_train)
            if model is None:
                raise ValueError(f"Could not create model: {model_name}")

            start = time.time()
            monitor = TrainingMonitor(model_name, task_type.value, str(LOGS_DIR))
            monitor.start()

            breaker = resilience_registry.get_breaker(f"train_{model_name}")
            try:
                if task_type == TaskType.CLUSTERING:
                    breaker.call(model.fit, X_train)
                    labels = model.labels_ if hasattr(model, 'labels_') else model.predict(X_train)
                    # Compute clustering metrics directly on training data
                    metrics = compute_clustering_metrics(X_train, labels)
                    sil = metrics.get('silhouette_score', 0.0)
                    monitor.log_metrics(1, 1, 0.0, 0.0, train_metric=sil, val_metric=sil)
                    state['metrics'] = metrics
                    logger.info(f"  Silhouette={sil:.4f} | n_clusters={len(set(labels)) - (1 if -1 in labels else 0)}")
                elif task_type == TaskType.DIMENSIONALITY_REDUCTION:
                    X_reduced = breaker.call(model.fit_transform, X_train)
                    state['results']['X_reduced'] = X_reduced
                    monitor.log_metrics(1, 1, 0.0, 0.0)
                else:
                    breaker.call(model.fit, X_train, y_train)
                    monitor.log_metrics(1, 1, 0.0, 0.0)
            except CircuitBreakerError as cbe:
                logger.error(f"  [RESILIENCE] Training blocked by Circuit Breaker: {cbe}")
                raise cbe

            training_time = time.time() - start
            monitor.stop()

            # Evaluate (use existing metrics for clustering, or compute for supervised)
            if task_type == TaskType.CLUSTERING:
                # Already computed above
                metrics = state.get('metrics', {})
                if not metrics:
                    labels = model.labels_ if hasattr(model, 'labels_') else model.predict(X_train)
                    metrics = compute_clustering_metrics(X_train, labels)
            elif task_type == TaskType.DIMENSIONALITY_REDUCTION:
                metrics = {}
            else:
                metrics = self._evaluate_model(model, model_name, task_type,
                                               X_test, y_test, X_train, y_train)

            # Save model
            model_path = str(MODELS_DIR / f'{model_name}_{datetime.now().strftime("%Y%m%d_%H%M%S")}.pkl')
            save_model(model, model_path)

            # Track experiment
            config = {'model': model_name, 'task': task_type.value, **rec.hyperparameters}
            self.tracker.start_run(f"{model_name}_{task_type.value}", config)
            self.tracker.log_metrics(metrics)
            self.tracker.log_artifact(model_path)
            self.tracker.end_run()

            # Generate evaluation plots
            try:
                self._generate_eval_plots(task_type, model, model_name,
                                          X_test, y_test, X_train, y_train)
            except Exception as e:
                logger.warning(f"  Plot generation skipped: {e}")

            # Save training curves
            visualizer = TrainingVisualizer(monitor)
            visualizer.plot_training_curves()
            if hasattr(visualizer, 'plot_interactive_dashboard'):
                try:
                    visualizer.plot_interactive_dashboard()
                except Exception:
                    pass

            state['model'] = model
            state['model_name'] = model_name
            state['model_path'] = model_path
            state['metrics'] = metrics
            state['training_time'] = training_time
            state['results'].update({'model_name': model_name, 'metrics': metrics})
            state['analysis_steps'] = [f"[{datetime.now().isoformat()}] Trained {model_name} in {training_time:.1f}s"]

            self._print_metrics_table(model_name, metrics)

        except Exception as e:
            logger.error(f"  [ERROR] Training failed: {traceback.format_exc()}")
            state['errors_log'] = [str(e)]
        return state

    # ─── Node: Train DL Model ─────────────────────────────────────────────────

    def train_dl_model(self, state: AutoMLState) -> AutoMLState:
        """Train a deep learning model with full monitoring."""
        logger.info("\n[Node: Train DL Model]")
        if not HAS_TORCH:
            logger.warning("  PyTorch not available — skipping DL training")
            return state

        try:
            task_type: TaskType = state['task_type']
            X_train = state['X_train']
            y_train = state.get('y_train')
            X_test = state.get('X_test')
            y_test = state.get('y_test')
            config: Optional[ModelConfig] = state.get('config')

            if config is None:
                recommendations = state.get('recommendations', [])
                dl_rec = next((r for r in recommendations if r.library == 'torch'), None)
                if dl_rec is None:
                    logger.info("  No DL recommendation found — skipping")
                    return state
                model_name = dl_rec.name
                hparams = dl_rec.hyperparameters
            else:
                model_name = config.model_type
                hparams = config.hyperparameters

            if task_type == TaskType.COMPUTER_VISION:
                input_size = 3  # RGB channels
            else:
                input_size = X_train.shape[1] if hasattr(X_train, 'shape') else len(X_train[0])
            n_classes = len(np.unique(y_train)) if y_train is not None else 1
            output_size = n_classes if task_type in [TaskType.MULTICLASS_CLASSIFICATION, TaskType.COMPUTER_VISION] else 1

            logger.info(f"  Building: {model_name} | Input: {input_size} | Output: {output_size}")

            model = DLModelFactory.create_model(
                model_name, input_size, output_size, task_type.value,
                **{k: v for k, v in hparams.items() if k not in ['epochs', 'lr', 'batch_size']}
            )
            model = model.to(DEVICE)

            epochs = hparams.get('epochs', 100)
            lr = hparams.get('lr', 0.001)
            batch_size = hparams.get('batch_size', 32)
            patience = hparams.get('patience', 15)

            loss_fn = get_loss_function(task_type.value, n_classes)
            optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
            early_stopping = EarlyStopping(patience=patience, restore_best_weights=True)
            monitor = TrainingMonitor(model_name, task_type.value, str(LOGS_DIR))
            monitor.start()

            # Build dataloaders
            if task_type == TaskType.COMPUTER_VISION:
                try:
                    img_sz = 32 if model_name in ['simple_cnn', 'vit'] else 224
                    train_loader, test_loader = CVDataLoaderFactory.create_dataloaders(
                        X_train=X_train, y_train=y_train,
                        X_test=X_test, y_test=y_test,
                        batch_size=batch_size, image_size=img_sz
                    )
                    X_tr_t = None
                    X_te_t = None
                except Exception as e:
                    logger.error(f"  [ERROR] CV DataLoader creation failed: {e}")
                    raise e
            else:
                X_tr_t = torch.FloatTensor(X_train).to(DEVICE)
                X_te_t = torch.FloatTensor(X_test).to(DEVICE) if X_test is not None else None
    
                if y_train is not None:
                    if task_type == TaskType.REGRESSION:
                        y_tr_t = torch.FloatTensor(y_train).to(DEVICE)
                        y_te_t = torch.FloatTensor(y_test).to(DEVICE) if y_test is not None else None
                    elif task_type == TaskType.BINARY_CLASSIFICATION:
                        y_tr_t = torch.FloatTensor(y_train).to(DEVICE)
                        y_te_t = torch.FloatTensor(y_test).to(DEVICE) if y_test is not None else None
                    else:
                        y_tr_t = torch.LongTensor(y_train.astype(np.int64)).to(DEVICE)
                        y_te_t = torch.LongTensor(y_test.astype(np.int64)).to(DEVICE) if y_test is not None else None
    
                train_ds = TensorDataset(X_tr_t, y_tr_t)
                train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True)
                if X_test is not None:
                    test_ds = TensorDataset(X_te_t, y_te_t)
                    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)
                else:
                    test_loader = None

            start_time = time.time()
            best_val_loss = float('inf')

            for epoch in range(1, epochs + 1):
                if monitor.stop_event.is_set():
                    break
                while monitor.pause_event.is_set():
                    time.sleep(0.1)

                # ── Train epoch ──
                model.train()
                epoch_loss, correct, total = 0.0, 0, 0

                for xb, yb in train_loader:
                    optimizer.zero_grad()
                    out = model(xb)

                    if task_type == TaskType.REGRESSION:
                        loss = loss_fn(out.squeeze(), yb)
                    elif task_type == TaskType.BINARY_CLASSIFICATION:
                        loss = loss_fn(out.squeeze(), yb)
                    else:
                        loss = loss_fn(out, yb)

                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()
                    epoch_loss += loss.item()

                    if task_type not in [TaskType.REGRESSION]:
                        preds = (out.squeeze() > 0.5).long() if task_type == TaskType.BINARY_CLASSIFICATION \
                            else out.argmax(1)
                        correct += (preds == yb.long()).sum().item()
                        total += len(yb)

                scheduler.step()
                train_loss = epoch_loss / len(train_loader)
                train_metric = correct / total if total > 0 else 0.0

                # ── Validate ──
                model.eval()
                val_loss, val_metric = 0.0, 0.0

                if test_loader is not None:
                    val_correct, val_total, val_epoch_loss = 0, 0, 0.0
                    all_val_preds = []
                    all_val_targets = []
                    
                    with torch.no_grad():
                        for xb_val, yb_val in test_loader:
                            val_out = model(xb_val)
                            
                            if task_type == TaskType.REGRESSION:
                                loss = loss_fn(val_out.squeeze(), yb_val)
                                val_epoch_loss += loss.item()
                                all_val_preds.extend(val_out.squeeze().cpu().numpy().tolist())
                                all_val_targets.extend(yb_val.cpu().numpy().tolist())
                            elif task_type == TaskType.BINARY_CLASSIFICATION:
                                loss = loss_fn(val_out.squeeze(), yb_val)
                                val_epoch_loss += loss.item()
                                val_preds = (val_out.squeeze() > 0.5).long()
                                val_correct += (val_preds == yb_val.long()).sum().item()
                                val_total += len(yb_val)
                            else:
                                loss = loss_fn(val_out, yb_val)
                                val_epoch_loss += loss.item()
                                val_preds = val_out.argmax(1)
                                val_correct += (val_preds == yb_val).sum().item()
                                val_total += len(yb_val)
                                
                    val_loss = val_epoch_loss / len(test_loader)
                    
                    if task_type == TaskType.REGRESSION:
                        if len(all_val_targets) > 1:
                            val_metric = float(np.corrcoef(all_val_targets, all_val_preds)[0, 1])
                    else:
                        val_metric = val_correct / val_total if val_total > 0 else 0.0

                # ── GPU info ──
                from automl_core import get_gpu_info
                gpu_info = get_gpu_info()
                current_lr = float(scheduler.get_last_lr()[0]) if hasattr(scheduler, 'get_last_lr') else lr

                # ── Grad norm ──
                grad_norm = float(sum(
                    p.grad.data.norm(2).item() ** 2
                    for p in model.parameters() if p.grad is not None
                ) ** 0.5)

                monitor.log_metrics(
                    epoch=epoch, iteration=epoch,
                    train_loss=train_loss, val_loss=val_loss,
                    train_metric=train_metric, val_metric=val_metric,
                    learning_rate=current_lr,
                    gpu_usage=gpu_info.get('gpu_usage', 0.0),
                    vram_usage=gpu_info.get('vram_usage', 0.0),
                    gradient_norm=grad_norm,
                    throughput=len(X_train) / max(time.time() - start_time, 1e-6)
                )

                # Track to backends every 5 epochs
                if epoch % 5 == 0:
                    self.tracker.log_metrics({
                        'train_loss': train_loss, 'val_loss': val_loss,
                        'train_metric': train_metric, 'val_metric': val_metric,
                    }, step=epoch)

                # Early stopping
                if early_stopping(val_loss if val_loss > 0 else train_loss, model):
                    logger.info(f"  [FAST] Early stopping at epoch {epoch}")
                    early_stopping.restore_best_model(model)
                    break

            monitor.stop()
            training_time = time.time() - start_time

            # Final evaluation
            model.eval()
            final_outs = []
            
            with torch.no_grad():
                eval_loader = test_loader if test_loader is not None else train_loader
                for xb_eval, _ in eval_loader:
                    final_outs.append(model(xb_eval).cpu().numpy())
            
            final_out = np.concatenate(final_outs, axis=0)

            if task_type == TaskType.REGRESSION:
                y_pred = final_out.squeeze()
                y_true = y_test if y_test is not None else y_train
                # Ensure length matches (drop_last might drop some from train_loader)
                y_true = y_true[:len(y_pred)]
                metrics = compute_regression_metrics(y_true, y_pred)
            elif task_type == TaskType.BINARY_CLASSIFICATION:
                y_pred = (final_out.squeeze() > 0.5).astype(int)
                y_pred_proba = 1 / (1 + np.exp(-final_out.squeeze()))  # sigmoid
                y_true = y_test if y_test is not None else y_train
                y_true = y_true[:len(y_pred)]
                metrics = compute_classification_metrics(y_true, y_pred,
                    np.column_stack([1 - y_pred_proba, y_pred_proba]))
            else:
                y_pred = final_out.argmax(axis=1)
                y_true = y_test if y_test is not None else y_train
                y_true = y_true[:len(y_pred)]
                metrics = compute_classification_metrics(y_true, y_pred, final_out)

            # Save
            model_path = str(MODELS_DIR / f'{model_name}_dl_{datetime.now().strftime("%Y%m%d_%H%M%S")}.pt')
            torch.save(model.state_dict(), model_path)

            # Plots
            visualizer = TrainingVisualizer(monitor)
            visualizer.plot_training_curves()
            try:
                visualizer.plot_interactive_dashboard()
            except Exception:
                pass

            state['model'] = model
            state['model_name'] = model_name
            state['model_path'] = model_path
            state['metrics'] = metrics
            state['training_time'] = training_time
            state['results'].update({'model_name': model_name, 'metrics': metrics, 'training_time': training_time})
            state['analysis_steps'] = [f"[{datetime.now().isoformat()}] DL trained {model_name} in {training_time:.1f}s"]
            self._print_metrics_table(model_name, metrics)

        except Exception as e:
            logger.error(f"  [ERROR] DL training failed: {traceback.format_exc()}")
            state['errors_log'] = [str(e)]
        return state

    # ─── Node: Train Time-Series Model ────────────────────────────────────────

    def train_timeseries_model(self, state: AutoMLState) -> AutoMLState:
        """Train time-series forecasting model."""
        logger.info("\n[Node: Train Time-Series Model]")
        try:
            df: pd.DataFrame = state['df']
            target_col = state.get('target_col')
            recommendations: List[ModelRecommendation] = state.get('recommendations', [])

            y = df[target_col].values if target_col else df.iloc[:, -1].values
            n = len(y)
            split = int(n * (1 - self.test_size))
            y_train_ts = y[:split]
            y_test_ts = y[split:]
            steps = len(y_test_ts)

            rec = recommendations[0] if recommendations else None
            if rec is None:
                logger.warning("  No time-series recommendation — skipping")
                return state

            model_name = rec.name
            logger.info(f"  Training forecaster: {model_name}")

            all_forecasters = TimeSeriesModelFactory.get_all_models()
            if model_name not in all_forecasters:
                model_name = list(all_forecasters.keys())[0]
            forecaster = all_forecasters[model_name]

            monitor = TrainingMonitor(model_name, 'timeseries_forecasting', str(LOGS_DIR))
            monitor.start()
            ts_monitor = TimeSeriesMonitor(monitor)

            start_t = time.time()
            forecaster.fit(y_train_ts)
            forecast = forecaster.predict(steps)
            training_time = time.time() - start_t

            for actual, pred in zip(y_test_ts, forecast):
                ts_monitor.log_step(float(actual), float(pred))

            metrics = compute_timeseries_metrics(y_test_ts, forecast)
            monitor.log_metrics(1, 1, metrics.get('mae', 0), metrics.get('rmse', 0))
            monitor.stop()

            ts_monitor.plot_forecast(model_name)

            state['model'] = forecaster
            state['model_name'] = model_name
            state['metrics'] = metrics
            state['training_time'] = training_time
            state['results']['timeseries'] = {'forecast': forecast.tolist(), 'metrics': metrics}
            state['analysis_steps'] = [f"[{datetime.now().isoformat()}] TS model {model_name} trained in {training_time:.1f}s"]
            self._print_metrics_table(model_name, metrics)

        except Exception as e:
            logger.error(f"  [ERROR] TimeSeries training failed: {traceback.format_exc()}")
            state['errors_log'] = [str(e)]
        return state

    # ─── Node: Hyperparameter Optimization ────────────────────────────────────

    def run_hpo(self, state: AutoMLState) -> AutoMLState:
        """Run hyperparameter optimization on top ML model."""
        logger.info(f"\n[Node: HPO — method={self.hpo_method}]")
        try:
            task_type: TaskType = state['task_type']
            X_train = state['X_train']
            y_train = state.get('y_train')
            recommendations = state.get('recommendations', [])

            if y_train is None:
                logger.info("  HPO skipped for unsupervised tasks")
                return state

            rec = next((r for r in recommendations if r.library not in ['torch', 'transformers']), None)
            if rec is None:
                return state

            model_name = state.get('model_name', rec.name)
            scoring = self._get_scoring(task_type)
            hpo_monitor = HPOVisualizationMonitor(str(LOGS_DIR / 'hpo'))

            if self.hpo_method == 'grid':
                node = GridSearchNode(cv=5, scoring=scoring)
                model = self._create_ml_model(model_name, task_type, y_train)
                result = node.optimize(model, model_name, X_train, y_train)

            elif self.hpo_method == 'random':
                node = RandomSearchNode(n_iter=self.hpo_trials, cv=5, scoring=scoring)
                model = self._create_ml_model(model_name, task_type, y_train)
                result = node.optimize(model, model_name, X_train, y_train)

            elif self.hpo_method == 'optuna' and HAS_OPTUNA:
                model_class = self._get_model_class(model_name, task_type)
                fixed_params = {'random_state': 42, 'n_jobs': -1}
                node = OptunaSearchNode(n_trials=self.hpo_trials, cv=5, scoring=scoring)
                result = node.optimize(model_class, model_name, fixed_params, X_train, y_train)

                # Log HPO convergence
                for trial_data in result.history:
                    hpo_monitor.log_trial(trial_data.get('trial', 0), trial_data.get('score', 0))
                param_importance = node.get_param_importance()
                hpo_monitor.plot_convergence(model_name, param_importance)

            else:
                # Fallback: random search
                node = RandomSearchNode(n_iter=min(self.hpo_trials, 20), cv=5, scoring=scoring)
                model = self._create_ml_model(model_name, task_type, y_train)
                result = node.optimize(model, model_name, X_train, y_train)

            hpo_mon = HPOMonitor(str(LOGS_DIR / 'hpo'))
            hpo_mon.print_summary(result)
            hpo_mon.save_history(result)

            # Fit the HPO-tuned model with best params on full training set
            model_class = self._get_model_class(model_name, task_type)
            import inspect
            sig = inspect.signature(model_class)
            has_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
            if has_kwargs:
                best_params = result.best_params.copy()
            else:
                best_params = {k: v for k, v in result.best_params.items() if k in sig.parameters}

            logger.info(f"  [HPO] Fitting final tuned {model_name} with parameters: {best_params}")
            tuned_model = model_class(**best_params)
            
            start_train = time.time()
            if task_type == TaskType.CLUSTERING:
                tuned_model.fit(X_train)
                labels = tuned_model.labels_ if hasattr(tuned_model, 'labels_') else tuned_model.predict(X_train)
                metrics = compute_clustering_metrics(X_train, labels)
            elif task_type == TaskType.DIMENSIONALITY_REDUCTION:
                tuned_model.fit(X_train)
                metrics = {}
            else:
                tuned_model.fit(X_train, y_train)
                metrics = self._evaluate_model(tuned_model, model_name, task_type,
                                               state.get('X_test'), state.get('y_test'), X_train, y_train)
            training_time = time.time() - start_train

            # Save the retrained model
            tuned_model_path = str(MODELS_DIR / f'{model_name}_tuned_{datetime.now().strftime("%Y%m%d_%H%M%S")}.pkl')
            save_model(tuned_model, tuned_model_path)

            # Log HPO run to tracker
            config = {'model': model_name, 'task': task_type.value, 'hpo': 'optuna', **best_params}
            self.tracker.start_run(f"{model_name}_tuned_{task_type.value}", config)
            self.tracker.log_metrics(metrics)
            self.tracker.log_artifact(tuned_model_path)
            self.tracker.end_run()

            # Update state with tuned model parameters and object
            state['model'] = tuned_model
            state['model_name'] = model_name
            state['model_path'] = tuned_model_path
            state['metrics'] = metrics
            state['results'].update({
                'model_name': model_name,
                'metrics': metrics,
                'model_path': tuned_model_path,
                'hpo': result.to_dict()
            })
            state['analysis_steps'] = [f"[{datetime.now().isoformat()}] HPO complete: best_score={result.best_score:.4f}"]
            logger.info(f"  OK HPO Best Score: {result.best_score:.4f}")

        except Exception as e:
            logger.error(f"  [ERROR] HPO failed: {traceback.format_exc()}")
            state['errors_log'] = [str(e)]
        return state

    # ─── Node: Benchmark All Models ───────────────────────────────────────────

    def benchmark_all_models(self, state: AutoMLState) -> AutoMLState:
        """Benchmark all recommended models and produce a leaderboard."""
        logger.info("\n[Node: Benchmark All Models]")
        try:
            task_type: TaskType = state['task_type']
            recommendations: List[ModelRecommendation] = state.get('recommendations', [])
            X_train = state['X_train']
            y_train = state.get('y_train')
            X_test = state.get('X_test')
            y_test = state.get('y_test')

            if y_train is None:
                logger.info("  Skipping benchmark for unsupervised tasks")
                return state

            leaderboard = []
            scoring = self._get_scoring(task_type)

            for rec in recommendations:
                if rec.library in ['torch', 'transformers']:
                    continue
                model_name = rec.name
                breaker = resilience_registry.get_breaker(f"benchmark_{model_name}")
                
                def run_benchmark():
                    model = self._create_ml_model(model_name, task_type, y_train)
                    if model is None:
                        raise ValueError(f"Could not create model: {model_name}")
                    
                    t_start = time.time()
                    scores = cross_val_score(model, X_train, y_train, cv=5,
                                           scoring=scoring, n_jobs=-1)
                    cv_time = time.time() - t_start

                    model.fit(X_train, y_train)
                    test_metrics = self._evaluate_model(model, model_name, task_type,
                                                        X_test, y_test, X_train, y_train)
                    return model, scores, cv_time, test_metrics

                try:
                    model, scores, cv_time, test_metrics = breaker.call(run_benchmark)
                    primary_metric = list(test_metrics.values())[0] if test_metrics else 0.0

                    leaderboard.append({
                        'model': model_name,
                        'cv_mean': float(scores.mean()),
                        'cv_std': float(scores.std()),
                        'test_metric': primary_metric,
                        'cv_time_s': round(cv_time, 2),
                        **{f'test_{k}': v for k, v in test_metrics.items()}
                    })
                    logger.info(
                        f"  {model_name:<30} CV: {scores.mean():.4f} ± {scores.std():.4f} | Test: {primary_metric:.4f}"
                    )
                except CircuitBreakerError as cbe:
                    logger.warning(f"  [RESILIENCE] Skip benchmarking {model_name} because the circuit breaker is TRIPPED: {cbe}")
                    continue
                except Exception as e:
                    logger.warning(f"  Benchmark failed for {model_name}: {e}")
                    continue

            # Sort by cv_mean descending
            leaderboard.sort(key=lambda x: x.get('cv_mean', 0), reverse=True)

            self._print_leaderboard(leaderboard)

            state['results']['leaderboard'] = leaderboard
            if leaderboard:
                best = leaderboard[0]
                state['model_name'] = best['model']
                state['metrics'] = {k.replace('test_', ''): v for k, v in best.items()
                                   if k.startswith('test_')}
            state['analysis_steps'] = [f"[{datetime.now().isoformat()}] Benchmark complete: {len(leaderboard)} models"]

        except Exception as e:
            logger.error(f"  [ERROR] Benchmark failed: {traceback.format_exc()}")
            state['errors_log'] = [str(e)]
        return state

    # ─── Node: Generate Report ────────────────────────────────────────────────

    def generate_report(self, state: AutoMLState) -> AutoMLState:
        """Generate final experiment report."""
        logger.info("\n[Node: Generate Report]")
        try:
            report = {
                'task_type': state.get('task_type', '').value if state.get('task_type') else '',
                'model_name': state.get('model_name', 'unknown'),
                'metrics': state.get('metrics', {}),
                'training_time': state.get('training_time', 0),
                'dataset_profile': {
                    'n_samples': state['dataset_profile'].n_samples,
                    'n_features': state['dataset_profile'].n_features,
                    'complexity': state['dataset_profile'].complexity.value,
                } if state.get('dataset_profile') else {},
                'analysis_steps': state.get('analysis_steps', []),
                'warnings': state.get('warnings_log', []),
                'errors': state.get('errors_log', []),
                'leaderboard': state.get('results', {}).get('leaderboard', []),
                'hpo_result': state.get('results', {}).get('hpo', {}),
                'timestamp': datetime.now().isoformat(),
            }
            import json
            report_path = str(OUTPUT_DIR / f"report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
            with open(report_path, 'w') as f:
                json.dump(report, f, indent=2, default=str)

            state['report'] = report
            state['report_path'] = report_path
            logger.info(f"  [REPORT] Report saved -> {report_path}")

            self._print_final_summary(state)

        except Exception as e:
            logger.error(f"  [ERROR] Report generation failed: {e}")
            state['errors_log'] = [str(e)]
        return state

    # ─── Utility Helpers ──────────────────────────────────────────────────────

    def _create_ml_model(self, model_name: str, task_type: TaskType,
                         y_train: Optional[np.ndarray] = None) -> Optional[Any]:
        """Create an ML model instance by name and task type."""
        is_imbalanced = False
        if y_train is not None:
            unique, counts = np.unique(y_train, return_counts=True)
            if len(counts) > 1 and counts.max() / counts.min() > 5:
                is_imbalanced = True

        if task_type == TaskType.REGRESSION:
            models = RegressionModelFactory.get_all_models()
        elif task_type in [TaskType.BINARY_CLASSIFICATION, TaskType.MULTICLASS_CLASSIFICATION,
                           TaskType.MULTILABEL_CLASSIFICATION, TaskType.NLP]:
            models = ClassificationModelFactory.get_all_models()
        elif task_type == TaskType.CLUSTERING:
            models = ClusteringModelFactory.get_all_models()
        elif task_type == TaskType.DIMENSIONALITY_REDUCTION:
            models = DimensionalityReductionFactory.get_all_models()
        else:
            models = ClassificationModelFactory.get_all_models()

        return models.get(model_name)

    def _get_model_class(self, model_name: str, task_type: TaskType):
        """Get model class for HPO."""
        is_regression = task_type == TaskType.REGRESSION
        
        if model_name == 'random_forest':
            from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
            return RandomForestRegressor if is_regression else RandomForestClassifier
        elif model_name == 'gradient_boosting':
            from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
            return GradientBoostingRegressor if is_regression else GradientBoostingClassifier
        elif model_name == 'logistic_regression':
            from sklearn.linear_model import LogisticRegression
            return LogisticRegression
        elif model_name == 'ridge_regression':
            from sklearn.linear_model import Ridge
            return Ridge
        elif model_name == 'lasso_regression':
            from sklearn.linear_model import Lasso
            return Lasso
        elif model_name == 'svr':
            if is_regression:
                from sklearn.svm import SVR
                return SVR
            else:
                from sklearn.svm import SVC
                return SVC
        elif model_name == 'knn':
            from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
            return KNeighborsRegressor if is_regression else KNeighborsClassifier
        elif model_name == 'decision_tree':
            from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
            return DecisionTreeRegressor if is_regression else DecisionTreeClassifier
        elif model_name == 'xgboost':
            from xgboost import XGBClassifier, XGBRegressor
            return XGBRegressor if is_regression else XGBClassifier
        elif model_name == 'lightgbm':
            from lightgbm import LGBMClassifier, LGBMRegressor
            return LGBMRegressor if is_regression else LGBMClassifier
        elif model_name == 'catboost':
            from catboost import CatBoostClassifier, CatBoostRegressor
            return CatBoostRegressor if is_regression else CatBoostClassifier
        elif model_name == 'hist_gradient_boosting':
            from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
            return HistGradientBoostingRegressor if is_regression else HistGradientBoostingClassifier
            
        # Default fallback
        from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
        return RandomForestRegressor if is_regression else RandomForestClassifier

    def _get_scoring(self, task_type: TaskType) -> str:
        """Get sklearn scoring string for a task type."""
        return {
            TaskType.REGRESSION: 'neg_root_mean_squared_error',
            TaskType.BINARY_CLASSIFICATION: 'roc_auc',
            TaskType.MULTICLASS_CLASSIFICATION: 'accuracy',
            TaskType.MULTILABEL_CLASSIFICATION: 'f1_weighted',
            TaskType.CLUSTERING: None,
        }.get(task_type, 'accuracy')

    def _evaluate_model(self, model: Any, model_name: str, task_type: TaskType,
                        X_test: Optional[np.ndarray], y_test: Optional[np.ndarray],
                        X_train: Optional[np.ndarray], y_train: Optional[np.ndarray]) -> Dict[str, float]:
        if X_test is None or y_test is None:
            return {}
        try:
            y_pred = model.predict(X_test)
            # Loss and optimizer
            if task_type in [TaskType.BINARY_CLASSIFICATION, TaskType.MULTICLASS_CLASSIFICATION, TaskType.COMPUTER_VISION, TaskType.NLP]:
                loss_fn = nn.CrossEntropyLoss()
            else:
                loss_fn = nn.MSELoss()
            if task_type == TaskType.REGRESSION:
                return compute_regression_metrics(y_test, y_pred)
            elif task_type in [TaskType.BINARY_CLASSIFICATION, TaskType.MULTICLASS_CLASSIFICATION,
                               TaskType.MULTILABEL_CLASSIFICATION]:
                y_proba = model.predict_proba(X_test) if hasattr(model, 'predict_proba') else None
                return compute_classification_metrics(y_test, y_pred, y_proba)
            elif task_type == TaskType.CLUSTERING:
                labels = model.labels_ if hasattr(model, 'labels_') else y_pred
                return compute_clustering_metrics(X_test, labels)
            return {}
        except Exception as e:
            logger.warning(f"  Evaluation failed: {e}")
            return {}

    def _generate_eval_plots(self, task_type: TaskType, model: Any, model_name: str,
                             X_test: Optional[np.ndarray], y_test: Optional[np.ndarray],
                             X_train: Optional[np.ndarray], y_train: Optional[np.ndarray]):
        if X_test is None or y_test is None:
            return
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test) if hasattr(model, 'predict_proba') else None

        if task_type == TaskType.REGRESSION:
            feat_imp = model.feature_importances_ if hasattr(model, 'feature_importances_') else None
            self.evaluator.evaluate('regression', model_name, y_true=y_test, y_pred=y_pred,
                                   feature_importance=feat_imp)
        elif task_type == TaskType.BINARY_CLASSIFICATION:
            self.evaluator.evaluate('binary_classification', model_name,
                                   y_true=y_test, y_pred=y_pred, y_proba=y_proba)
        elif task_type == TaskType.MULTICLASS_CLASSIFICATION:
            self.evaluator.evaluate('multiclass_classification', model_name,
                                   y_true=y_test, y_pred=y_pred, y_proba=y_proba)
        elif task_type == TaskType.CLUSTERING:
            labels = model.labels_ if hasattr(model, 'labels_') else y_pred
            self.evaluator.evaluate('clustering', model_name, X=X_test, labels=labels)

    def _print_metrics_table(self, model_name: str, metrics: Dict[str, float]):
        print(f"\n  +- {model_name} Metrics -{'-'*(40 - len(model_name))}+")
        for k, v in metrics.items():
            print(f"  | {k.upper():<20} | {v:>15.4f} |")
        print(f"  +{'-'*41}+")

    def _print_leaderboard(self, leaderboard: List[Dict[str, Any]]):
        if not leaderboard:
            return
        print(f"  ║  {'Model':<30} {'CV Mean':>10} {'CV Std':>10} {'Time(s)':>10}  ║")
        print(f"  ╠{'═'*70}╣")
        for i, row in enumerate(leaderboard):
            mark = "*" if i == 0 else " "
            print(f"  ║  {mark} {row['model']:<28} {row.get('cv_mean', 0):>10.4f} "
                  f"{row.get('cv_std', 0):>10.4f} {row.get('cv_time_s', 0):>10.1f}  ║")
        print(f"  ╚{'═'*70}╝\n")

    def _print_final_summary(self, state: AutoMLState):
        print(f"\n{'═'*60}")
        print(f"  AutoML Run Complete")
        print(f"{'═'*60}")
        print(f"  Task:  {state.get('task_type', 'unknown')}")
        print(f"  Model: {state.get('model_name', 'unknown')}")
        print(f"  Time:  {state.get('training_time', 0):.1f}s")
        metrics = state.get('metrics', {})
        for k, v in list(metrics.items())[:5]:
            print(f"  {k:<20} {v:.6f}")
        if state.get('report_path'):
            print(f"\n  [REPORT] Report: {state['report_path']}")
        if state.get('model_path'):
            print(f"  [SAVE] Model:  {state['model_path']}")
        print(f"{'═'*60}\n")

    # ─── Build LangGraph Workflow ──────────────────────────────────────────────

    def build_graph(self, include_hpo: bool = False, include_benchmark: bool = False):
        """Build LangGraph StateGraph workflow."""
        if not HAS_LANGGRAPH:
            raise ImportError("langgraph not installed. Run: pip install langgraph")

        graph = StateGraph(AutoMLState)

        # Add nodes
        graph.add_node("load_data", self.load_data)
        graph.add_node("profile_data", self.profile_data)
        graph.add_node("recommend_models", self.recommend_models)
        graph.add_node("preprocess", self.preprocess)
        graph.add_node("train_ml_model", self.train_ml_model)
        graph.add_node("generate_report", self.generate_report)

        if include_hpo:
            graph.add_node("run_hpo", self.run_hpo)
        if include_benchmark:
            graph.add_node("benchmark_all_models", self.benchmark_all_models)

        # Wire edges
        graph.set_entry_point("load_data")
        graph.add_edge("load_data", "profile_data")
        graph.add_edge("profile_data", "recommend_models")
        graph.add_edge("recommend_models", "preprocess")
        graph.add_edge("preprocess", "train_ml_model")

        if include_benchmark:
            graph.add_edge("train_ml_model", "benchmark_all_models")
            if include_hpo:
                graph.add_edge("benchmark_all_models", "run_hpo")
                graph.add_edge("run_hpo", "generate_report")
            else:
                graph.add_edge("benchmark_all_models", "generate_report")
        elif include_hpo:
            graph.add_edge("train_ml_model", "run_hpo")
            graph.add_edge("run_hpo", "generate_report")
        else:
            graph.add_edge("train_ml_model", "generate_report")

        graph.add_edge("generate_report", END)
        self._graph = graph.compile()
        return self._graph

    def run(self, initial_state: Dict[str, Any],
            include_hpo: bool = False,
            include_benchmark: bool = False) -> AutoMLState:
        """Run full AutoML pipeline."""
        logger.info("\n[START] Starting AutoML Pipeline")
        logger.info(f"   Task:   {initial_state.get('task_type')}")
        logger.info(f"   Budget: {self.budget}")
        logger.info(f"   HPO:    {self.hpo_method if include_hpo else 'disabled'}")

        graph = self.build_graph(include_hpo, include_benchmark)
        full_state: AutoMLState = {
            'task_type': None, 'data_type': None, 'dataset_profile': None,
            'df': None, 'X_train': None, 'X_test': None,
            'y_train': None, 'y_test': None, 'target_col': None,
            'feature_cols': None, 'model': None, 'config': None,
            'results': {}, 'metrics': {}, 'recommendations': [],
            'model_name': None, 'model_path': None, 'training_time': None,
            'report': None, 'report_path': None,
            'analysis_steps': [], 'warnings_log': [], 'errors_log': []
        }
        full_state.update(initial_state)
        result = graph.invoke(full_state)
        return result

    def run_dl_pipeline(self, initial_state: Dict[str, Any]) -> AutoMLState:
        """Run DL-only pipeline without LangGraph."""
        logger.info("\n[DL] Starting DL Pipeline")
        state = initial_state.copy()
        for step in [self.load_data, self.profile_data, self.recommend_models,
                     self.preprocess, self.train_dl_model, self.generate_report]:
            state = step(state)
        return state

    def run_timeseries_pipeline(self, initial_state: Dict[str, Any]) -> AutoMLState:
        """Run time-series pipeline."""
        logger.info("\n[CHART] Starting Time-Series Pipeline")
        state = initial_state.copy()
        for step in [self.load_data, self.profile_data, self.recommend_models,
                     self.train_timeseries_model, self.generate_report]:
            state = step(state)
        return state


# ─── Type hint for Any ───────────────────────────────────────────────────────
from typing import Any
