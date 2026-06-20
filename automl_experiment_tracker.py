"""
AutoML Experiment Tracker — Extended with TensorBoard Support
Multi-backend tracking: CSV, JSON, MLflow, Weights & Biases, TensorBoard
Provides unified tracking API that auto-detects available backends.
"""

import os
import json
import csv
import uuid
import time
import logging
from pathlib import Path
from typing import Dict, Any, List, Optional, Union
from dataclasses import dataclass, asdict
from datetime import datetime

from automl_core import logger, ExperimentRecord, TaskType

# ─── Optional backend guards ─────────────────────────────────────────────────
try:
    import mlflow
    HAS_MLFLOW = True
except ImportError:
    HAS_MLFLOW = False

try:
    import wandb
    HAS_WANDB = True
except ImportError:
    HAS_WANDB = False

try:
    from torch.utils.tensorboard import SummaryWriter
    import torch
    HAS_TENSORBOARD = True
except ImportError:
    try:
        from tensorboardX import SummaryWriter
        HAS_TENSORBOARD = True
    except ImportError:
        HAS_TENSORBOARD = False


# ==================== BASE TRACKER ====================

class BaseTracker:
    """Base interface for all experiment trackers."""

    def start_run(self, run_name: str, config: Dict[str, Any]) -> str:
        raise NotImplementedError

    def log_metrics(self, metrics: Dict[str, float], step: Optional[int] = None):
        raise NotImplementedError

    def log_params(self, params: Dict[str, Any]):
        raise NotImplementedError

    def log_artifact(self, local_path: str, artifact_name: Optional[str] = None):
        raise NotImplementedError

    def end_run(self):
        raise NotImplementedError


# ==================== CSV / JSON TRACKER ====================

class LocalFileTracker(BaseTracker):
    """Tracks experiments to local CSV and JSON files."""

    def __init__(self, output_dir: str = './experiments'):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._current_run_id: Optional[str] = None
        self._current_record: Dict[str, Any] = {}
        self._all_metrics: List[Dict[str, Any]] = []
        self._experiments_file = self.output_dir / 'experiments.csv'
        self._metrics_file: Optional[Path] = None

    def start_run(self, run_name: str, config: Dict[str, Any]) -> str:
        self._current_run_id = str(uuid.uuid4())[:8]
        self._current_record = {
            'run_id': self._current_run_id,
            'run_name': run_name,
            'timestamp': datetime.now().isoformat(),
            **config
        }
        self._all_metrics = []
        self._metrics_file = self.output_dir / f'run_{self._current_run_id}_metrics.csv'
        logger.info(f"[LocalTracker] Run started: {run_name} ({self._current_run_id})")
        return self._current_run_id

    def log_metrics(self, metrics: Dict[str, float], step: Optional[int] = None):
        row = {'step': step or 0, **metrics}
        self._all_metrics.append(row)
        self._current_record.update(metrics)

    def log_params(self, params: Dict[str, Any]):
        self._current_record.update({f'param_{k}': v for k, v in params.items()})

    def log_artifact(self, local_path: str, artifact_name: Optional[str] = None):
        name = artifact_name or Path(local_path).name
        self._current_record[f'artifact_{name}'] = local_path
        logger.info(f"[LocalTracker] Artifact logged: {name}")

    def end_run(self):
        """Save experiment record and metrics to files."""
        # Append to experiments CSV
        is_new = not self._experiments_file.exists()
        with open(self._experiments_file, 'a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(self._current_record.keys()))
            if is_new:
                writer.writeheader()
            writer.writerow(self._current_record)

        # Save per-run JSON
        json_path = self.output_dir / f'run_{self._current_run_id}.json'
        with open(json_path, 'w') as f:
            json.dump(self._current_record, f, indent=2, default=str)

        # Save metrics CSV
        if self._all_metrics and self._metrics_file:
            with open(self._metrics_file, 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=list(self._all_metrics[0].keys()))
                writer.writeheader()
                writer.writerows(self._all_metrics)

        logger.info(f"[LocalTracker] Run saved -> {json_path}")


# ==================== MLFLOW TRACKER ====================

class MLflowTracker(BaseTracker):
    """MLflow experiment tracking backend."""

    def __init__(self, tracking_uri: str = './mlruns', experiment_name: str = 'AutoML'):
        if not HAS_MLFLOW:
            raise ImportError("mlflow not installed. Run: pip install mlflow")
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(experiment_name)
        self._run = None

    def start_run(self, run_name: str, config: Dict[str, Any]) -> str:
        self._run = mlflow.start_run(run_name=run_name)
        mlflow.log_params({k: str(v)[:250] for k, v in config.items()})
        logger.info(f"[MLflow] Run started: {run_name}")
        return self._run.info.run_id

    def log_metrics(self, metrics: Dict[str, float], step: Optional[int] = None):
        mlflow.log_metrics({k: float(v) for k, v in metrics.items()}, step=step)

    def log_params(self, params: Dict[str, Any]):
        mlflow.log_params({k: str(v)[:250] for k, v in params.items()})

    def log_artifact(self, local_path: str, artifact_name: Optional[str] = None):
        mlflow.log_artifact(local_path)

    def end_run(self):
        mlflow.end_run()
        logger.info("[MLflow] Run ended")


# ==================== WANDB TRACKER ====================

class WandBTracker(BaseTracker):
    """Weights & Biases experiment tracking backend."""

    def __init__(self, project: str = 'automl', entity: Optional[str] = None):
        if not HAS_WANDB:
            raise ImportError("wandb not installed. Run: pip install wandb")
        self.project = project
        self.entity = entity
        self._run = None

    def start_run(self, run_name: str, config: Dict[str, Any]) -> str:
        self._run = wandb.init(
            project=self.project, entity=self.entity,
            name=run_name, config=config, reinit=True
        )
        logger.info(f"[W&B] Run started: {run_name}")
        return self._run.id

    def log_metrics(self, metrics: Dict[str, float], step: Optional[int] = None):
        wandb.log(metrics, step=step)

    def log_params(self, params: Dict[str, Any]):
        wandb.config.update(params, allow_val_change=True)

    def log_artifact(self, local_path: str, artifact_name: Optional[str] = None):
        name = artifact_name or Path(local_path).name
        artifact = wandb.Artifact(name, type='model')
        artifact.add_file(local_path)
        self._run.log_artifact(artifact) if self._run else None

    def end_run(self):
        if self._run:
            wandb.finish()
        logger.info("[W&B] Run ended")


# ==================== TENSORBOARD TRACKER ====================

class TensorBoardTracker(BaseTracker):
    """TensorBoard experiment tracking backend."""

    def __init__(self, log_dir: str = './tensorboard_logs'):
        if not HAS_TENSORBOARD:
            raise ImportError(
                "tensorboard not installed. Run: pip install tensorboard\n"
                "Or: pip install tensorboardX"
            )
        self.log_dir = log_dir
        self._writer: Optional[SummaryWriter] = None
        self._run_name: Optional[str] = None

    def start_run(self, run_name: str, config: Dict[str, Any]) -> str:
        self._run_name = run_name
        run_dir = str(Path(self.log_dir) / run_name / datetime.now().strftime('%Y%m%d_%H%M%S'))
        self._writer = SummaryWriter(log_dir=run_dir)
        # Log hyperparameters as text
        config_str = '\n'.join(f'{k}: {v}' for k, v in config.items())
        self._writer.add_text('Hyperparameters', config_str)
        logger.info(f"[TensorBoard] Run started: {run_name} -> {run_dir}")
        return run_dir

    def log_metrics(self, metrics: Dict[str, float], step: Optional[int] = None):
        if self._writer and step is not None:
            for k, v in metrics.items():
                self._writer.add_scalar(k, float(v), global_step=step)

    def log_params(self, params: Dict[str, Any]):
        if self._writer:
            config_str = '\n'.join(f'{k}: {v}' for k, v in params.items())
            self._writer.add_text('Params', config_str)

    def log_artifact(self, local_path: str, artifact_name: Optional[str] = None):
        logger.info(f"[TensorBoard] Artifact noted (not uploaded): {local_path}")

    def log_image(self, tag: str, image_np: 'np.ndarray', step: int = 0):
        """Log an image (HWC numpy array) to TensorBoard."""
        if self._writer:
            import numpy as np
            if image_np.ndim == 3:
                image_np = np.transpose(image_np, (2, 0, 1))  # CHW
            self._writer.add_image(tag, image_np, global_step=step)

    def log_histogram(self, tag: str, values: 'np.ndarray', step: int = 0):
        """Log a histogram of values."""
        if self._writer:
            self._writer.add_histogram(tag, values, global_step=step)

    def log_figure(self, tag: str, figure: Any, step: int = 0):
        """Log a matplotlib figure."""
        if self._writer:
            self._writer.add_figure(tag, figure, global_step=step)

    def end_run(self):
        if self._writer:
            self._writer.flush()
            self._writer.close()
        logger.info("[TensorBoard] Run ended")


# ==================== MULTI-BACKEND TRACKER ====================

class MultiExperimentTracker:
    """Unified tracker that routes to all configured backends."""

    def __init__(
        self,
        output_dir: str = './experiments',
        use_mlflow: bool = False,
        use_wandb: bool = False,
        use_tensorboard: bool = False,
        mlflow_tracking_uri: str = './mlruns',
        mlflow_experiment: str = 'AutoML',
        wandb_project: str = 'automl',
        tensorboard_log_dir: str = './tensorboard_logs',
    ):
        self._trackers: List[BaseTracker] = []
        self._local = LocalFileTracker(output_dir)
        self._trackers.append(self._local)

        if use_mlflow and HAS_MLFLOW:
            try:
                self._trackers.append(MLflowTracker(mlflow_tracking_uri, mlflow_experiment))
                logger.info("[MultiTracker] MLflow enabled")
            except Exception as e:
                logger.warning(f"[MultiTracker] MLflow failed: {e}")

        if use_wandb and HAS_WANDB:
            try:
                self._trackers.append(WandBTracker(wandb_project))
                logger.info("[MultiTracker] W&B enabled")
            except Exception as e:
                logger.warning(f"[MultiTracker] W&B failed: {e}")

        if use_tensorboard and HAS_TENSORBOARD:
            try:
                self._trackers.append(TensorBoardTracker(tensorboard_log_dir))
                logger.info("[MultiTracker] TensorBoard enabled")
            except Exception as e:
                logger.warning(f"[MultiTracker] TensorBoard failed: {e}")

    def start_run(self, run_name: str, config: Dict[str, Any]) -> Dict[str, str]:
        """Start run on all backends."""
        run_ids: Dict[str, str] = {}
        for tracker in self._trackers:
            try:
                run_id = tracker.start_run(run_name, config)
                run_ids[tracker.__class__.__name__] = run_id
            except Exception as e:
                logger.warning(f"[MultiTracker] {tracker.__class__.__name__}.start_run failed: {e}")
        return run_ids

    def log_metrics(self, metrics: Dict[str, float], step: Optional[int] = None):
        """Log metrics to all backends."""
        for tracker in self._trackers:
            try:
                tracker.log_metrics(metrics, step)
            except Exception as e:
                logger.debug(f"[MultiTracker] log_metrics failed in {tracker.__class__.__name__}: {e}")

    def log_params(self, params: Dict[str, Any]):
        """Log parameters to all backends."""
        for tracker in self._trackers:
            try:
                tracker.log_params(params)
            except Exception as e:
                logger.debug(f"[MultiTracker] log_params failed: {e}")

    def log_artifact(self, local_path: str, artifact_name: Optional[str] = None):
        """Log artifact to all backends."""
        for tracker in self._trackers:
            try:
                tracker.log_artifact(local_path, artifact_name)
            except Exception as e:
                logger.debug(f"[MultiTracker] log_artifact failed: {e}")

    def end_run(self):
        """End run on all backends."""
        for tracker in self._trackers:
            try:
                tracker.end_run()
            except Exception as e:
                logger.debug(f"[MultiTracker] end_run failed: {e}")

    def load_all_experiments(self) -> 'pd.DataFrame':
        """Load all saved experiments from local CSV."""
        import pandas as pd
        csv_path = self._local._experiments_file
        if csv_path.exists():
            return pd.read_csv(csv_path)
        return pd.DataFrame()

    def get_best_experiment(self, metric: str = 'accuracy',
                           higher_is_better: bool = True) -> Optional[Dict[str, Any]]:
        """Find best experiment by metric."""
        df = self.load_all_experiments()
        if df.empty or metric not in df.columns:
            return None
        if higher_is_better:
            idx = df[metric].idxmax()
        else:
            idx = df[metric].idxmin()
        return df.iloc[idx].to_dict()


# ==================== CAPABILITY SUMMARY ====================

def get_tracker_capabilities() -> Dict[str, bool]:
    """Return available tracking backends."""
    return {
        'local_csv_json': True,
        'mlflow': HAS_MLFLOW,
        'wandb': HAS_WANDB,
        'tensorboard': HAS_TENSORBOARD,
    }


def print_tracker_capabilities():
    caps = get_tracker_capabilities()
    print("\n=== Experiment Tracking Backends ===")
    for backend, available in caps.items():
        status = "OK" if available else "X"
        print(f"  [{status}] {backend}")
    print()
