"""
AutoML Real-Time Training Monitor — Extended
Live matplotlib plots, rich terminal tables, per-task dashboards:
- General: loss/metric/LR/GPU curves
- Classification: confusion matrix, ROC, PR curves
- Regression: actual vs predicted, residuals
- Clustering: silhouette, cluster formation
- HPO: trial history, convergence, parameter importance
- Time-Series: forecast vs actual, rolling MAE
All plots auto-refresh via matplotlib FuncAnimation.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('TkAgg' if __name__ == '__main__' else 'Agg')
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import matplotlib.gridspec as gridspec
from matplotlib.figure import Figure
from collections import deque
from typing import Dict, Any, List, Optional, Callable, Tuple
from dataclasses import dataclass, field
from threading import Thread, Lock, Event
from queue import Queue, Empty
import json
import time
import sys
from pathlib import Path
from datetime import datetime

try:
    import plotly.graph_objects as go
    import plotly.subplots as sp
    HAS_PLOTLY = True
except ImportError:
    HAS_PLOTLY = False

try:
    from rich.console import Console
    from rich.table import Table
    from rich.live import Live
    from rich.panel import Panel
    from rich.progress import Progress, SpinnerColumn, BarColumn, TextColumn, TimeElapsedColumn
    from rich import print as rprint
    HAS_RICH = True
except ImportError:
    HAS_RICH = False

import warnings
warnings.filterwarnings('ignore')

# ─── Dark style ──────────────────────────────────────────────────────────────
plt.rcParams.update({
    'figure.facecolor': '#0F172A',
    'axes.facecolor': '#1E293B',
    'axes.edgecolor': '#334155',
    'axes.labelcolor': '#CBD5E1',
    'xtick.color': '#94A3B8',
    'ytick.color': '#94A3B8',
    'grid.color': '#334155',
    'grid.alpha': 0.4,
    'text.color': '#F1F5F9',
    'lines.linewidth': 1.8,
    'legend.facecolor': '#1E293B',
    'legend.edgecolor': '#334155',
    'legend.fontsize': 8,
})
_C = {
    'train': '#4F46E5',   # indigo
    'val': '#F59E0B',     # amber
    'lr': '#10B981',      # emerald
    'gpu': '#EF4444',     # red
    'vram': '#8B5CF6',    # violet
    'best': '#06B6D4',    # cyan
}


# ==================== METRICS BUFFER ====================

@dataclass
class MetricsBuffer:
    """Thread-safe circular buffer for training metrics."""
    max_size: int = 2000

    epochs:       deque = field(default_factory=lambda: deque(maxlen=2000))
    iterations:   deque = field(default_factory=lambda: deque(maxlen=2000))
    train_loss:   deque = field(default_factory=lambda: deque(maxlen=2000))
    val_loss:     deque = field(default_factory=lambda: deque(maxlen=2000))
    train_metric: deque = field(default_factory=lambda: deque(maxlen=2000))
    val_metric:   deque = field(default_factory=lambda: deque(maxlen=2000))
    learning_rate: deque = field(default_factory=lambda: deque(maxlen=2000))
    gpu_usage:    deque = field(default_factory=lambda: deque(maxlen=2000))
    vram_usage:   deque = field(default_factory=lambda: deque(maxlen=2000))
    gradient_norm: deque = field(default_factory=lambda: deque(maxlen=2000))
    throughput:   deque = field(default_factory=lambda: deque(maxlen=2000))

    def add(self, epoch: int, iteration: int, train_loss: float, val_loss: float,
            train_metric: float = 0.0, val_metric: float = 0.0,
            learning_rate: float = 0.0, gpu_usage: float = 0.0,
            vram_usage: float = 0.0, gradient_norm: float = 0.0,
            throughput: float = 0.0):
        self.epochs.append(epoch)
        self.iterations.append(iteration)
        self.train_loss.append(train_loss)
        self.val_loss.append(val_loss)
        self.train_metric.append(train_metric)
        self.val_metric.append(val_metric)
        self.learning_rate.append(learning_rate)
        self.gpu_usage.append(gpu_usage)
        self.vram_usage.append(vram_usage)
        self.gradient_norm.append(gradient_norm)
        self.throughput.append(throughput)

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame({
            'epoch': list(self.epochs),
            'iteration': list(self.iterations),
            'train_loss': list(self.train_loss),
            'val_loss': list(self.val_loss),
            'train_metric': list(self.train_metric),
            'val_metric': list(self.val_metric),
            'learning_rate': list(self.learning_rate),
            'gpu_usage': list(self.gpu_usage),
            'vram_usage': list(self.vram_usage),
            'gradient_norm': list(self.gradient_norm),
            'throughput': list(self.throughput),
        })

    def clear(self):
        for d in [self.epochs, self.iterations, self.train_loss, self.val_loss,
                  self.train_metric, self.val_metric, self.learning_rate,
                  self.gpu_usage, self.vram_usage, self.gradient_norm, self.throughput]:
            d.clear()


# ==================== TRAINING MONITOR ====================

class TrainingMonitor:
    """Core monitor: logs metrics, manages early stopping state."""

    def __init__(self, model_type: str, task_type: str, output_dir: str = './training_logs'):
        self.model_type = model_type
        self.task_type = task_type
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.metrics_buffer = MetricsBuffer()
        self.lock = Lock()
        self.is_running = False
        self.pause_event = Event()
        self.stop_event = Event()

        self.best_loss = float('inf')
        self.best_metric = 0.0
        self.no_improve_count = 0
        self.start_time: Optional[float] = None
        self.epoch_times: deque = deque(maxlen=10)
        self._last_epoch_start: Optional[float] = None

    def start(self):
        self.is_running = True
        self.start_time = time.time()
        self._print_header()

    def _print_header(self):
        print(f"\n{'='*70}")
        print(f"  [START] Training: {self.model_type}  |  Task: {self.task_type}")
        print(f"  Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"{'='*70}")
        print(f"  {'EPOCH':>6} | {'ITER':>8} | {'TR LOSS':>10} | {'VL LOSS':>10} | {'TR MET':>8} | {'VL MET':>8} | {'LR':>10} | {'TIME':>8} | {'STATUS'}")
        print(f"  {'-'*100}")

    def log_metrics(self, epoch: int, iteration: int,
                    train_loss: float, val_loss: float,
                    train_metric: float = 0.0, val_metric: float = 0.0,
                    learning_rate: float = 0.0, gpu_usage: float = 0.0,
                    vram_usage: float = 0.0, gradient_norm: float = 0.0,
                    throughput: float = 0.0):
        """Log metrics (thread-safe)."""
        with self.lock:
            self.metrics_buffer.add(
                epoch, iteration, train_loss, val_loss, train_metric, val_metric,
                learning_rate, gpu_usage, vram_usage, gradient_norm, throughput
            )
            improved = val_loss < self.best_loss
            if improved:
                self.best_loss = val_loss
                self.no_improve_count = 0
            else:
                self.no_improve_count += 1

            if val_metric > self.best_metric:
                self.best_metric = val_metric

            self._print_row(epoch, iteration, train_loss, val_loss,
                           train_metric, val_metric, learning_rate, improved)

    def _print_row(self, epoch, iteration, train_loss, val_loss,
                  train_metric, val_metric, lr, improved):
        elapsed = time.time() - (self.start_time or time.time())
        h, rem = divmod(int(elapsed), 3600)
        m, s = divmod(rem, 60)
        status = '* BEST' if improved else f'no_imp:{self.no_improve_count}'
        print(
            f"  {epoch:>6} | {iteration:>8} | {train_loss:>10.6f} | {val_loss:>10.6f} | "
            f"{train_metric:>8.4f} | {val_metric:>8.4f} | {lr:>10.2e} | "
            f"{h:02d}:{m:02d}:{s:02d} | {status}"
        )

    def pause(self):
        self.pause_event.set()
        print("  [PAUSE]  Training paused")

    def resume(self):
        self.pause_event.clear()
        print("  [PLAY]  Training resumed")

    def stop(self):
        self.stop_event.set()
        self.is_running = False
        elapsed = self.epoch_times[-1] - self.start_time if self.epoch_times else 0.0
        print(f"\n  [STOP]  Training stopped after {elapsed:.1f}s")
        print(f"  Best Loss: {self.best_loss:.6f} | Best Metric: {self.best_metric:.4f}")
        print(f"{'='*70}\n")

    def get_metrics_dataframe(self) -> pd.DataFrame:
        with self.lock:
            return self.metrics_buffer.to_dataframe()

    def save_metrics(self, filename: Optional[str] = None) -> str:
        if filename is None:
            filename = f"metrics_{self.model_type}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        path = self.output_dir / filename
        df = self.get_metrics_dataframe()
        df.to_csv(path, index=False)
        print(f"  [SAVE] Metrics saved -> {path}")
        return str(path)

    def generate_report(self) -> Dict[str, Any]:
        df = self.get_metrics_dataframe()
        return {
            'model_type': self.model_type,
            'task_type': self.task_type,
            'total_epochs': int(df['epoch'].max()) if not df.empty else 0,
            'best_loss': self.best_loss,
            'best_metric': self.best_metric,
            'total_time': time.time() - (self.start_time or time.time()),
            'no_improve_count': self.no_improve_count,
        }


# ==================== LIVE VISUALIZER ====================

class TrainingVisualizer:
    """Live matplotlib visualization for training curves."""

    def __init__(self, monitor: TrainingMonitor, figsize: Tuple[int, int] = (18, 10)):
        self.monitor = monitor
        self.figsize = figsize
        self.output_dir = monitor.output_dir
        self._ani = None

    def plot_training_curves(self, save_path: Optional[str] = None) -> Optional[Figure]:
        """Static plot of training curves after training."""
        df = self.monitor.get_metrics_dataframe()
        if df.empty:
            return None

        fig = plt.figure(figsize=self.figsize)
        fig.suptitle(f'Training Dashboard — {self.monitor.model_type}', color='white', fontsize=14, weight='bold')
        gs = gridspec.GridSpec(2, 4, figure=fig)

        epochs = list(df['epoch'])

        # Loss curves
        ax1 = fig.add_subplot(gs[0, :2])
        ax1.plot(epochs, list(df['train_loss']), color=_C['train'], label='Train Loss')
        ax1.plot(epochs, list(df['val_loss']), color=_C['val'], label='Val Loss')
        ax1.set_title('Loss'); ax1.legend(); ax1.grid(True)

        # Metric curves
        ax2 = fig.add_subplot(gs[0, 2:])
        ax2.plot(epochs, list(df['train_metric']), color=_C['train'], label='Train Metric')
        ax2.plot(epochs, list(df['val_metric']), color=_C['val'], label='Val Metric')
        ax2.set_title('Metric'); ax2.legend(); ax2.grid(True)

        # LR schedule
        ax3 = fig.add_subplot(gs[1, 0])
        if sum(df['learning_rate']) > 0:
            ax3.semilogy(epochs, list(df['learning_rate']), color=_C['lr'])
        ax3.set_title('Learning Rate'); ax3.grid(True)

        # GPU/VRAM
        ax4 = fig.add_subplot(gs[1, 1])
        if sum(df['gpu_usage']) > 0:
            ax4.plot(epochs, list(df['gpu_usage']), color=_C['gpu'], label='GPU %')
            ax4.plot(epochs, list(df['vram_usage']), color=_C['vram'], label='VRAM %')
            ax4.legend()
        ax4.set_title('GPU/VRAM'); ax4.grid(True)

        # Gradient norm
        ax5 = fig.add_subplot(gs[1, 2])
        if sum(df['gradient_norm']) > 0:
            ax5.plot(epochs, list(df['gradient_norm']), color='#F97316')
        ax5.set_title('Gradient Norm'); ax5.grid(True)

        # Throughput
        ax6 = fig.add_subplot(gs[1, 3])
        if sum(df['throughput']) > 0:
            ax6.plot(epochs, list(df['throughput']), color='#A78BFA')
        ax6.set_title('Throughput (samples/s)'); ax6.grid(True)

        if save_path is None:
            save_path = str(self.output_dir / f"{self.monitor.model_type}_training_curves.png")
        fig.tight_layout()
        fig.savefig(save_path, dpi=150, bbox_inches='tight', facecolor=fig.get_facecolor())
        plt.close(fig)
        print(f"  [STATS] Training curves saved -> {save_path}")
        return fig

    def start_live_animation(self, interval_ms: int = 1000) -> animation.FuncAnimation:
        """Start non-blocking live animation of training curves."""
        fig, axes = plt.subplots(2, 2, figsize=(14, 8))
        fig.suptitle(f'Live Training — {self.monitor.model_type}', color='white', fontsize=13)
        plt.ion()

        def update(frame):
            df = self.monitor.get_metrics_dataframe()
            if df.empty:
                return

            for ax in axes.flat:
                ax.cla()

            epochs = list(df['epoch'])
            axes[0, 0].plot(epochs, list(df['train_loss']), color=_C['train'], label='Train')
            axes[0, 0].plot(epochs, list(df['val_loss']), color=_C['val'], label='Val')
            axes[0, 0].set_title('Loss'); axes[0, 0].legend(); axes[0, 0].grid(True)

            axes[0, 1].plot(epochs, list(df['train_metric']), color=_C['train'], label='Train')
            axes[0, 1].plot(epochs, list(df['val_metric']), color=_C['val'], label='Val')
            axes[0, 1].set_title('Metric'); axes[0, 1].legend(); axes[0, 1].grid(True)

            if sum(df['learning_rate']) > 0:
                axes[1, 0].semilogy(epochs, list(df['learning_rate']), color=_C['lr'])
            axes[1, 0].set_title('Learning Rate'); axes[1, 0].grid(True)

            if sum(df['gpu_usage']) > 0:
                axes[1, 1].plot(epochs, list(df['gpu_usage']), color=_C['gpu'], label='GPU%')
                axes[1, 1].plot(epochs, list(df['vram_usage']), color=_C['vram'], label='VRAM%')
                axes[1, 1].legend()
            axes[1, 1].set_title('GPU/VRAM'); axes[1, 1].grid(True)

            fig.canvas.draw_idle()

        self._ani = animation.FuncAnimation(fig, update, interval=interval_ms, cache_frame_data=False)
        return self._ani

    def plot_interactive_dashboard(self, save_path: Optional[str] = None):
        """Create interactive Plotly HTML dashboard."""
        if not HAS_PLOTLY:
            return
        df = self.monitor.get_metrics_dataframe()
        if df.empty:
            return

        fig = sp.make_subplots(
            rows=3, cols=2,
            subplot_titles=('Loss Curves', 'Metric Curves', 'Learning Rate',
                           'GPU/VRAM Usage', 'Gradient Norm', 'Throughput')
        )
        epochs = df['epoch']

        fig.add_trace(go.Scatter(x=epochs, y=df['train_loss'], name='Train Loss',
                                 line=dict(color='#4F46E5')), row=1, col=1)
        fig.add_trace(go.Scatter(x=epochs, y=df['val_loss'], name='Val Loss',
                                 line=dict(color='#F59E0B')), row=1, col=1)
        fig.add_trace(go.Scatter(x=epochs, y=df['train_metric'], name='Train Metric',
                                 line=dict(color='#4F46E5')), row=1, col=2)
        fig.add_trace(go.Scatter(x=epochs, y=df['val_metric'], name='Val Metric',
                                 line=dict(color='#F59E0B')), row=1, col=2)
        fig.add_trace(go.Scatter(x=epochs, y=df['learning_rate'], name='LR',
                                 line=dict(color='#10B981')), row=2, col=1)
        fig.add_trace(go.Scatter(x=epochs, y=df['gpu_usage'], name='GPU %',
                                 line=dict(color='#EF4444')), row=2, col=2)
        fig.add_trace(go.Scatter(x=epochs, y=df['vram_usage'], name='VRAM %',
                                 line=dict(color='#8B5CF6')), row=2, col=2)
        fig.add_trace(go.Scatter(x=epochs, y=df['gradient_norm'], name='Grad Norm',
                                 line=dict(color='#F97316')), row=3, col=1)
        fig.add_trace(go.Scatter(x=epochs, y=df['throughput'], name='Throughput',
                                 line=dict(color='#A78BFA')), row=3, col=2)

        fig.update_layout(
            height=900, title_text=f"Training Dashboard — {self.monitor.model_type}",
            paper_bgcolor='#0F172A', plot_bgcolor='#1E293B',
            font=dict(color='#F1F5F9'), showlegend=True
        )

        if save_path is None:
            ts = datetime.now().strftime('%Y%m%d_%H%M%S')
            save_path = str(self.monitor.output_dir / f"dashboard_{ts}.html")
        fig.write_html(save_path)
        print(f"  [WEB] Interactive dashboard saved -> {save_path}")


# ==================== CLASSIFICATION MONITOR ====================

class ClassificationMonitor:
    """Live monitoring panel for classification tasks."""

    def __init__(self, monitor: TrainingMonitor, n_classes: int = 2,
                 class_names: Optional[List[str]] = None):
        self.monitor = monitor
        self.n_classes = n_classes
        self.class_names = class_names or [f'C{i}' for i in range(n_classes)]
        self.output_dir = monitor.output_dir

    def plot_confusion_matrix(self, y_true: np.ndarray, y_pred: np.ndarray,
                              epoch: int, save: bool = True) -> str:
        from sklearn.metrics import confusion_matrix
        cm = confusion_matrix(y_true, y_pred)
        fig, ax = plt.subplots(figsize=(8, 6))
        im = ax.imshow(cm, cmap='Blues')
        ax.set_xticks(range(self.n_classes))
        ax.set_yticks(range(self.n_classes))
        ax.set_xticklabels(self.class_names, rotation=45, ha='right')
        ax.set_yticklabels(self.class_names)
        for i in range(self.n_classes):
            for j in range(self.n_classes):
                ax.text(j, i, str(cm[i, j]), ha='center', va='center',
                       color='white' if cm[i, j] > cm.max() / 2 else 'black', fontsize=10)
        ax.set_xlabel('Predicted'); ax.set_ylabel('Actual')
        ax.set_title(f'Confusion Matrix — Epoch {epoch}')
        fig.colorbar(im, ax=ax)
        path = str(self.output_dir / f'cm_epoch_{epoch:04d}.png')
        if save:
            fig.tight_layout()
            fig.savefig(path, dpi=100, bbox_inches='tight', facecolor='#0F172A')
        plt.close(fig)
        return path

    def plot_roc_curve(self, y_true: np.ndarray, y_proba: np.ndarray,
                       epoch: int) -> str:
        from sklearn.metrics import roc_curve, auc
        fig, ax = plt.subplots(figsize=(7, 6))
        if y_proba.ndim > 1 and self.n_classes == 2:
            proba = y_proba[:, 1]
            fpr, tpr, _ = roc_curve(y_true, proba)
            roc_auc = auc(fpr, tpr)
            ax.plot(fpr, tpr, color='#4F46E5', lw=2, label=f'AUC={roc_auc:.3f}')
            ax.plot([0, 1], [0, 1], 'r--', lw=1)
            ax.legend(); ax.grid(True)
        ax.set_xlabel('FPR'); ax.set_ylabel('TPR')
        ax.set_title(f'ROC Curve — Epoch {epoch}')
        path = str(self.output_dir / f'roc_epoch_{epoch:04d}.png')
        fig.tight_layout()
        fig.savefig(path, dpi=100, bbox_inches='tight', facecolor='#0F172A')
        plt.close(fig)
        return path


# ==================== REGRESSION MONITOR ====================

class RegressionMonitor:
    """Live monitoring for regression tasks."""

    def __init__(self, monitor: TrainingMonitor):
        self.monitor = monitor
        self.output_dir = monitor.output_dir

    def plot_actual_vs_predicted(self, y_true: np.ndarray, y_pred: np.ndarray, epoch: int) -> str:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        fig.suptitle(f'Regression Monitor — Epoch {epoch}', color='white', fontsize=12)

        axes[0].scatter(y_true, y_pred, alpha=0.4, s=8, color='#4F46E5')
        mn, mx = min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())
        axes[0].plot([mn, mx], [mn, mx], 'r--', lw=2)
        axes[0].set_xlabel('Actual'); axes[0].set_ylabel('Predicted')
        axes[0].set_title('Actual vs Predicted'); axes[0].grid(True)

        residuals = y_true - y_pred
        axes[1].hist(residuals, bins=30, color='#7C3AED', alpha=0.8, edgecolor='white')
        axes[1].set_xlabel('Residual'); axes[1].set_ylabel('Count')
        axes[1].set_title('Residual Distribution'); axes[1].grid(True)

        path = str(self.output_dir / f'reg_epoch_{epoch:04d}.png')
        fig.tight_layout()
        fig.savefig(path, dpi=100, bbox_inches='tight', facecolor='#0F172A')
        plt.close(fig)
        return path


# ==================== CLUSTERING MONITOR ====================

class ClusteringMonitor:
    """Live monitoring for clustering tasks (centroid movement, silhouette)."""

    def __init__(self, monitor: TrainingMonitor):
        self.monitor = monitor
        self.output_dir = monitor.output_dir
        self._centroid_history: List[np.ndarray] = []
        self._silhouette_history: List[float] = []

    def log_iteration(self, centroids: np.ndarray, labels: np.ndarray,
                      X: np.ndarray, iteration: int):
        self._centroid_history.append(centroids.copy())
        from automl_core import compute_clustering_metrics
        metrics = compute_clustering_metrics(X, labels)
        self._silhouette_history.append(metrics.get('silhouette_score', 0.0))
        print(f"  [Clustering iter {iteration}] Silhouette: {self._silhouette_history[-1]:.4f}")

    def plot_centroid_movement(self, X_2d: np.ndarray, final_labels: np.ndarray) -> str:
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        n = len(np.unique(final_labels))
        colors = plt.cm.tab10(np.linspace(0, 1, n))

        for lbl, col in zip(range(n), colors):
            mask = final_labels == lbl
            axes[0].scatter(X_2d[mask, 0], X_2d[mask, 1], s=8, alpha=0.5, color=col, label=f'C{lbl}')

        if self._centroid_history:
            for i, centroids in enumerate(self._centroid_history):
                alpha = 0.2 + 0.8 * i / max(len(self._centroid_history) - 1, 1)
                for c_idx, c in enumerate(centroids[:, :2]):
                    axes[0].scatter(*c, s=80, marker='x',
                                   color=colors[c_idx % len(colors)], alpha=alpha, linewidths=2)

        axes[0].legend(markerscale=2); axes[0].set_title('Centroid Movement'); axes[0].grid(True)

        if self._silhouette_history:
            axes[1].plot(self._silhouette_history, color='#10B981', lw=2)
            axes[1].set_xlabel('Iteration'); axes[1].set_ylabel('Silhouette Score')
            axes[1].set_title('Silhouette Score History'); axes[1].grid(True)

        path = str(self.output_dir / 'kmeans_centroid_evolution.png')
        fig.tight_layout()
        fig.savefig(path, dpi=120, bbox_inches='tight', facecolor='#0F172A')
        plt.close(fig)
        return path


# ==================== HPO MONITOR ====================

class HPOVisualizationMonitor:
    """Visualization for HPO trial history and convergence."""

    def __init__(self, output_dir: str = './training_logs/hpo'):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._trial_scores: List[float] = []
        self._best_scores: List[float] = []
        self._trial_nums: List[int] = []

    def log_trial(self, trial_num: int, score: float):
        self._trial_nums.append(trial_num)
        self._trial_scores.append(score)
        self._best_scores.append(max(self._trial_scores))

    def plot_convergence(self, model_name: str = 'model',
                        param_importance: Optional[Dict[str, float]] = None) -> str:
        fig, axes = plt.subplots(1, 2 if param_importance else 1, figsize=(14 if param_importance else 8, 6))
        if not isinstance(axes, np.ndarray):
            axes = [axes]

        axes[0].scatter(self._trial_nums, self._trial_scores, s=20, alpha=0.6,
                       color='#4F46E5', label='Trial Score')
        axes[0].plot(self._trial_nums, self._best_scores, color='#F59E0B', lw=2, label='Best Score')
        axes[0].set_xlabel('Trial'); axes[0].set_ylabel('Score')
        axes[0].set_title(f'HPO Convergence — {model_name}')
        axes[0].legend(); axes[0].grid(True)

        if param_importance and len(axes) > 1:
            sorted_imp = sorted(param_importance.items(), key=lambda x: x[1], reverse=True)
            params, importances = zip(*sorted_imp[:15]) if sorted_imp else ([], [])
            axes[1].barh(list(params), list(importances), color='#7C3AED')
            axes[1].set_title('Parameter Importance'); axes[1].grid(True, axis='x')

        path = str(self.output_dir / f'{model_name}_hpo_convergence.png')
        fig.tight_layout()
        fig.savefig(path, dpi=120, bbox_inches='tight', facecolor='#0F172A')
        plt.close(fig)
        print(f"  [CHART] HPO convergence saved -> {path}")
        return path


# ==================== TIME-SERIES MONITOR ====================

class TimeSeriesMonitor:
    """Live monitoring for time-series forecasting."""

    def __init__(self, monitor: TrainingMonitor):
        self.monitor = monitor
        self.output_dir = monitor.output_dir
        self._actual_history: List[float] = []
        self._forecast_history: List[float] = []
        self._mae_history: List[float] = []

    def log_step(self, actual: float, forecast: float):
        self._actual_history.append(actual)
        self._forecast_history.append(forecast)
        if len(self._actual_history) > 1:
            mae = float(np.mean(np.abs(np.array(self._actual_history) - np.array(self._forecast_history))))
            self._mae_history.append(mae)

    def plot_forecast(self, model_name: str = 'model') -> str:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        fig.suptitle(f'Time-Series Monitoring — {model_name}', color='white', fontsize=12)

        x = np.arange(len(self._actual_history))
        axes[0].plot(x, self._actual_history, color='#10B981', lw=1.5, label='Actual')
        axes[0].plot(x, self._forecast_history, color='#EF4444', lw=1.5, linestyle='--', label='Forecast')
        axes[0].legend(); axes[0].grid(True); axes[0].set_title('Actual vs Forecast')

        if self._mae_history:
            axes[1].plot(self._mae_history, color='#F59E0B', lw=1.5)
            axes[1].set_xlabel('Step'); axes[1].set_ylabel('Rolling MAE')
            axes[1].set_title('Rolling MAE'); axes[1].grid(True)

        path = str(self.output_dir / f'{model_name}_ts_monitor.png')
        fig.tight_layout()
        fig.savefig(path, dpi=120, bbox_inches='tight', facecolor='#0F172A')
        plt.close(fig)
        return path


# ==================== RICH TERMINAL MONITOR ====================

class RichTerminalMonitor:
    """Rich-library terminal live display (fallback to plain print if rich unavailable)."""

    def __init__(self, model_type: str, task_type: str):
        self.model_type = model_type
        self.task_type = task_type
        self._metrics: Dict[str, Any] = {}

    def update(self, metrics: Dict[str, Any]):
        self._metrics = metrics
        if HAS_RICH:
            self._render_rich(metrics)
        else:
            self._render_plain(metrics)

    def _render_rich(self, metrics: Dict[str, Any]):
        console = Console()
        table = Table(title=f"[bold cyan]{self.model_type}[/] — {self.task_type}", show_header=True)
        table.add_column("Metric", style="cyan", no_wrap=True)
        table.add_column("Value", style="green")
        for k, v in metrics.items():
            val = f"{v:.6f}" if isinstance(v, float) else str(v)
            table.add_row(k, val)
        console.print(table)

    def _render_plain(self, metrics: Dict[str, Any]):
        print(f"\n[{self.model_type}] " + " | ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                                                     for k, v in metrics.items()))


# ==================== EARLY STOPPING ====================

class EarlyStopping:
    """Early stopping callback with best weight restoration."""

    def __init__(self, patience: int = 10, min_delta: float = 1e-6,
                 restore_best_weights: bool = True, mode: str = 'min'):
        self.patience = patience
        self.min_delta = min_delta
        self.restore_best_weights = restore_best_weights
        self.mode = mode
        self.best_loss = float('inf') if mode == 'min' else float('-inf')
        self.best_weights = None
        self.wait_count = 0
        self.stopped_epoch = 0

    def __call__(self, val_loss: float, model: Any) -> bool:
        improved = (val_loss < self.best_loss - self.min_delta) if self.mode == 'min' else \
                   (val_loss > self.best_loss + self.min_delta)
        if improved:
            self.best_loss = val_loss
            self.wait_count = 0
            if self.restore_best_weights:
                try:
                    self.best_weights = model.state_dict()
                except Exception:
                    pass
        else:
            self.wait_count += 1
            if self.wait_count >= self.patience:
                self.stopped_epoch = self.wait_count
                return True
        return False

    def restore_best_model(self, model: Any):
        if self.best_weights is not None:
            try:
                model.load_state_dict(self.best_weights)
            except Exception:
                pass


# ==================== CALLBACKS ====================

class Callback:
    """Base callback."""
    def on_train_start(self, monitor: TrainingMonitor): pass
    def on_train_end(self, monitor: TrainingMonitor): pass
    def on_epoch_start(self, epoch: int, monitor: TrainingMonitor): pass
    def on_epoch_end(self, epoch: int, monitor: TrainingMonitor): pass
    def on_batch_end(self, iteration: int, monitor: TrainingMonitor): pass


class CheckpointCallback(Callback):
    """Save model checkpoints at regular intervals."""

    def __init__(self, save_dir: str, model: Any, save_frequency: int = 5):
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.model = model
        self.save_frequency = save_frequency

    def on_epoch_end(self, epoch: int, monitor: TrainingMonitor):
        if epoch % self.save_frequency == 0:
            path = self.save_dir / f"checkpoint_epoch_{epoch:04d}.pt"
            try:
                import torch
                torch.save(self.model.state_dict(), path)
                print(f"  [SAVE] Checkpoint saved -> {path}")
            except Exception:
                import pickle
                with open(str(path).replace('.pt', '.pkl'), 'wb') as f:
                    pickle.dump(self.model, f)


class MetricsLogCallback(Callback):
    """Auto-save metrics at training end."""

    def on_train_end(self, monitor: TrainingMonitor):
        monitor.save_metrics()
