"""
AutoML Evaluation Module
Comprehensive evaluation suites for every task type.
Generates plots, metrics tables, and HTML reports.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')   # Non-interactive backend for saving plots
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
import warnings
import logging

from automl.core import (
    logger,
    compute_classification_metrics,
    compute_regression_metrics,
    compute_multilabel_metrics,
    compute_clustering_metrics,
    compute_timeseries_metrics,
)

from sklearn.metrics import (
    confusion_matrix, roc_curve, auc, precision_recall_curve,
    classification_report
)

warnings.filterwarnings('ignore')

# ─── Colour palette ──────────────────────────────────────────────────────────
_COLORS = {
    'primary': '#4F46E5',   # indigo
    'secondary': '#7C3AED', # violet
    'success': '#059669',   # emerald
    'danger': '#DC2626',    # red
    'warning': '#D97706',   # amber
    'info': '#0284C7',      # sky
    'bg': '#0F172A',        # dark bg
    'grid': '#1E293B',      # dark grid
}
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
    'figure.titlesize': 14,
    'axes.titlesize': 11,
    'axes.labelsize': 10,
    'legend.facecolor': '#1E293B',
    'legend.edgecolor': '#334155',
    'legend.fontsize': 9,
})


def _save(fig: plt.Figure, path: Path, dpi: int = 150):
    fig.tight_layout()
    fig.savefig(str(path), dpi=dpi, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close(fig)
    return str(path)


# ==================== REGRESSION EVALUATOR ====================

class RegressionEvaluator:
    """Full evaluation suite for regression tasks."""

    def __init__(self, output_dir: str = './evaluation'):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.logger = logger

    def evaluate(self, y_true: np.ndarray, y_pred: np.ndarray,
                 model_name: str = 'model',
                 feature_names: Optional[List[str]] = None,
                 feature_importance: Optional[np.ndarray] = None) -> Dict[str, Any]:
        """Run full regression evaluation."""
        metrics = compute_regression_metrics(y_true, y_pred)

        self.logger.info(f"[Regression Eval] {model_name}: R²={metrics['r2']:.4f} | RMSE={metrics['rmse']:.4f} | MAE={metrics['mae']:.4f}")

        plots = self._generate_plots(y_true, y_pred, model_name, feature_names, feature_importance)

        return {'metrics': metrics, 'plots': plots, 'model_name': model_name}

    def _generate_plots(self, y_true, y_pred, model_name, feature_names, feature_importance) -> Dict[str, str]:
        plots = {}
        residuals = y_true - y_pred

        # 1. Actual vs Predicted + Residual Distribution + Error Distribution + Metric Progression
        fig = plt.figure(figsize=(18, 10))
        fig.suptitle(f'Regression Evaluation — {model_name}', fontsize=15, color='white', weight='bold')
        gs = gridspec.GridSpec(2, 3, figure=fig)

        # Actual vs Predicted
        ax1 = fig.add_subplot(gs[0, 0])
        ax1.scatter(y_true, y_pred, alpha=0.5, s=10, color=_COLORS['primary'], label='Predictions')
        mn, mx = min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())
        ax1.plot([mn, mx], [mn, mx], 'r--', lw=2, label='Perfect fit')
        ax1.set_xlabel('Actual'); ax1.set_ylabel('Predicted')
        ax1.set_title('Actual vs Predicted'); ax1.legend(); ax1.grid(True)

        # Residual scatter
        ax2 = fig.add_subplot(gs[0, 1])
        ax2.scatter(y_pred, residuals, alpha=0.5, s=10, color=_COLORS['secondary'])
        ax2.axhline(0, color='red', linestyle='--', lw=2)
        ax2.set_xlabel('Predicted'); ax2.set_ylabel('Residuals')
        ax2.set_title('Residuals vs Predicted'); ax2.grid(True)

        # Residual distribution
        ax3 = fig.add_subplot(gs[0, 2])
        ax3.hist(residuals, bins=40, color=_COLORS['info'], alpha=0.8, edgecolor='white')
        ax3.set_xlabel('Residual'); ax3.set_ylabel('Count')
        ax3.set_title('Residual Distribution'); ax3.grid(True)

        # Metrics table
        ax4 = fig.add_subplot(gs[1, 0])
        metrics = compute_regression_metrics(y_true, y_pred)
        metric_labels = list(metrics.keys())
        metric_vals = [f"{v:.4f}" for v in metrics.values()]
        ax4.axis('off')
        table_data = [[k.upper(), v] for k, v in zip(metric_labels, metric_vals)]
        table = ax4.table(cellText=table_data, colLabels=['Metric', 'Value'],
                         cellLoc='center', loc='center')
        table.auto_set_font_size(False); table.set_fontsize(10)
        for (r, c), cell in table.get_celld().items():
            cell.set_facecolor('#1E293B' if r % 2 else '#0F172A')
            cell.set_edgecolor('#334155'); cell.set_text_props(color='white')
        ax4.set_title('Performance Metrics')

        # Error histogram
        ax5 = fig.add_subplot(gs[1, 1])
        abs_errors = np.abs(residuals)
        ax5.hist(abs_errors, bins=40, color=_COLORS['warning'], alpha=0.8, edgecolor='white')
        ax5.set_xlabel('Absolute Error'); ax5.set_ylabel('Count')
        ax5.set_title('Error Distribution'); ax5.grid(True)

        # Feature importance
        ax6 = fig.add_subplot(gs[1, 2])
        if feature_importance is not None and feature_names is not None:
            n = min(15, len(feature_importance))
            idx = np.argsort(feature_importance)[-n:]
            ax6.barh([feature_names[i] for i in idx], feature_importance[idx],
                     color=_COLORS['success'])
            ax6.set_title('Feature Importance (Top 15)'); ax6.grid(True, axis='x')
        else:
            ax6.text(0.5, 0.5, 'No feature importance\navailable',
                    ha='center', va='center', color='white', fontsize=10)
            ax6.set_title('Feature Importance')

        path = self.output_dir / f'{model_name}_regression_eval.png'
        plots['main'] = _save(fig, path)
        return plots

    def print_report(self, metrics: Dict[str, float], model_name: str = 'model'):
        print(f"\n{'='*50}")
        print(f"  Regression Report — {model_name}")
        print(f"{'='*50}")
        for k, v in metrics.items():
            print(f"  {k.upper():15s}: {v:.6f}")
        print(f"{'='*50}\n")


# ==================== BINARY CLASSIFICATION EVALUATOR ====================

class BinaryClassificationEvaluator:
    """Full evaluation suite for binary classification."""

    def __init__(self, output_dir: str = './evaluation'):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.logger = logger

    def evaluate(self, y_true: np.ndarray, y_pred: np.ndarray,
                 y_proba: Optional[np.ndarray] = None,
                 model_name: str = 'model',
                 class_names: Optional[List[str]] = None) -> Dict[str, Any]:
        """Run full binary classification evaluation."""
        metrics = compute_classification_metrics(y_true, y_pred, y_proba)
        self.logger.info(
            f"[Binary Eval] {model_name}: Acc={metrics['accuracy']:.4f} | "
            f"F1={metrics['f1']:.4f} | AUC={metrics.get('roc_auc', 0):.4f}"
        )
        plots = self._generate_plots(y_true, y_pred, y_proba, model_name, class_names)
        return {'metrics': metrics, 'plots': plots, 'model_name': model_name}

    def _generate_plots(self, y_true, y_pred, y_proba, model_name, class_names) -> Dict[str, str]:
        plots = {}
        if class_names is None:
            class_names = ['Class 0', 'Class 1']

        fig = plt.figure(figsize=(18, 10))
        fig.suptitle(f'Binary Classification — {model_name}', fontsize=15, color='white', weight='bold')
        gs = gridspec.GridSpec(2, 3, figure=fig)

        # Confusion matrix
        ax1 = fig.add_subplot(gs[0, 0])
        cm = confusion_matrix(y_true, y_pred)
        im = ax1.imshow(cm, cmap='Blues')
        ax1.set_xticks([0, 1]); ax1.set_yticks([0, 1])
        ax1.set_xticklabels(class_names); ax1.set_yticklabels(class_names)
        for i in range(2):
            for j in range(2):
                ax1.text(j, i, str(cm[i, j]), ha='center', va='center',
                        color='white', fontweight='bold', fontsize=14)
        ax1.set_xlabel('Predicted'); ax1.set_ylabel('Actual')
        ax1.set_title('Confusion Matrix')
        fig.colorbar(im, ax=ax1)

        # ROC curve
        ax2 = fig.add_subplot(gs[0, 1])
        if y_proba is not None:
            proba = y_proba[:, 1] if y_proba.ndim > 1 else y_proba
            fpr, tpr, _ = roc_curve(y_true, proba)
            roc_auc = auc(fpr, tpr)
            ax2.plot(fpr, tpr, color=_COLORS['primary'], lw=2, label=f'AUC = {roc_auc:.3f}')
            ax2.plot([0, 1], [0, 1], 'r--', lw=1, label='Random')
            ax2.legend(); ax2.grid(True)
        else:
            ax2.text(0.5, 0.5, 'No probability scores', ha='center', va='center', color='white')
        ax2.set_xlabel('FPR'); ax2.set_ylabel('TPR'); ax2.set_title('ROC Curve')

        # PR curve
        ax3 = fig.add_subplot(gs[0, 2])
        if y_proba is not None:
            proba = y_proba[:, 1] if y_proba.ndim > 1 else y_proba
            precision_vals, recall_vals, _ = precision_recall_curve(y_true, proba)
            pr_auc = auc(recall_vals, precision_vals)
            ax3.plot(recall_vals, precision_vals, color=_COLORS['secondary'], lw=2, label=f'PR-AUC = {pr_auc:.3f}')
            ax3.legend(); ax3.grid(True)
        else:
            ax3.text(0.5, 0.5, 'No probability scores', ha='center', va='center', color='white')
        ax3.set_xlabel('Recall'); ax3.set_ylabel('Precision'); ax3.set_title('Precision-Recall Curve')

        # Metrics table
        ax4 = fig.add_subplot(gs[1, 0])
        metrics = compute_classification_metrics(y_true, y_pred, y_proba)
        ax4.axis('off')
        table_data = [[k.upper(), f"{v:.4f}"] for k, v in metrics.items()]
        table = ax4.table(cellText=table_data, colLabels=['Metric', 'Value'],
                         cellLoc='center', loc='center')
        table.auto_set_font_size(False); table.set_fontsize(10)
        for (r, c), cell in table.get_celld().items():
            cell.set_facecolor('#1E293B' if r % 2 else '#0F172A')
            cell.set_edgecolor('#334155'); cell.set_text_props(color='white')
        ax4.set_title('Performance Metrics')

        # Prediction distribution
        ax5 = fig.add_subplot(gs[1, 1])
        if y_proba is not None:
            proba = y_proba[:, 1] if y_proba.ndim > 1 else y_proba
            ax5.hist(proba[y_true == 0], bins=30, alpha=0.7, color=_COLORS['danger'], label=class_names[0])
            ax5.hist(proba[y_true == 1], bins=30, alpha=0.7, color=_COLORS['success'], label=class_names[1])
            ax5.legend(); ax5.grid(True)
        ax5.set_xlabel('Predicted Probability'); ax5.set_ylabel('Count')
        ax5.set_title('Prediction Distribution')

        # Class report heatmap
        ax6 = fig.add_subplot(gs[1, 2])
        report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True)
        report_df = pd.DataFrame(report).T.iloc[:2, :3]
        im2 = ax6.imshow(report_df.values.astype(float), cmap='YlOrRd', vmin=0, vmax=1)
        ax6.set_xticks(range(3)); ax6.set_xticklabels(report_df.columns)
        ax6.set_yticks(range(len(class_names))); ax6.set_yticklabels(class_names)
        for i in range(len(class_names)):
            for j in range(3):
                ax6.text(j, i, f"{report_df.values[i, j]:.2f}",
                        ha='center', va='center', color='black', fontsize=11)
        ax6.set_title('Per-Class Metrics')

        path = self.output_dir / f'{model_name}_binary_eval.png'
        plots['main'] = _save(fig, path)
        return plots


# ==================== MULTICLASS EVALUATOR ====================

class MulticlassEvaluator:
    """Full evaluation suite for multiclass classification."""

    def __init__(self, output_dir: str = './evaluation'):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.logger = logger

    def evaluate(self, y_true: np.ndarray, y_pred: np.ndarray,
                 y_proba: Optional[np.ndarray] = None,
                 model_name: str = 'model',
                 class_names: Optional[List[str]] = None) -> Dict[str, Any]:
        n_classes = len(np.unique(y_true))
        if class_names is None:
            class_names = [f'Class {i}' for i in range(n_classes)]

        metrics = compute_classification_metrics(y_true, y_pred, y_proba)
        self.logger.info(
            f"[Multiclass Eval] {model_name}: Acc={metrics['accuracy']:.4f} | F1(weighted)={metrics['f1']:.4f}"
        )
        plots = self._generate_plots(y_true, y_pred, model_name, class_names)
        return {'metrics': metrics, 'plots': plots, 'model_name': model_name}

    def _generate_plots(self, y_true, y_pred, model_name, class_names) -> Dict[str, str]:
        from sklearn.metrics import f1_score, precision_score, recall_score
        plots = {}
        n = len(class_names)

        fig = plt.figure(figsize=(18, 10))
        fig.suptitle(f'Multiclass Classification — {model_name}', fontsize=15, color='white', weight='bold')
        gs = gridspec.GridSpec(2, 3, figure=fig)

        # Confusion matrix
        ax1 = fig.add_subplot(gs[0, :2])
        cm = confusion_matrix(y_true, y_pred)
        im = ax1.imshow(cm, cmap='Blues')
        ax1.set_xticks(range(n)); ax1.set_yticks(range(n))
        ax1.set_xticklabels(class_names, rotation=45, ha='right')
        ax1.set_yticklabels(class_names)
        for i in range(n):
            for j in range(n):
                ax1.text(j, i, str(cm[i, j]), ha='center', va='center',
                        color='white' if cm[i, j] > cm.max() / 2 else 'black', fontsize=9)
        ax1.set_xlabel('Predicted'); ax1.set_ylabel('Actual')
        ax1.set_title('Confusion Matrix')

        # Per-class metrics
        ax2 = fig.add_subplot(gs[0, 2])
        per_f1 = f1_score(y_true, y_pred, average=None, zero_division=0)
        per_prec = precision_score(y_true, y_pred, average=None, zero_division=0)
        per_rec = recall_score(y_true, y_pred, average=None, zero_division=0)
        x = np.arange(n); w = 0.25
        ax2.bar(x - w, per_prec, w, label='Precision', color=_COLORS['primary'])
        ax2.bar(x, per_rec, w, label='Recall', color=_COLORS['success'])
        ax2.bar(x + w, per_f1, w, label='F1', color=_COLORS['secondary'])
        ax2.set_xticks(x); ax2.set_xticklabels(class_names, rotation=45, ha='right')
        ax2.set_title('Per-Class Metrics'); ax2.legend(); ax2.grid(True, axis='y')

        # Per-class accuracy
        ax3 = fig.add_subplot(gs[1, 0])
        per_acc = cm.diagonal() / cm.sum(axis=1)
        bars = ax3.bar(class_names, per_acc, color=_COLORS['info'])
        for bar, val in zip(bars, per_acc):
            ax3.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    f'{val:.2f}', ha='center', va='bottom', color='white', fontsize=9)
        ax3.set_ylim(0, 1.1); ax3.set_title('Per-Class Accuracy')
        ax3.set_xticklabels(class_names, rotation=45, ha='right'); ax3.grid(True, axis='y')

        # Overall metrics table
        ax4 = fig.add_subplot(gs[1, 1])
        metrics = compute_classification_metrics(y_true, y_pred)
        ax4.axis('off')
        table_data = [[k.upper(), f"{v:.4f}"] for k, v in metrics.items()]
        table = ax4.table(cellText=table_data, colLabels=['Metric', 'Value'],
                         cellLoc='center', loc='center')
        table.auto_set_font_size(False); table.set_fontsize(10)
        for (r, c), cell in table.get_celld().items():
            cell.set_facecolor('#1E293B' if r % 2 else '#0F172A')
            cell.set_edgecolor('#334155'); cell.set_text_props(color='white')
        ax4.set_title('Overall Metrics')

        # Prediction distribution
        ax5 = fig.add_subplot(gs[1, 2])
        unique, counts = np.unique(y_pred, return_counts=True)
        colors = plt.cm.tab10(np.linspace(0, 1, len(unique)))
        ax5.bar([class_names[i] for i in unique], counts, color=colors)
        ax5.set_title('Prediction Distribution'); ax5.grid(True, axis='y')
        ax5.set_xticklabels([class_names[i] for i in unique], rotation=45, ha='right')

        path = self.output_dir / f'{model_name}_multiclass_eval.png'
        plots['main'] = _save(fig, path)
        return plots


# ==================== MULTILABEL EVALUATOR ====================

class MultilabelEvaluator:
    """Evaluation suite for multi-label classification."""

    def __init__(self, output_dir: str = './evaluation'):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.logger = logger

    def evaluate(self, y_true: np.ndarray, y_pred: np.ndarray,
                 model_name: str = 'model',
                 label_names: Optional[List[str]] = None) -> Dict[str, Any]:
        from sklearn.metrics import f1_score
        n_labels = y_true.shape[1]
        if label_names is None:
            label_names = [f'Label {i}' for i in range(n_labels)]

        metrics = compute_multilabel_metrics(y_true, y_pred)
        self.logger.info(
            f"[Multilabel Eval] {model_name}: Hamming Loss={metrics['hamming_loss']:.4f} | F1(macro)={metrics['f1_macro']:.4f}"
        )

        # Per-label F1
        per_label_f1 = f1_score(y_true, y_pred, average=None, zero_division=0)

        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        fig.suptitle(f'Multi-Label Evaluation — {model_name}', color='white', fontsize=14)

        # Per-label F1 bar
        axes[0].barh(label_names[:20], per_label_f1[:20], color=_COLORS['primary'])
        axes[0].set_xlim(0, 1); axes[0].set_title('Per-Label F1 Score')
        axes[0].grid(True, axis='x'); axes[0].set_xlabel('F1')

        # Overall metrics table
        axes[1].axis('off')
        table_data = [[k.upper(), f"{v:.4f}"] for k, v in metrics.items()]
        table = axes[1].table(cellText=table_data, colLabels=['Metric', 'Value'],
                              cellLoc='center', loc='center')
        table.auto_set_font_size(False); table.set_fontsize(10)
        for (r, c), cell in table.get_celld().items():
            cell.set_facecolor('#1E293B' if r % 2 else '#0F172A')
            cell.set_edgecolor('#334155'); cell.set_text_props(color='white')
        axes[1].set_title('Overall Metrics')

        path = self.output_dir / f'{model_name}_multilabel_eval.png'
        plots = {'main': _save(fig, path)}
        return {'metrics': metrics, 'plots': plots, 'model_name': model_name, 'per_label_f1': per_label_f1.tolist()}


# ==================== CLUSTERING EVALUATOR ====================

class ClusteringEvaluator:
    """Evaluation suite for clustering tasks."""

    def __init__(self, output_dir: str = './evaluation'):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.logger = logger

    def evaluate(self, X: np.ndarray, labels: np.ndarray,
                 model_name: str = 'model',
                 reduce_for_plot: bool = True) -> Dict[str, Any]:
        metrics = compute_clustering_metrics(X, labels)
        self.logger.info(
            f"[Clustering Eval] {model_name}: Silhouette={metrics.get('silhouette_score', 0):.4f}"
        )
        plots = self._generate_plots(X, labels, model_name, reduce_for_plot)
        return {'metrics': metrics, 'plots': plots, 'model_name': model_name}

    def _generate_plots(self, X, labels, model_name, reduce_for_plot) -> Dict[str, str]:
        from sklearn.decomposition import PCA
        plots = {}

        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        fig.suptitle(f'Clustering Evaluation — {model_name}', color='white', fontsize=14)

        # 2D scatter
        X_plot = X
        if reduce_for_plot and X.shape[1] > 2:
            X_plot = PCA(n_components=2, random_state=42).fit_transform(X)

        unique_labels = np.unique(labels)
        colors = plt.cm.tab20(np.linspace(0, 1, len(unique_labels)))
        for label, color in zip(unique_labels, colors):
            mask = labels == label
            lbl = f'Noise' if label == -1 else f'Cluster {label}'
            axes[0].scatter(X_plot[mask, 0], X_plot[mask, 1], s=8, alpha=0.6, color=color, label=lbl)
        axes[0].legend(markerscale=2, fontsize=7)
        axes[0].set_title('Cluster Visualization (PCA 2D)')
        axes[0].set_xlabel('PC1'); axes[0].set_ylabel('PC2')

        # Cluster size distribution
        unique, counts = np.unique(labels, return_counts=True)
        clr_labels = ['Noise' if l == -1 else f'C{l}' for l in unique]
        axes[1].bar(clr_labels, counts, color=_COLORS['secondary'])
        axes[1].set_title('Cluster Size Distribution'); axes[1].grid(True, axis='y')

        # Metrics table
        metrics = compute_clustering_metrics(X, labels)
        axes[2].axis('off')
        table_data = [[k.replace('_', ' ').title(), f"{v:.4f}" if isinstance(v, float) else str(v)]
                      for k, v in metrics.items()]
        table = axes[2].table(cellText=table_data, colLabels=['Metric', 'Value'],
                              cellLoc='center', loc='center')
        table.auto_set_font_size(False); table.set_fontsize(10)
        for (r, c), cell in table.get_celld().items():
            cell.set_facecolor('#1E293B' if r % 2 else '#0F172A')
            cell.set_edgecolor('#334155'); cell.set_text_props(color='white')
        axes[2].set_title('Clustering Metrics')

        path = self.output_dir / f'{model_name}_clustering_eval.png'
        plots['main'] = _save(fig, path)
        return plots


# ==================== TIME-SERIES EVALUATOR ====================

class TimeSeriesEvaluator:
    """Evaluation suite for time-series forecasting."""

    def __init__(self, output_dir: str = './evaluation'):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.logger = logger

    def evaluate(self, y_true: np.ndarray, y_pred: np.ndarray,
                 model_name: str = 'model',
                 dates: Optional[pd.DatetimeIndex] = None) -> Dict[str, Any]:
        metrics = compute_timeseries_metrics(y_true, y_pred)
        self.logger.info(
            f"[TimeSeries Eval] {model_name}: MAE={metrics['mae']:.4f} | RMSE={metrics['rmse']:.4f} | MAPE={metrics['mape']:.2f}%"
        )
        plots = self._generate_plots(y_true, y_pred, model_name, dates)
        return {'metrics': metrics, 'plots': plots, 'model_name': model_name}

    def _generate_plots(self, y_true, y_pred, model_name, dates) -> Dict[str, str]:
        plots = {}
        x = dates if dates is not None else np.arange(len(y_true))

        fig, axes = plt.subplots(2, 2, figsize=(16, 10))
        fig.suptitle(f'Time-Series Evaluation — {model_name}', color='white', fontsize=14)

        # Actual vs Forecast
        axes[0, 0].plot(x, y_true, color=_COLORS['success'], lw=1.5, label='Actual')
        axes[0, 0].plot(x, y_pred, color=_COLORS['danger'], lw=1.5, linestyle='--', label='Forecast')
        axes[0, 0].set_title('Actual vs Forecast'); axes[0, 0].legend(); axes[0, 0].grid(True)

        # Error over time
        errors = np.abs(y_true - y_pred)
        axes[0, 1].plot(x, errors, color=_COLORS['warning'], lw=1)
        axes[0, 1].fill_between(x, 0, errors, alpha=0.3, color=_COLORS['warning'])
        axes[0, 1].set_title('Absolute Error Over Time'); axes[0, 1].grid(True)

        # Error distribution
        residuals = y_true - y_pred
        axes[1, 0].hist(residuals, bins=40, color=_COLORS['info'], alpha=0.8, edgecolor='white')
        axes[1, 0].set_xlabel('Residual'); axes[1, 0].set_ylabel('Count')
        axes[1, 0].set_title('Residual Distribution'); axes[1, 0].grid(True)

        # Metrics table
        metrics = compute_timeseries_metrics(y_true, y_pred)
        axes[1, 1].axis('off')
        table_data = [[k.upper(), f"{v:.4f}"] for k, v in metrics.items()]
        table = axes[1, 1].table(cellText=table_data, colLabels=['Metric', 'Value'],
                                 cellLoc='center', loc='center')
        table.auto_set_font_size(False); table.set_fontsize(10)
        for (r, c), cell in table.get_celld().items():
            cell.set_facecolor('#1E293B' if r % 2 else '#0F172A')
            cell.set_edgecolor('#334155'); cell.set_text_props(color='white')
        axes[1, 1].set_title('Forecast Metrics')

        path = self.output_dir / f'{model_name}_timeseries_eval.png'
        plots['main'] = _save(fig, path)
        return plots


# ==================== UNIFIED EVALUATOR ====================

class AutoEvaluator:
    """Unified evaluator that auto-selects the right evaluator based on task type."""

    def __init__(self, output_dir: str = './evaluation'):
        self.output_dir = output_dir
        self._evaluators = {
            'regression': RegressionEvaluator(output_dir),
            'binary_classification': BinaryClassificationEvaluator(output_dir),
            'multiclass_classification': MulticlassEvaluator(output_dir),
            'multilabel_classification': MultilabelEvaluator(output_dir),
            'clustering': ClusteringEvaluator(output_dir),
            'timeseries_forecasting': TimeSeriesEvaluator(output_dir),
        }

    def evaluate(self, task_type: str, model_name: str, **kwargs) -> Dict[str, Any]:
        """Auto-dispatch to the correct evaluator."""
        evaluator = self._evaluators.get(task_type)
        if evaluator is None:
            raise ValueError(f"No evaluator for task type: {task_type}")
        return evaluator.evaluate(model_name=model_name, **kwargs)
