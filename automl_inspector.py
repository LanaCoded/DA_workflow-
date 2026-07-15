"""
automl_inspector.py — Model Inspector
======================================
Performs 12 systematic diagnostic checks comparing the trained model
against SOTA benchmarks, detecting overfitting, underfitting,
calibration errors, data leakage signals, and more.

Produces:
  - inspection_report.md
  - inspection_report.json
  - inspection_report.html (Plotly-based)
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger("AutoML")

# ── Optional deps ─────────────────────────────────────────────────────────────
try:
    import yaml
    HAS_YAML = True
except ImportError:
    HAS_YAML = False

try:
    import plotly.graph_objects as go
    import plotly.express as px
    from plotly.subplots import make_subplots
    HAS_PLOTLY = True
except ImportError:
    HAS_PLOTLY = False

try:
    from sklearn.calibration import calibration_curve
    from sklearn.metrics import (
        accuracy_score, f1_score, log_loss, roc_auc_score,
        mean_squared_error, r2_score, mean_absolute_error,
        silhouette_score,
    )
    HAS_SKLEARN_METRICS = True
except ImportError:
    HAS_SKLEARN_METRICS = False

# ─────────────────────────────────────────────────────────────────────────────
# Enums & Dataclasses
# ─────────────────────────────────────────────────────────────────────────────

class Severity(str, Enum):
    OK       = "ok"
    INFO     = "info"
    WARNING  = "warning"
    CRITICAL = "critical"


_SEVERITY_ICONS = {
    Severity.OK:       "✅",
    Severity.INFO:     "ℹ️",
    Severity.WARNING:  "⚠️",
    Severity.CRITICAL: "🔴",
}


@dataclass
class Finding:
    check_name: str
    severity: Severity
    headline: str
    detail: str
    recommendation: Optional[str] = None
    metric_name: Optional[str] = None
    metric_value: Optional[float] = None
    sota_achievable: Optional[float] = None
    sota_top: Optional[float] = None

    def to_dict(self) -> dict:
        d = asdict(self)
        d["severity"] = self.severity.value
        return d


@dataclass
class InspectionReport:
    model_name: str
    task_type: str
    findings: List[Finding] = field(default_factory=list)
    improvement_roadmap: List[str] = field(default_factory=list)
    overall_severity: Severity = Severity.OK
    generated_at: str = ""

    def to_dict(self) -> dict:
        return {
            "model_name": self.model_name,
            "task_type": self.task_type,
            "overall_severity": self.overall_severity.value,
            "generated_at": self.generated_at,
            "findings": [f.to_dict() for f in self.findings],
            "improvement_roadmap": self.improvement_roadmap,
        }


# ─────────────────────────────────────────────────────────────────────────────
# SOTA Benchmark Lookup
# ─────────────────────────────────────────────────────────────────────────────

class SOTABenchmarkLookup:
    """Load SOTA thresholds from bundled YAML (+ optional online fetch)."""

    _DEFAULT_YAML = Path(__file__).parent / "configs" / "sota_benchmarks.yaml"

    def __init__(
        self,
        yaml_path: Optional[str] = None,
        user_thresholds: Optional[Dict[str, float]] = None,
    ):
        self._benchmarks: Dict = {}
        self._severity_cfg: Dict = {}
        self._user_overrides = user_thresholds or {}
        self._load(yaml_path)

    def _load(self, yaml_path: Optional[str] = None) -> None:
        path = Path(yaml_path) if yaml_path else self._DEFAULT_YAML
        if not path.exists():
            logger.warning(
                f"[INSPECTOR] sota_benchmarks.yaml not found at {path}; "
                f"using built-in defaults"
            )
            self._benchmarks = self._builtin_defaults()
            self._severity_cfg = self._builtin_severity()
            return
        if not HAS_YAML:
            logger.warning("[INSPECTOR] PyYAML not installed; using built-in defaults")
            self._benchmarks = self._builtin_defaults()
            self._severity_cfg = self._builtin_severity()
            return
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        self._severity_cfg = data.pop("inspector_severity", self._builtin_severity())
        self._benchmarks = data

    def get_threshold(
        self, task_type: str, metric: str
    ) -> Tuple[Optional[float], Optional[float], str]:
        """
        Returns (achievable, top, direction).
        User overrides take priority.
        """
        # User override
        if metric in self._user_overrides:
            val = self._user_overrides[metric]
            return val, None, "maximize"

        task_data = self._benchmarks.get(task_type, {})
        metric_data = task_data.get(metric, {})
        achievable = metric_data.get("achievable")
        top        = metric_data.get("top")
        direction  = metric_data.get("direction", "maximize")
        return achievable, top, direction

    def get_severity_cfg(self) -> Dict:
        return self._severity_cfg

    @staticmethod
    def _builtin_defaults() -> Dict:
        return {
            "binary_classification": {
                "roc_auc": {"achievable": 0.85, "top": 0.98, "direction": "maximize"},
                "accuracy": {"achievable": 0.82, "top": 0.99, "direction": "maximize"},
            },
            "regression": {
                "r2": {"achievable": 0.80, "top": 0.99, "direction": "maximize"},
            },
            "multiclass_classification": {
                "accuracy": {"achievable": 0.80, "top": 0.99, "direction": "maximize"},
            },
            "clustering": {
                "silhouette": {"achievable": 0.40, "top": 0.85, "direction": "maximize"},
            },
        }

    @staticmethod
    def _builtin_severity() -> Dict:
        return {
            "critical_gap_fraction": 0.30,
            "warning_gap_fraction": 0.10,
            "overfitting_threshold": 0.10,
            "underfitting_threshold": 0.55,
            "high_cv_variance": 0.05,
            "calibration_ece_threshold": 0.10,
        }


# ─────────────────────────────────────────────────────────────────────────────
# ModelInspector — 12 Diagnostic Checks
# ─────────────────────────────────────────────────────────────────────────────

class ModelInspector:
    """
    Runs 12 diagnostic checks and produces a structured report.

    Usage:
        inspector = ModelInspector(output_dir="./automl_outputs/inspection")
        report = inspector.inspect(
            model=trained_model,
            task_type="binary_classification",
            model_name="XGBClassifier",
            metrics=result["metrics"],
            X_train=X_train, y_train=y_train,
            X_test=X_test, y_test=y_test,
            cv_scores=[0.88, 0.89, 0.87, 0.90, 0.88],
            feature_names=feature_cols,
        )
        inspector.save_report(report)
    """

    def __init__(
        self,
        output_dir: str = "./automl_outputs/inspection",
        sota_yaml: Optional[str] = None,
        user_thresholds: Optional[Dict[str, float]] = None,
    ):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._sota = SOTABenchmarkLookup(sota_yaml, user_thresholds)
        self._sev  = self._sota.get_severity_cfg()

    # ── Public API ────────────────────────────────────────────────────────

    def inspect(
        self,
        model: Any,
        task_type: str,
        model_name: str,
        metrics: Dict[str, float],
        X_train: Optional[np.ndarray] = None,
        y_train: Optional[np.ndarray] = None,
        X_test: Optional[np.ndarray] = None,
        y_test: Optional[np.ndarray] = None,
        cv_scores: Optional[List[float]] = None,
        feature_names: Optional[List[str]] = None,
        train_metrics: Optional[Dict[str, float]] = None,
    ) -> InspectionReport:
        import datetime
        report = InspectionReport(
            model_name=model_name,
            task_type=task_type,
            generated_at=datetime.datetime.now().isoformat(),
        )

        checks = [
            self._check_sota_gap,
            self._check_overfitting,
            self._check_underfitting,
            self._check_cv_variance,
            self._check_calibration,
            self._check_feature_leakage,
            self._check_class_imbalance_impact,
            self._check_feature_importance_concentration,
            self._check_prediction_bias,
            self._check_residuals_normality,
            self._check_model_complexity,
            self._check_training_size_sufficiency,
        ]

        for check_fn in checks:
            try:
                finding = check_fn(
                    model=model,
                    task_type=task_type,
                    model_name=model_name,
                    metrics=metrics,
                    X_train=X_train,
                    y_train=y_train,
                    X_test=X_test,
                    y_test=y_test,
                    cv_scores=cv_scores,
                    feature_names=feature_names,
                    train_metrics=train_metrics,
                )
                if finding:
                    report.findings.append(finding)
            except Exception as e:
                logger.debug(f"[INSPECTOR] Check {check_fn.__name__} failed: {e}")

        report.overall_severity = self._aggregate_severity(report.findings)
        report.improvement_roadmap = self._build_roadmap(report.findings)
        return report

    # ── Check 1: SOTA Gap ─────────────────────────────────────────────────

    def _check_sota_gap(self, metrics, task_type, **kwargs) -> Optional[Finding]:
        primary_metric = self._get_primary_metric(task_type)
        if primary_metric not in metrics:
            return None
        achieved = metrics[primary_metric]
        achievable, top, direction = self._sota.get_threshold(task_type, primary_metric)
        if achievable is None:
            return None

        gap_frac = self._sev["critical_gap_fraction"]
        warn_frac = self._sev["warning_gap_fraction"]

        if direction == "maximize":
            is_critical = achieved < achievable * (1 - gap_frac)
            is_warning  = achieved < achievable * (1 - warn_frac)
        else:
            is_critical = achievable and achieved > achievable * (1 + gap_frac)
            is_warning  = achievable and achieved > achievable * (1 + warn_frac)

        if is_critical:
            severity = Severity.CRITICAL
            headline = (
                f"{primary_metric.upper()} = {achieved:.4f} is significantly below "
                f"industry-achievable benchmark ({achievable:.4f})"
            )
            rec = (
                "Consider: more HPO trials, ensemble stacking, feature engineering, "
                "data cleaning, or a larger model budget."
            )
        elif is_warning:
            severity = Severity.WARNING
            headline = (
                f"{primary_metric.upper()} = {achieved:.4f} is below "
                f"industry-achievable benchmark ({achievable:.4f})"
            )
            rec = "Run additional HPO trials or try ensemble methods."
        else:
            severity = Severity.OK
            headline = (
                f"{primary_metric.upper()} = {achieved:.4f} meets "
                f"industry-achievable benchmark ({achievable:.4f})"
            )
            rec = None

        top_str = f" | Top SOTA: {top:.4f}" if top else ""
        return Finding(
            check_name="sota_gap",
            severity=severity,
            headline=headline,
            detail=f"Task: {task_type} | Achieved: {achieved:.4f} | Achievable: {achievable:.4f}{top_str}",
            recommendation=rec,
            metric_name=primary_metric,
            metric_value=achieved,
            sota_achievable=achievable,
            sota_top=top,
        )

    # ── Check 2: Overfitting ──────────────────────────────────────────────

    def _check_overfitting(self, train_metrics, metrics, **kwargs) -> Optional[Finding]:
        if not train_metrics or not metrics:
            return None
        primary = list(metrics.keys())[0]
        train_s = train_metrics.get(primary)
        test_s  = metrics.get(primary)
        if train_s is None or test_s is None:
            return None

        gap = train_s - test_s
        threshold = self._sev["overfitting_threshold"]

        if gap > threshold * 2:
            sev = Severity.CRITICAL
        elif gap > threshold:
            sev = Severity.WARNING
        else:
            return Finding(
                check_name="overfitting",
                severity=Severity.OK,
                headline="No significant overfitting detected",
                detail=f"Train-test {primary} gap: {gap:.4f}",
            )
        return Finding(
            check_name="overfitting",
            severity=sev,
            headline=f"Overfitting detected — train {primary}: {train_s:.4f}, test: {test_s:.4f}",
            detail=f"Train-test gap: {gap:.4f} > threshold {threshold}",
            recommendation=(
                "Increase regularisation, add dropout (DL), reduce max_depth (trees), "
                "add cross-validation, or collect more data."
            ),
        )

    # ── Check 3: Underfitting ─────────────────────────────────────────────

    def _check_underfitting(self, metrics, task_type, **kwargs) -> Optional[Finding]:
        threshold = self._sev["underfitting_threshold"]
        primary = self._get_primary_metric(task_type)
        if primary not in metrics:
            return None
        val = metrics[primary]
        direction = self._sota.get_threshold(task_type, primary)[2]
        if direction == "minimize":
            return None  # can't detect underfitting from minimize metric without baseline
        if val < threshold:
            return Finding(
                check_name="underfitting",
                severity=Severity.CRITICAL,
                headline=f"Underfitting detected — {primary}: {val:.4f} (threshold {threshold})",
                detail="Model is not capturing enough signal from the data.",
                recommendation=(
                    "Try more expressive models (XGBoost, DL), add features, "
                    "increase model capacity, or verify target column."
                ),
            )
        return Finding(
            check_name="underfitting",
            severity=Severity.OK,
            headline="No underfitting detected",
            detail=f"{primary}: {val:.4f} ≥ {threshold}",
        )

    # ── Check 4: CV Variance ──────────────────────────────────────────────

    def _check_cv_variance(self, cv_scores, **kwargs) -> Optional[Finding]:
        if not cv_scores or len(cv_scores) < 3:
            return None
        arr  = np.array(cv_scores)
        std  = float(arr.std())
        mean = float(arr.mean())
        threshold = self._sev["high_cv_variance"]
        if std > threshold:
            return Finding(
                check_name="cv_variance",
                severity=Severity.WARNING,
                headline=f"High cross-validation variance (std={std:.4f})",
                detail=f"CV scores: {[f'{s:.4f}' for s in cv_scores]} | mean={mean:.4f}",
                recommendation=(
                    "Increase CV folds, use stratified K-Fold, check for data leakage, "
                    "or add more training data."
                ),
            )
        return Finding(
            check_name="cv_variance",
            severity=Severity.OK,
            headline=f"Low CV variance (std={std:.4f}) — stable model",
            detail=f"CV mean={mean:.4f}, std={std:.4f}",
        )

    # ── Check 5: Calibration ──────────────────────────────────────────────

    def _check_calibration(self, model, task_type, X_test, y_test, **kwargs) -> Optional[Finding]:
        if task_type not in ("binary_classification",) or X_test is None or y_test is None:
            return None
        if not hasattr(model, "predict_proba"):
            return None
        try:
            probs = model.predict_proba(X_test)[:, 1]
            fraction_of_positives, mean_predicted = calibration_curve(
                y_test, probs, n_bins=10
            )
            ece = float(np.mean(np.abs(fraction_of_positives - mean_predicted)))
            threshold = self._sev["calibration_ece_threshold"]
            if ece > threshold:
                return Finding(
                    check_name="calibration",
                    severity=Severity.WARNING,
                    headline=f"Poor probability calibration (ECE={ece:.4f})",
                    detail=f"Expected Calibration Error {ece:.4f} > threshold {threshold}",
                    recommendation=(
                        "Apply CalibratedClassifierCV (isotonic regression or Platt scaling) "
                        "to improve probability estimates."
                    ),
                    metric_name="ece",
                    metric_value=ece,
                )
            return Finding(
                check_name="calibration",
                severity=Severity.OK,
                headline=f"Good probability calibration (ECE={ece:.4f})",
                detail=f"ECE {ece:.4f} ≤ threshold {threshold}",
            )
        except Exception as e:
            logger.debug(f"[INSPECTOR] Calibration check failed: {e}")
            return None

    # ── Check 6: Feature Leakage Signal ──────────────────────────────────

    def _check_feature_leakage(self, model, X_train, y_train, **kwargs) -> Optional[Finding]:
        """Heuristic: if train accuracy > 0.999, possible leakage."""
        if X_train is None or y_train is None:
            return None
        if not hasattr(model, "score"):
            return None
        try:
            train_score = model.score(X_train, y_train)
            if train_score > 0.999:
                return Finding(
                    check_name="feature_leakage",
                    severity=Severity.CRITICAL,
                    headline=f"Possible data leakage — training score = {train_score:.6f}",
                    detail="Perfect or near-perfect training performance may indicate "
                           "a target-correlated feature leaked into training data.",
                    recommendation=(
                        "Review feature engineering pipeline. Remove any columns "
                        "derived from or correlated with the target after the split."
                    ),
                )
            return Finding(
                check_name="feature_leakage",
                severity=Severity.OK,
                headline="No obvious data leakage signal",
                detail=f"Training score {train_score:.4f} is within normal range",
            )
        except Exception:
            return None

    # ── Check 7: Class Imbalance Impact ──────────────────────────────────

    def _check_class_imbalance_impact(
        self, metrics, task_type, y_test, **kwargs
    ) -> Optional[Finding]:
        if "classification" not in task_type or y_test is None:
            return None
        try:
            classes, counts = np.unique(y_test, return_counts=True)
            ratio = counts.max() / max(counts.min(), 1)
            if ratio > 5:
                f1 = metrics.get("f1")
                acc = metrics.get("accuracy", metrics.get("acc"))
                if f1 is not None and acc is not None and acc - f1 > 0.15:
                    return Finding(
                        check_name="class_imbalance_impact",
                        severity=Severity.WARNING,
                        headline=f"Class imbalance ({ratio:.1f}:1) causing accuracy inflation",
                        detail=f"Accuracy ({acc:.4f}) >> F1 ({f1:.4f}) — minority class may be poorly served",
                        recommendation=(
                            "Use class_weight='balanced', SMOTE oversampling, or switch "
                            "to AUC-PR as primary metric."
                        ),
                    )
        except Exception:
            pass
        return None

    # ── Check 8: Feature Importance Concentration ─────────────────────────

    def _check_feature_importance_concentration(
        self, model, feature_names, **kwargs
    ) -> Optional[Finding]:
        if not hasattr(model, "feature_importances_"):
            return None
        imp = model.feature_importances_
        if imp is None or len(imp) < 3:
            return None
        total = imp.sum()
        if total == 0:
            return None
        normed = imp / total
        sorted_imp = np.sort(normed)[::-1]
        top1_pct = sorted_imp[0] * 100
        top3_pct = sorted_imp[:3].sum() * 100
        if top1_pct > 60:
            fname = feature_names[np.argmax(normed)] if feature_names else "?"
            return Finding(
                check_name="feature_concentration",
                severity=Severity.WARNING,
                headline=f"Single feature dominates ({fname}: {top1_pct:.1f}% importance)",
                detail=f"Top-3 features: {top3_pct:.1f}% of total importance",
                recommendation=(
                    "Investigate if the dominant feature is a proxy for the target. "
                    "Consider removing it and retraining to ensure robustness."
                ),
            )
        return Finding(
            check_name="feature_concentration",
            severity=Severity.OK,
            headline=f"Feature importances well-distributed (top-1: {top1_pct:.1f}%)",
            detail=f"Top-3 features: {top3_pct:.1f}% of total importance",
        )

    # ── Check 9: Prediction Bias ──────────────────────────────────────────

    def _check_prediction_bias(
        self, model, task_type, X_test, y_test, **kwargs
    ) -> Optional[Finding]:
        if task_type != "regression" or X_test is None or y_test is None:
            return None
        try:
            preds = model.predict(X_test)
            residuals = np.array(y_test) - preds
            mean_residual = residuals.mean()
            std_y = np.array(y_test).std()
            bias_ratio = abs(mean_residual) / (std_y + 1e-9)
            if bias_ratio > 0.1:
                return Finding(
                    check_name="prediction_bias",
                    severity=Severity.WARNING,
                    headline=f"Systematic prediction bias detected (mean_residual={mean_residual:.4f})",
                    detail=f"Bias ratio: {bias_ratio:.4f} (|mean residual| / std(y))",
                    recommendation=(
                        "Check for missing interaction features, apply log-transform to "
                        "skewed targets, or add a bias correction post-processing step."
                    ),
                )
            return Finding(
                check_name="prediction_bias",
                severity=Severity.OK,
                headline=f"No significant prediction bias (mean_residual={mean_residual:.4f})",
                detail=f"Bias ratio: {bias_ratio:.4f}",
            )
        except Exception:
            return None

    # ── Check 10: Residual Normality ──────────────────────────────────────

    def _check_residuals_normality(
        self, model, task_type, X_test, y_test, **kwargs
    ) -> Optional[Finding]:
        if task_type != "regression" or X_test is None or y_test is None:
            return None
        try:
            from scipy import stats
            preds = model.predict(X_test)
            residuals = np.array(y_test) - preds
            _, p_value = stats.shapiro(residuals[:min(5000, len(residuals))])
            if p_value < 0.01:
                return Finding(
                    check_name="residual_normality",
                    severity=Severity.INFO,
                    headline=f"Residuals are non-normal (Shapiro p={p_value:.4f})",
                    detail="Non-normal residuals suggest heteroscedasticity or outlier influence.",
                    recommendation=(
                        "Apply log/Box-Cox transform to target, remove outliers, or use "
                        "quantile regression for prediction intervals."
                    ),
                )
            return Finding(
                check_name="residual_normality",
                severity=Severity.OK,
                headline=f"Residuals approximately normal (Shapiro p={p_value:.4f})",
                detail="Residual distribution supports OLS assumptions",
            )
        except Exception:
            return None

    # ── Check 11: Model Complexity ────────────────────────────────────────

    def _check_model_complexity(self, model, X_train, **kwargs) -> Optional[Finding]:
        """Flag models with extreme parameter counts relative to training size."""
        n_params = None
        cls_name = type(model).__name__

        # Count parameters for tree ensembles
        if hasattr(model, "n_estimators"):
            n_params = getattr(model, "n_estimators", 100)

        # Count for sklearn Pipelines
        if hasattr(model, "named_steps"):
            last = list(model.named_steps.values())[-1]
            if hasattr(last, "n_estimators"):
                n_params = getattr(last, "n_estimators", 100)

        n_samples = X_train.shape[0] if X_train is not None and hasattr(X_train, "shape") else None

        if n_params and n_samples and n_params > n_samples // 10:
            return Finding(
                check_name="model_complexity",
                severity=Severity.INFO,
                headline=f"Model may be over-parameterised ({cls_name}, n_estimators={n_params})",
                detail=f"n_estimators={n_params} vs training samples={n_samples:,}",
                recommendation=(
                    "Consider reducing n_estimators or using early stopping "
                    "to prevent overfitting."
                ),
            )
        return Finding(
            check_name="model_complexity",
            severity=Severity.OK,
            headline=f"Model complexity appears reasonable ({cls_name})",
            detail=f"n_estimators={n_params}, training samples={n_samples}",
        )

    # ── Check 12: Training Size Sufficiency ───────────────────────────────

    def _check_training_size_sufficiency(
        self, X_train, task_type, model_name, **kwargs
    ) -> Optional[Finding]:
        if X_train is None or not hasattr(X_train, "shape"):
            return None
        n_samples, n_features = X_train.shape
        is_dl = any(kw in model_name.lower() for kw in
                    ["bert", "lstm", "transformer", "tabnet", "dl", "neural"])

        if is_dl and n_samples < 5000:
            return Finding(
                check_name="training_size",
                severity=Severity.WARNING,
                headline=f"Small dataset for DL model ({n_samples:,} samples)",
                detail=f"Deep learning models typically need ≥10,000 samples for good generalisation.",
                recommendation=(
                    "Consider XGBoost/LightGBM for tabular tasks with <5k rows, "
                    "or use data augmentation / pretrained models."
                ),
            )
        if n_samples < n_features * 5:
            return Finding(
                check_name="training_size",
                severity=Severity.WARNING,
                headline=f"Low sample-to-feature ratio ({n_samples:,} samples, {n_features} features)",
                detail="Risk of the curse of dimensionality.",
                recommendation=(
                    "Apply feature selection (SelectKBest, RFE) or dimensionality "
                    "reduction (PCA, UMAP) before training."
                ),
            )
        return Finding(
            check_name="training_size",
            severity=Severity.OK,
            headline=f"Training size sufficient ({n_samples:,} samples, {n_features} features)",
            detail="Sample-to-feature ratio is acceptable.",
        )

    # ── Aggregation & Roadmap ─────────────────────────────────────────────

    def _aggregate_severity(self, findings: List[Finding]) -> Severity:
        if any(f.severity == Severity.CRITICAL for f in findings):
            return Severity.CRITICAL
        if any(f.severity == Severity.WARNING for f in findings):
            return Severity.WARNING
        if any(f.severity == Severity.INFO for f in findings):
            return Severity.INFO
        return Severity.OK

    def _build_roadmap(self, findings: List[Finding]) -> List[str]:
        roadmap = []
        priority_order = [Severity.CRITICAL, Severity.WARNING, Severity.INFO]
        for sev in priority_order:
            for f in findings:
                if f.severity == sev and f.recommendation:
                    roadmap.append(
                        f"[{sev.value.upper()}] {f.check_name}: {f.recommendation}"
                    )
        return roadmap

    @staticmethod
    def _get_primary_metric(task_type: str) -> str:
        mapping = {
            "binary_classification":    "roc_auc",
            "multiclass_classification": "accuracy",
            "regression":               "r2",
            "time_series":              "r2",
            "nlp_classification":       "accuracy",
            "computer_vision":          "accuracy",
            "clustering":               "silhouette",
        }
        return mapping.get(task_type, "accuracy")

    # ── Save reports ──────────────────────────────────────────────────────

    def save_report(self, report: InspectionReport) -> Dict[str, str]:
        import datetime
        ts   = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        paths: Dict[str, str] = {}

        # Markdown
        md_path = self.output_dir / f"inspection_report_{ts}.md"
        md_path.write_text(self._render_markdown(report), encoding="utf-8")
        paths["markdown"] = str(md_path)

        # JSON
        json_path = self.output_dir / f"inspection_report_{ts}.json"
        json_path.write_text(
            json.dumps(report.to_dict(), indent=2, default=str), encoding="utf-8"
        )
        paths["json"] = str(json_path)

        # HTML (Plotly)
        html_path = self._render_plotly_html(report, ts)
        if html_path:
            paths["html"] = html_path

        logger.info(f"[INSPECTOR] Report saved → {md_path}")
        return paths

    def _render_markdown(self, report: InspectionReport) -> str:
        icon = _SEVERITY_ICONS[report.overall_severity]
        lines = [
            f"# Model Inspection Report",
            f"**Model:** {report.model_name}  ",
            f"**Task:** {report.task_type}  ",
            f"**Overall:** {icon} {report.overall_severity.value.upper()}  ",
            f"**Generated:** {report.generated_at}  ",
            "",
            "## Diagnostic Findings",
            "",
            "| # | Check | Severity | Headline |",
            "|---|---|---|---|",
        ]
        for i, f in enumerate(report.findings, 1):
            icon_f = _SEVERITY_ICONS[f.severity]
            lines.append(
                f"| {i} | `{f.check_name}` | {icon_f} {f.severity.value} | {f.headline} |"
            )
        lines.append("")
        lines.append("## Details")
        lines.append("")
        for f in report.findings:
            if f.severity in (Severity.CRITICAL, Severity.WARNING):
                icon_f = _SEVERITY_ICONS[f.severity]
                lines += [
                    f"### {icon_f} {f.check_name}",
                    f"**{f.headline}**  ",
                    f"*{f.detail}*  ",
                ]
                if f.recommendation:
                    lines.append(f"> 💡 {f.recommendation}")
                lines.append("")
        if report.improvement_roadmap:
            lines += ["## Improvement Roadmap", ""]
            for i, step in enumerate(report.improvement_roadmap, 1):
                lines.append(f"{i}. {step}")
        return "\n".join(lines)

    def _render_plotly_html(self, report: InspectionReport, ts: str) -> Optional[str]:
        if not HAS_PLOTLY:
            return None
        try:
            sev_colours = {
                "ok": "#2d8a4e",
                "info": "#2471a3",
                "warning": "#e67e22",
                "critical": "#c0392b",
            }
            findings_df = pd.DataFrame([f.to_dict() for f in report.findings])
            if findings_df.empty:
                return None

            fig = px.bar(
                findings_df,
                x="check_name",
                y=[1] * len(findings_df),
                color="severity",
                color_discrete_map=sev_colours,
                text="headline",
                title=f"Inspection Report — {report.model_name} | {report.overall_severity.value.upper()}",
                template="plotly_dark",
            )
            fig.update_traces(textposition="outside")
            fig.update_layout(
                height=500,
                yaxis_visible=False,
                xaxis_title="Diagnostic Check",
                font=dict(family="Inter, sans-serif"),
                paper_bgcolor="#0f172a",
                plot_bgcolor="#1e293b",
            )

            html_path = self.output_dir / f"inspection_report_{ts}.html"
            fig.write_html(str(html_path), include_plotlyjs="cdn")
            return str(html_path)
        except Exception as e:
            logger.warning(f"[INSPECTOR] Plotly HTML render failed: {e}")
            return None
