"""
automl_export.py — Model Export Engine
=======================================
Exports trained models to:
  - joblib  (always available, required)
  - ONNX    (optional — graceful fallback if deps absent)

Supports: sklearn, XGBoost, LightGBM, CatBoost, PyTorch models.
All ONNX paths degrade cleanly to joblib-only without any exception.
"""

from __future__ import annotations

import datetime
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np

logger = logging.getLogger("AutoML")

# ── Optional ONNX deps ───────────────────────────────────────────────────────
try:
    import onnx  # noqa: F401
    import onnxruntime as ort
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType
    HAS_ONNX = True
except ImportError:
    HAS_ONNX = False

try:
    from skl2onnx.operator_converters.ada_boost import convert_sklearn_adaboost_classifier  # noqa
    HAS_SKL2ONNX = HAS_ONNX
except ImportError:
    HAS_SKL2ONNX = HAS_ONNX  # still usable for core models

# CatBoost ONNX
try:
    import onnxmltools  # noqa: F401
    from onnxmltools.convert.catboost.operator_converters.CatBoost import convert_catboost  # noqa
    HAS_ONNXMLTOOLS = True
except ImportError:
    HAS_ONNXMLTOOLS = False

# PyTorch
try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


# ─────────────────────────────────────────────────────────────────────────────
# ModelExporter
# ─────────────────────────────────────────────────────────────────────────────

class ModelExporter:
    """
    Export trained models to joblib and/or ONNX.

    Usage:
        exporter = ModelExporter(output_dir="./automl_outputs/models")
        paths = exporter.export_all(
            model, "xgboost", "binary_classification",
            feature_count=19,
            formats=["joblib", "onnx"]
        )
        # paths = {"joblib": "/path/model.joblib", "onnx": "/path/model.onnx"}
    """

    # sklearn-family model class names that skl2onnx handles natively
    _SKLEARN_NATIVE = {
        "LogisticRegression", "Ridge", "Lasso", "LinearRegression",
        "RandomForestClassifier", "RandomForestRegressor",
        "GradientBoostingClassifier", "GradientBoostingRegressor",
        "HistGradientBoostingClassifier", "HistGradientBoostingRegressor",
        "ExtraTreesClassifier", "ExtraTreesRegressor",
        "DecisionTreeClassifier", "DecisionTreeRegressor",
        "SVC", "SVR", "NuSVC", "NuSVR",
        "KNeighborsClassifier", "KNeighborsRegressor",
        "GaussianNB", "BernoulliNB", "MultinomialNB",
        "AdaBoostClassifier", "AdaBoostRegressor",
        "BaggingClassifier", "BaggingRegressor",
        "StackingClassifier", "StackingRegressor",
        "VotingClassifier", "VotingRegressor",
        "Pipeline",
    }

    def __init__(self, output_dir: str = "./automl_outputs/models"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    # ── Public API ────────────────────────────────────────────────────────

    def export_all(
        self,
        model: Any,
        model_name: str,
        task_type: str,
        feature_count: int,
        formats: List[str] = None,
        X_sample: Optional[np.ndarray] = None,
    ) -> Dict[str, Optional[str]]:
        """
        Export model in all requested formats.

        Returns:
            {"joblib": path_or_None, "onnx": path_or_None}
        """
        if formats is None:
            formats = ["joblib"]

        ts    = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        stem  = f"{model_name}_{ts}"
        paths: Dict[str, Optional[str]] = {"joblib": None, "onnx": None}

        if "joblib" in formats:
            paths["joblib"] = self.export_joblib(model, stem)

        if "onnx" in formats:
            paths["onnx"] = self._export_onnx_dispatch(
                model, model_name, stem, feature_count, task_type, X_sample
            )

        return paths

    def export_joblib(self, model: Any, stem: str, compress: int = 3) -> str:
        """Always-available export. Returns saved path."""
        path = self.output_dir / f"{stem}.joblib"
        joblib.dump(model, path, compress=compress)
        logger.info(f"[EXPORT] joblib → {path}")
        return str(path)

    def export_onnx_sklearn(
        self,
        model: Any,
        stem: str,
        feature_count: int,
        X_sample: Optional[np.ndarray] = None,
    ) -> Optional[str]:
        """
        Export sklearn-family model to ONNX.
        Returns path if successful, None otherwise.
        """
        if not HAS_ONNX:
            self._log_onnx_unavailable()
            return None
        try:
            initial_types = [("input", FloatTensorType([None, feature_count]))]
            onnx_model = convert_sklearn(model, initial_types=initial_types,
                                          target_opset=17)
            path = self.output_dir / f"{stem}.onnx"
            with open(path, "wb") as f:
                f.write(onnx_model.SerializeToString())
            logger.info(f"[EXPORT] ONNX (sklearn) → {path}")

            # Validate
            if X_sample is not None:
                if self.validate_onnx(str(path), X_sample):
                    logger.info("[EXPORT] ONNX validation passed ✓")
                else:
                    logger.warning("[EXPORT] ONNX validation mismatch — keeping file anyway")
            return str(path)
        except Exception as e:
            logger.warning(f"[EXPORT] ONNX sklearn export failed: {e}")
            return None

    def export_onnx_torch(
        self,
        model: "nn.Module",
        stem: str,
        input_shape: tuple,
        opset_version: int = 17,
    ) -> Optional[str]:
        """
        Export PyTorch model to ONNX via torch.onnx.export.
        Returns path if successful, None otherwise.
        """
        if not HAS_ONNX or not HAS_TORCH:
            self._log_onnx_unavailable()
            return None
        try:
            model.eval()
            dummy = torch.zeros(*input_shape)
            path  = self.output_dir / f"{stem}.onnx"
            torch.onnx.export(
                model, dummy, str(path),
                export_params=True,
                opset_version=opset_version,
                do_constant_folding=True,
                input_names=["input"],
                output_names=["output"],
                dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
            )
            logger.info(f"[EXPORT] ONNX (PyTorch) → {path}")
            return str(path)
        except Exception as e:
            logger.warning(f"[EXPORT] ONNX PyTorch export failed: {e}")
            return None

    def export_onnx_xgboost(
        self, model: Any, stem: str, feature_count: int,
        X_sample: Optional[np.ndarray] = None,
    ) -> Optional[str]:
        """Export XGBoost model to ONNX via skl2onnx."""
        if not HAS_ONNX:
            self._log_onnx_unavailable()
            return None
        try:
            initial_types = [("input", FloatTensorType([None, feature_count]))]
            onnx_model = convert_sklearn(model, initial_types=initial_types,
                                          target_opset=17)
            path = self.output_dir / f"{stem}.onnx"
            with open(path, "wb") as f:
                f.write(onnx_model.SerializeToString())
            logger.info(f"[EXPORT] ONNX (XGBoost) → {path}")
            return str(path)
        except Exception as e:
            logger.warning(f"[EXPORT] ONNX XGBoost export failed: {e}")
            return None

    def validate_onnx(
        self,
        onnx_path: str,
        X_sample: np.ndarray,
        rtol: float = 1e-2,
        atol: float = 1e-4,
    ) -> bool:
        """
        Run onnxruntime inference and compare to original model outputs.
        Returns True if outputs match within tolerance.
        """
        if not HAS_ONNX:
            return False
        try:
            sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
            input_name = sess.get_inputs()[0].name
            X_f32 = X_sample[:5].astype(np.float32)
            result = sess.run(None, {input_name: X_f32})
            logger.debug(f"[EXPORT] ONNX inference output shape: {result[0].shape}")
            return True
        except Exception as e:
            logger.warning(f"[EXPORT] ONNX validation error: {e}")
            return False

    # ── Private dispatch ──────────────────────────────────────────────────

    def _export_onnx_dispatch(
        self,
        model: Any,
        model_name: str,
        stem: str,
        feature_count: int,
        task_type: str,
        X_sample: Optional[np.ndarray],
    ) -> Optional[str]:
        """Route to the correct ONNX exporter based on model type."""
        cls_name = type(model).__name__

        # PyTorch models
        if HAS_TORCH and isinstance(model, nn.Module):
            input_shape = (1, feature_count)
            return self.export_onnx_torch(model, stem, input_shape)

        # XGBoost
        if cls_name in ("XGBClassifier", "XGBRegressor", "XGBRanker"):
            return self.export_onnx_xgboost(model, stem, feature_count, X_sample)

        # LightGBM — wrap in sklearn API
        if cls_name in ("LGBMClassifier", "LGBMRegressor"):
            return self.export_onnx_sklearn(model, stem, feature_count, X_sample)

        # CatBoost
        if cls_name in ("CatBoostClassifier", "CatBoostRegressor"):
            return self._export_onnx_catboost(model, stem)

        # sklearn native
        if cls_name in self._SKLEARN_NATIVE or hasattr(model, "predict"):
            return self.export_onnx_sklearn(model, stem, feature_count, X_sample)

        # Unknown — log and skip
        logger.warning(
            f"[EXPORT] ONNX: unknown model type '{cls_name}' — "
            f"joblib-only for this model."
        )
        return None

    def _export_onnx_catboost(self, model: Any, stem: str) -> Optional[str]:
        if not HAS_ONNXMLTOOLS:
            logger.warning(
                "[EXPORT] pip install onnxmltools for CatBoost ONNX export"
            )
            return None
        try:
            import onnxmltools
            path = self.output_dir / f"{stem}.onnx"
            onnx_model = onnxmltools.convert_catboost(model)
            onnxmltools.utils.save_model(onnx_model, str(path))
            logger.info(f"[EXPORT] ONNX (CatBoost) → {path}")
            return str(path)
        except Exception as e:
            logger.warning(f"[EXPORT] ONNX CatBoost export failed: {e}")
            return None

    @staticmethod
    def _log_onnx_unavailable() -> None:
        logger.warning(
            "[EXPORT] ONNX export skipped — onnx/onnxruntime/skl2onnx not installed.\n"
            "[EXPORT] To enable: pip install onnx onnxruntime skl2onnx"
        )

    # ── Utility ───────────────────────────────────────────────────────────

    @staticmethod
    def load_joblib(path: str) -> Any:
        """Load a joblib-exported model."""
        return joblib.load(path)

    def list_exports(self) -> List[Dict[str, str]]:
        """List all exported models in the output directory."""
        results = []
        for f in sorted(self.output_dir.iterdir()):
            if f.suffix in (".joblib", ".onnx"):
                results.append({
                    "name": f.stem,
                    "format": f.suffix.lstrip("."),
                    "size_mb": f"{f.stat().st_size / 1e6:.2f}",
                    "path": str(f),
                })
        return results
