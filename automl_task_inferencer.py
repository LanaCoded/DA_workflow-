"""
automl_task_inferencer.py — Natural Language Task Type Inferencer
=================================================================
Infers ML task type from:
  1. Keyword map (instant, no API needed)
  2. Data heuristics (target column analysis)
  3. Groq LLM fallback (when ambiguous)

Returns a standardised task_type string compatible with AutoMLState.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

logger = logging.getLogger("AutoML")

# Groq + LangChain (optional)
try:
    from langchain_groq import ChatGroq
    from langchain_core.messages import HumanMessage
    HAS_GROQ = True
except ImportError:
    HAS_GROQ = False

# ─────────────────────────────────────────────────────────────────────────────
# Keyword → task_type maps
# ─────────────────────────────────────────────────────────────────────────────

_KEYWORD_MAP: Dict[str, List[str]] = {
    "binary_classification": [
        "churn", "fraud", "spam", "default", "cancer", "disease", "survive",
        "survival", "click", "convert", "conversion", "binary", "yes or no",
        "true or false", "0 or 1", "will it", "detect", "diagnose", "predict whether",
        "is it", "classify", "malicious", "anomaly", "attrition", "dropout",
    ],
    "multiclass_classification": [
        "category", "categories", "type", "types", "species", "genre",
        "sentiment", "label", "labels", "class", "classes", "multiclass",
        "multiple classes", "which category", "which type", "product category",
        "classify into", "identify", "recognise", "recognize",
    ],
    "regression": [
        "price", "prices", "cost", "costs", "value", "values", "salary",
        "salaries", "revenue", "sales amount", "amount", "score",
        "rating", "demand", "quantity", "temperature", "how much", "predict",
        "estimate", "continuous", "numeric target", "house price", "stock",
        "medical cost", "insurance", "age", "weight", "income",
    ],
    "time_series": [
        "forecast", "forecasting", "time series", "temporal", "future",
        "next month", "next week", "trend", "seasonal", "seasonality",
        "stock price", "energy consumption", "electricity", "traffic",
        "demand forecast", "sales forecast", "predict future",
    ],
    "clustering": [
        "cluster", "clusters", "group", "groups", "segment", "segments",
        "segmentation", "customer segment", "unsupervised", "no label",
        "without labels", "find patterns", "explore", "similar",
    ],
    "nlp_classification": [
        "text", "nlp", "natural language", "review", "reviews", "tweet",
        "article", "document", "sentence", "token", "bert", "transformer",
        "classify text", "text classification", "summarize", "summarization",
        "sentiment analysis", "intent", "question answer", "ner",
    ],
    "computer_vision": [
        "image", "images", "photo", "photos", "picture", "pictures",
        "vision", "cnn", "object detection", "classify image",
        "identify object", "face", "cifar", "imagenet", "pixel",
    ],
    "dimensionality_reduction": [
        "dimensionality", "dimension", "pca", "umap", "tsne", "reduce",
        "embedding", "visualize high", "feature reduction",
    ],
}

# Ordered for priority — specific > general
_PRIORITY_ORDER = [
    "computer_vision",
    "nlp_classification",
    "time_series",
    "binary_classification",
    "multiclass_classification",
    "regression",
    "clustering",
    "dimensionality_reduction",
]


# ─────────────────────────────────────────────────────────────────────────────
# TaskInferencer
# ─────────────────────────────────────────────────────────────────────────────

class TaskInferencer:
    """
    Infers task type from natural language description + data heuristics.

    Usage:
        inferencer = TaskInferencer(groq_api_key="gsk_...")
        task, confidence, method = inferencer.infer(
            description="predict which customers will churn",
            df=df,
            target_col="churn",
        )
    """

    def __init__(self, groq_api_key: Optional[str] = None, groq_model: str = "llama3-8b-8192"):
        self._groq_key = groq_api_key
        self._groq_model = groq_model

    # ── Public API ────────────────────────────────────────────────────────

    def infer(
        self,
        description: str = "",
        df: Optional[pd.DataFrame] = None,
        target_col: Optional[str] = None,
        has_image_cols: bool = False,
        has_text_cols: bool = False,
        has_datetime_index: bool = False,
    ) -> Tuple[str, float, str]:
        """
        Returns:
            (task_type, confidence 0-1, method: "keyword" | "heuristic" | "groq")
        """
        # 1. Keyword match on description
        if description:
            result = self._keyword_infer(description)
            if result:
                task, score = result
                logger.info(
                    f"[INFERENCER] Task '{task}' inferred via keywords "
                    f"(confidence {score:.2f})"
                )
                return task, score, "keyword"

        # 2. Data heuristics
        if df is not None or any([has_image_cols, has_text_cols, has_datetime_index]):
            result = self._heuristic_infer(
                df, target_col, has_image_cols, has_text_cols, has_datetime_index
            )
            if result:
                task, score = result
                logger.info(
                    f"[INFERENCER] Task '{task}' inferred via heuristics "
                    f"(confidence {score:.2f})"
                )
                return task, score, "heuristic"

        # 3. Groq LLM fallback
        if description and HAS_GROQ and self._groq_key:
            try:
                result = self._groq_infer(description)
                if result:
                    task, score = result
                    logger.info(
                        f"[INFERENCER] Task '{task}' inferred via Groq LLM "
                        f"(confidence {score:.2f})"
                    )
                    return task, score, "groq"
            except Exception as e:
                logger.warning(f"[INFERENCER] Groq inference failed: {e}")

        # 4. Default fallback
        logger.warning(
            "[INFERENCER] Could not infer task type — defaulting to "
            "'binary_classification'"
        )
        return "binary_classification", 0.2, "default"

    # ── Step 1: Keyword match ─────────────────────────────────────────────

    def _keyword_infer(self, description: str) -> Optional[Tuple[str, float]]:
        desc_lower = description.lower()
        scores: Dict[str, int] = {}

        for task, keywords in _KEYWORD_MAP.items():
            hits = sum(1 for kw in keywords if re.search(r"\b" + re.escape(kw) + r"\b", desc_lower))
            if hits > 0:
                scores[task] = hits

        if not scores:
            return None

        # Score by priority order for tie-breaking
        best_task = max(
            scores.keys(),
            key=lambda t: (scores[t], -_PRIORITY_ORDER.index(t))
        )
        n_kw = len(_KEYWORD_MAP[best_task])
        confidence = min(0.99, 0.5 + 0.1 * scores[best_task])
        return best_task, confidence

    # ── Step 2: Data heuristics ───────────────────────────────────────────

    def _heuristic_infer(
        self,
        df: Optional[pd.DataFrame],
        target_col: Optional[str],
        has_image_cols: bool,
        has_text_cols: bool,
        has_datetime_index: bool,
    ) -> Optional[Tuple[str, float]]:
        if has_image_cols:
            return "computer_vision", 0.9

        if has_text_cols and target_col is None:
            return "nlp_classification", 0.75

        if has_datetime_index:
            return "time_series", 0.8

        if df is None:
            return None

        if target_col is None:
            return "clustering", 0.6

        if target_col not in df.columns:
            return None

        target = df[target_col].dropna()
        dtype_kind = target.dtype.kind  # 'f'=float, 'i'=int, 'u'=uint, 'O'=object, 'b'=bool

        n_unique = target.nunique()
        n_total  = len(target)

        # Text target
        if dtype_kind == "O":
            if n_unique == 2:
                return "binary_classification", 0.9
            if n_unique <= 30:
                return "multiclass_classification", 0.85
            return "nlp_classification", 0.6

        # Boolean
        if dtype_kind == "b":
            return "binary_classification", 0.95

        # Numeric target
        if dtype_kind in ("f", "i", "u"):
            if n_unique == 2:
                return "binary_classification", 0.92
            unique_ratio = n_unique / n_total
            if n_unique <= 20 or (unique_ratio < 0.02 and n_unique < 50):
                return "multiclass_classification", 0.85
            # Continuous — check for datetime index
            if hasattr(df.index, "dtype") and str(df.index.dtype).startswith("datetime"):
                return "time_series", 0.8
            return "regression", 0.88

        return None

    # ── Step 3: Groq LLM ─────────────────────────────────────────────────

    def _groq_infer(self, description: str) -> Optional[Tuple[str, float]]:
        if not HAS_GROQ or not self._groq_key:
            return None

        valid_tasks = ", ".join(_PRIORITY_ORDER)
        prompt = (
            f"You are an ML task classifier. Given the following task description, "
            f"respond with ONLY the task type from this exact list:\n"
            f"{valid_tasks}\n\n"
            f"Task description: '{description}'\n\n"
            f"Respond with ONLY the task type — nothing else."
        )
        llm = ChatGroq(
            api_key=self._groq_key,
            model=self._groq_model,
            temperature=0.0,
            max_tokens=20,
        )
        response = llm.invoke([HumanMessage(content=prompt)])
        raw = response.content.strip().lower().replace(" ", "_")

        # Extract valid task from response
        for task in _PRIORITY_ORDER:
            if task in raw:
                return task, 0.8

        return None

    # ── Utility ───────────────────────────────────────────────────────────

    @staticmethod
    def list_task_types() -> List[str]:
        return list(_PRIORITY_ORDER)

    @staticmethod
    def task_type_to_problem_type(task_type: str) -> str:
        """Map task_type string to sklearn-style problem type."""
        mapping = {
            "binary_classification":    "classification",
            "multiclass_classification": "classification",
            "regression":               "regression",
            "time_series":              "regression",
            "clustering":               "clustering",
            "nlp_classification":       "classification",
            "computer_vision":          "classification",
            "dimensionality_reduction": "unsupervised",
        }
        return mapping.get(task_type, "classification")
