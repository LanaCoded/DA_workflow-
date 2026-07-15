"""
automl_spark.py — PySpark Big Data Bridge
=========================================
Handles Spark session initialization, reading data, sampling to pandas,
and basic MLlib model building if JVM is available.
If PySpark is not installed, it gracefully falls back.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

logger = logging.getLogger("AutoML")

try:
    import yaml
    HAS_YAML = True
except ImportError:
    HAS_YAML = False

try:
    import pyspark
    from pyspark.sql import SparkSession
    from pyspark.sql.functions import col, count, when, rand
    from pyspark.ml.feature import VectorAssembler, StringIndexer, StandardScaler
    from pyspark.ml.regression import GBTRegressor
    from pyspark.ml.classification import GBTClassifier
    HAS_SPARK = True
except ImportError:
    HAS_SPARK = False


class SparkMLBridge:
    """
    Bridge to manage PySpark executions, load large datasets, and train simple models.
    """

    def __init__(self, config_path: Optional[str] = None):
        self.spark: Optional[SparkSession] = None
        self._config = self._load_config(config_path)
        if HAS_SPARK:
            try:
                self._init_session()
            except Exception as e:
                logger.warning(f"[SPARK] Could not initialize Spark session: {e}. Falling back.")
                self.spark = None

    def _load_config(self, config_path: Optional[str]) -> Dict[str, Any]:
        default_config = {
            "app_name": "DA_workflow_AutoML",
            "master": "local[*]",
            "driver_memory": "4g",
            "executor_memory": "4g",
            "config_params": {
                "spark.sql.shuffle.partitions": "10",
                "spark.default.parallelism": "10",
            }
        }
        if config_path and Path(config_path).exists() and HAS_YAML:
            try:
                with open(config_path, "r") as f:
                    cfg = yaml.safe_load(f)
                    if cfg and "spark" in cfg:
                        return cfg["spark"]
            except Exception as e:
                logger.warning(f"[SPARK] Failed to load config from {config_path}: {e}")
        return default_config

    def _init_session(self) -> None:
        if not HAS_SPARK:
            return
        builder = SparkSession.builder \
            .appName(self._config.get("app_name", "DA_workflow_AutoML")) \
            .master(self._config.get("master", "local[*]")) \
            .config("spark.driver.memory", self._config.get("driver_memory", "4g")) \
            .config("spark.executor.memory", self._config.get("executor_memory", "4g"))

        for k, v in self._config.get("config_params", {}).items():
            builder = builder.config(k, v)

        self.spark = builder.getOrCreate()
        logger.info(f"[SPARK] Session initialized: {self.spark.version}")

    def load_spark_df(self, file_path: str, format_type: Optional[str] = None) -> Any:
        """
        Load a file path into a Spark DataFrame.
        """
        if not self.spark:
            raise RuntimeError("[SPARK] Spark session is not active")

        path = Path(file_path)
        if not format_type:
            ext = path.suffix.lower()
            if ext == ".csv":
                format_type = "csv"
            elif ext in (".parquet", ".pq"):
                format_type = "parquet"
            elif ext in (".json", ".jsonl"):
                format_type = "json"
            elif ext == ".orc":
                format_type = "orc"
            else:
                format_type = "csv"

        logger.info(f"[SPARK] Loading path: {file_path} using format: {format_type}")
        if format_type == "csv":
            return self.spark.read.option("header", "true").option("inferSchema", "true").csv(file_path)
        elif format_type == "parquet":
            return self.spark.read.parquet(file_path)
        elif format_type == "json":
            return self.spark.read.json(file_path)
        elif format_type == "orc":
            return self.spark.read.orc(file_path)
        else:
            return self.spark.read.option("header", "true").option("inferSchema", "true").csv(file_path)

    def sample_to_pandas(self, sdf: Any, n: int = 100_000) -> Any:
        """
        Sample a large Spark DataFrame to a Pandas DataFrame.
        """
        total = sdf.count()
        if total <= n:
            logger.info(f"[SPARK] Total count {total} <= {n}, converting entire DataFrame to Pandas.")
            return sdf.toPandas()

        fraction = float(n) / total
        logger.info(f"[SPARK] Sampling {fraction:.2%} ({n:,} of {total:,} rows) for Pandas conversion.")
        sampled_df = sdf.sample(withReplacement=False, fraction=fraction, seed=42).limit(n)
        return sampled_df.toPandas()

    def train_spark_model(
        self,
        sdf: Any,
        target_col: str,
        task_type: str,
        feature_cols: list[str],
    ) -> Tuple[Any, Dict[str, float]]:
        """
        Train a quick GBT model using Spark MLlib.
        """
        if not self.spark:
            raise RuntimeError("[SPARK] Spark session is not active")

        # Cast target column appropriately
        is_classification = "classification" in task_type.lower()
        if is_classification:
            sdf = sdf.withColumn(target_col, col(target_col).cast("int"))

        # Assemble features
        assembler = VectorAssembler(inputCols=feature_cols, outputCol="features", handleInvalid="skip")
        prepared_data = assembler.transform(sdf)

        train_data, test_data = prepared_data.randomSplit([0.8, 0.2], seed=42)

        metrics = {}
        if is_classification:
            logger.info("[SPARK] Training GBTClassifier...")
            gbt = GBTClassifier(featuresCol="features", labelCol=target_col, maxIter=10, seed=42)
            model = gbt.fit(train_data)
            predictions = model.transform(test_data)
            # Compute evaluation accuracy
            correct = predictions.filter(col(target_col) == col("prediction")).count()
            total = predictions.count()
            metrics["accuracy"] = float(correct) / total if total > 0 else 0.0
        else:
            logger.info("[SPARK] Training GBTRegressor...")
            gbt = GBTRegressor(featuresCol="features", labelCol=target_col, maxIter=10, seed=42)
            model = gbt.fit(train_data)
            predictions = model.transform(test_data)
            # Simple R2 calculation
            from pyspark.ml.evaluation import RegressionEvaluator
            evaluator = RegressionEvaluator(labelCol=target_col, predictionCol="prediction", metricName="r2")
            metrics["r2"] = float(evaluator.evaluate(predictions))

        return model, metrics

    def close(self) -> None:
        if self.spark:
            self.spark.stop()
            self.spark = None
            logger.info("[SPARK] Session stopped")
