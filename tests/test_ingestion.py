"""
tests/test_ingestion.py — Data Ingestion Engine Unit Tests
"""

import sys
import os
import tempfile
import pytest
import pandas as pd
import numpy as np
from pathlib import Path
from automl_ingestion import DataIngestionEngine


@pytest.fixture
def tmp_csv_file():
    with tempfile.NamedTemporaryFile(suffix=".csv", mode="w", delete=False) as f:
        # Create csv with some mixed content, comma-formatted numbers, and date columns
        f.write("name,salary,hire_date,empty_col\n")
        f.write("Alice,\"1,200\",2023-01-01,\n")
        f.write("Bob,\"4,500\",2022-05-15,\n")
        f.write("Charlie,\"9,000\",2020-11-20,\n")
        name = f.name
    yield name
    if os.path.exists(name):
        os.remove(name)


def test_ingestion_csv_loading(tmp_csv_file):
    engine = DataIngestionEngine()
    df = engine.load(tmp_csv_file)

    assert df.shape[0] == 3
    # empty_col should have been dropped
    assert "empty_col" not in df.columns
    # salary should be coerced to numeric
    assert pd.api.types.is_numeric_dtype(df["salary"])
    assert df["salary"].iloc[0] == 1200.0
    # hire_date should be parsed as datetime
    assert pd.api.types.is_datetime64_any_dtype(df["hire_date"])


def test_ingestion_format_detection():
    engine = DataIngestionEngine()
    assert engine.detect_format("test.csv") == "csv"
    assert engine.detect_format("data.parquet") == "parquet"
    assert engine.detect_format("sheet.xlsx") == "excel"

    with pytest.raises(ValueError, match="Unsupported extension"):
        engine.detect_format("data.unknown")


def test_ingestion_profile_source(tmp_csv_file):
    engine = DataIngestionEngine()
    meta = engine.profile_source(tmp_csv_file)
    assert meta["format"] == "csv"
    assert meta["size_mb"] >= 0.0
    assert not meta["is_big_dataset"]
