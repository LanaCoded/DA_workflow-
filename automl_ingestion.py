"""
automl_ingestion.py — Universal File Ingestion Engine
======================================================
Supports 20+ file formats with automatic encoding detection,
schema hardening, and PySpark size routing.

All formats are tried with graceful ImportError fallback.
"""

from __future__ import annotations

import logging
import os
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import pandas as pd

logger = logging.getLogger("AutoML")

# ── Optional dependency flags ────────────────────────────────────────────────

try:
    import chardet
    HAS_CHARDET = True
except ImportError:
    HAS_CHARDET = False

try:
    import openpyxl
    HAS_OPENPYXL = True
except ImportError:
    HAS_OPENPYXL = False

try:
    import pyarrow  # noqa: F401
    HAS_PYARROW = True
except ImportError:
    HAS_PYARROW = False

try:
    import pyreadstat  # noqa: F401
    HAS_PYREADSTAT = True
except ImportError:
    HAS_PYREADSTAT = False

try:
    import scipy.io.arff  # noqa: F401
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

try:
    import tables  # noqa: F401  (PyTables for HDF5)
    HAS_TABLES = True
except ImportError:
    HAS_TABLES = False

try:
    import fastavro  # noqa: F401
    HAS_FASTAVRO = True
except ImportError:
    HAS_FASTAVRO = False

try:
    from sqlalchemy import create_engine, text as sql_text
    HAS_SQLALCHEMY = True
except ImportError:
    HAS_SQLALCHEMY = False

try:
    import pyspark  # noqa: F401
    HAS_PYSPARK = True
except ImportError:
    HAS_PYSPARK = False

# ── Format registry ──────────────────────────────────────────────────────────

EXTENSION_MAP: Dict[str, str] = {
    ".csv":       "csv",
    ".tsv":       "tsv",
    ".txt":       "csv",
    ".xlsx":      "excel",
    ".xls":       "excel",
    ".xlsm":      "excel",
    ".parquet":   "parquet",
    ".pq":        "parquet",
    ".json":      "json",
    ".jsonl":     "jsonlines",
    ".ndjson":    "jsonlines",
    ".feather":   "feather",
    ".ftr":       "feather",
    ".h5":        "hdf5",
    ".hdf5":      "hdf5",
    ".he5":       "hdf5",
    ".db":        "sqlite",
    ".sqlite":    "sqlite",
    ".sqlite3":   "sqlite",
    ".sas7bdat":  "sas",
    ".xpt":       "sas_xpt",
    ".dta":       "stata",
    ".arff":      "arff",
    ".orc":       "orc",
    ".avro":      "avro",
}

SPARK_THRESHOLD_MB: float = float(os.environ.get("SPARK_THRESHOLD_MB", "500"))


# ─────────────────────────────────────────────────────────────────────────────
# DataIngestionEngine
# ─────────────────────────────────────────────────────────────────────────────

class DataIngestionEngine:
    """
    Universal file loader. Accepts any path or SQL connection string.

    Usage:
        engine = DataIngestionEngine()
        df = engine.load("data.xlsx")
        df = engine.load("sqlite:///mydb.db", table_name="sales")
        df = engine.load("/dir/of/csvs/")
    """

    def __init__(self, spark_threshold_mb: float = SPARK_THRESHOLD_MB):
        self._threshold_mb = spark_threshold_mb

    # ── Public API ────────────────────────────────────────────────────────

    def load(
        self,
        source: Union[str, Path],
        table_name: Optional[str] = None,
        sheet_name: Union[str, int] = 0,
        hdf5_key: str = "data",
        encoding: Optional[str] = None,
        nrows: Optional[int] = None,
    ) -> pd.DataFrame:
        """
        Load any supported source into a pandas DataFrame.

        Args:
            source:      File path, directory, or SQL connection string
            table_name:  For SQLite / SQLAlchemy sources
            sheet_name:  For Excel sources
            hdf5_key:    For HDF5 sources
            encoding:    Force encoding (default: auto-detect via chardet)
            nrows:       Limit rows loaded (for preview / testing)
        Returns:
            pd.DataFrame with hardened schema
        """
        source_str = str(source)

        # SQL connection string
        if source_str.startswith(("sqlite:///", "postgresql://", "mysql://",
                                   "mssql://", "oracle://")):
            return self._load_sql(source_str, table_name, nrows)

        path = Path(source_str)

        if not path.exists():
            raise FileNotFoundError(f"[INGESTION] Source not found: {path}")

        # Directory of files
        if path.is_dir():
            return self._load_directory(path, nrows=nrows)

        size_mb = path.stat().st_size / (1024 * 1024)
        fmt = self.detect_format(path)

        logger.info(
            f"[INGESTION] Loading {path.name} ({size_mb:.1f} MB) as {fmt}"
        )

        # Big data routing
        if size_mb > self._threshold_mb:
            logger.info(
                f"[INGESTION] File {size_mb:.1f} MB > threshold "
                f"{self._threshold_mb} MB — activating big-data path"
            )
            return self._big_data_load(path, fmt, nrows)

        # Standard load
        df = self._dispatch(path, fmt, table_name, sheet_name, hdf5_key, encoding, nrows)
        df = self._harden_schema(df)
        logger.info(f"[INGESTION] Loaded {df.shape[0]:,} rows × {df.shape[1]} cols")
        return df

    def detect_format(self, path: Union[str, Path]) -> str:
        """Return the format string for a given file path."""
        ext = Path(path).suffix.lower()
        fmt = EXTENSION_MAP.get(ext)
        if fmt is None:
            raise ValueError(
                f"[INGESTION] Unsupported extension: '{ext}'. "
                f"Supported: {sorted(EXTENSION_MAP.keys())}"
            )
        return fmt

    def detect_encoding(self, path: Union[str, Path]) -> str:
        """Detect file encoding using chardet (falls back to utf-8)."""
        if not HAS_CHARDET:
            return "utf-8"
        with open(path, "rb") as f:
            raw = f.read(min(100_000, Path(path).stat().st_size))
        result = chardet.detect(raw)
        detected = result.get("encoding") or "utf-8"
        logger.debug(
            f"[INGESTION] Detected encoding: {detected} "
            f"(confidence {result.get('confidence', 0):.0%})"
        )
        return detected

    def get_byte_size(self, path: Union[str, Path]) -> int:
        return Path(path).stat().st_size

    def is_big_dataset(self, path: Union[str, Path]) -> bool:
        mb = self.get_byte_size(path) / (1024 * 1024)
        return mb > self._threshold_mb

    # ── Format dispatch ───────────────────────────────────────────────────

    def _dispatch(
        self, path: Path, fmt: str, table_name, sheet_name, hdf5_key, encoding, nrows
    ) -> pd.DataFrame:
        if fmt == "csv":
            return self._load_csv(path, sep=",", encoding=encoding, nrows=nrows)
        elif fmt == "tsv":
            return self._load_csv(path, sep="\t", encoding=encoding, nrows=nrows)
        elif fmt == "excel":
            return self._load_excel(path, sheet_name=sheet_name, nrows=nrows)
        elif fmt == "parquet":
            return self._load_parquet(path, nrows=nrows)
        elif fmt == "json":
            return self._load_json(path, nrows=nrows)
        elif fmt == "jsonlines":
            return self._load_jsonlines(path, nrows=nrows)
        elif fmt == "feather":
            return self._load_feather(path)
        elif fmt == "hdf5":
            return self._load_hdf5(path, key=hdf5_key)
        elif fmt == "sqlite":
            return self._load_sqlite(path, table_name=table_name, nrows=nrows)
        elif fmt == "sas":
            return self._load_sas(path, nrows=nrows)
        elif fmt == "sas_xpt":
            return self._load_sas_xpt(path, nrows=nrows)
        elif fmt == "stata":
            return self._load_stata(path, nrows=nrows)
        elif fmt == "arff":
            return self._load_arff(path)
        elif fmt == "orc":
            return self._load_orc(path)
        elif fmt == "avro":
            return self._load_avro(path)
        else:
            raise ValueError(f"[INGESTION] No loader for format: {fmt}")

    # ── Individual loaders ────────────────────────────────────────────────

    def _load_csv(
        self, path: Path, sep: str = ",",
        encoding: Optional[str] = None, nrows: Optional[int] = None
    ) -> pd.DataFrame:
        enc = encoding or self.detect_encoding(path)
        try:
            return pd.read_csv(path, sep=sep, encoding=enc, nrows=nrows,
                               low_memory=False, on_bad_lines="warn")
        except UnicodeDecodeError:
            logger.warning(f"[INGESTION] Encoding {enc} failed; retrying with latin-1")
            return pd.read_csv(path, sep=sep, encoding="latin-1", nrows=nrows,
                               low_memory=False, on_bad_lines="warn")

    def _load_excel(
        self, path: Path, sheet_name=0, nrows: Optional[int] = None
    ) -> pd.DataFrame:
        if not HAS_OPENPYXL:
            raise ImportError("[INGESTION] pip install openpyxl for Excel support")
        return pd.read_excel(path, sheet_name=sheet_name, nrows=nrows)

    def _load_parquet(self, path: Path, nrows: Optional[int] = None) -> pd.DataFrame:
        df = pd.read_parquet(path)
        return df.head(nrows) if nrows else df

    def _load_json(self, path: Path, nrows: Optional[int] = None) -> pd.DataFrame:
        try:
            df = pd.read_json(path)
        except ValueError:
            df = pd.read_json(path, lines=True)
        return df.head(nrows) if nrows else df

    def _load_jsonlines(self, path: Path, nrows: Optional[int] = None) -> pd.DataFrame:
        df = pd.read_json(path, lines=True)
        return df.head(nrows) if nrows else df

    def _load_feather(self, path: Path) -> pd.DataFrame:
        return pd.read_feather(path)

    def _load_hdf5(self, path: Path, key: str = "data") -> pd.DataFrame:
        if not HAS_TABLES:
            raise ImportError("[INGESTION] pip install tables for HDF5 support")
        try:
            return pd.read_hdf(path, key=key)
        except KeyError:
            # Try first available key
            import tables as tb
            with tb.open_file(str(path)) as f:
                first_key = f.root._v_children.keys().__iter__().__next__()
            logger.warning(f"[INGESTION] Key '{key}' not found; using '{first_key}'")
            return pd.read_hdf(path, key=first_key)

    def _load_sqlite(
        self, path: Path, table_name: Optional[str] = None,
        nrows: Optional[int] = None
    ) -> pd.DataFrame:
        conn = sqlite3.connect(str(path))
        if table_name is None:
            cur = conn.cursor()
            cur.execute("SELECT name FROM sqlite_master WHERE type='table'")
            tables = [r[0] for r in cur.fetchall()]
            if not tables:
                raise ValueError(f"[INGESTION] No tables found in {path}")
            table_name = tables[0]
            logger.info(f"[INGESTION] SQLite: auto-selected table '{table_name}'")
        query = f"SELECT * FROM {table_name}"
        if nrows:
            query += f" LIMIT {nrows}"
        df = pd.read_sql_query(query, conn)
        conn.close()
        return df

    def _load_sql(
        self, conn_str: str, table_name: Optional[str] = None,
        nrows: Optional[int] = None
    ) -> pd.DataFrame:
        if not HAS_SQLALCHEMY:
            raise ImportError("[INGESTION] pip install sqlalchemy for SQL source support")
        engine = create_engine(conn_str)
        with engine.connect() as conn:
            if table_name:
                query = f"SELECT * FROM {table_name}"
                if nrows:
                    query += f" LIMIT {nrows}"
                return pd.read_sql(sql_text(query), conn)
            else:
                raise ValueError(
                    "[INGESTION] Please specify table_name for SQL connection string"
                )

    def _load_sas(self, path: Path, nrows: Optional[int] = None) -> pd.DataFrame:
        if not HAS_PYREADSTAT:
            raise ImportError("[INGESTION] pip install pyreadstat for SAS support")
        import pyreadstat
        df, meta = pyreadstat.read_sas7bdat(str(path), row_limit=nrows or 0)
        return df

    def _load_sas_xpt(self, path: Path, nrows: Optional[int] = None) -> pd.DataFrame:
        if not HAS_PYREADSTAT:
            raise ImportError("[INGESTION] pip install pyreadstat for SAS XPT support")
        import pyreadstat
        df, meta = pyreadstat.read_xport(str(path), row_limit=nrows or 0)
        return df

    def _load_stata(self, path: Path, nrows: Optional[int] = None) -> pd.DataFrame:
        if not HAS_PYREADSTAT:
            raise ImportError("[INGESTION] pip install pyreadstat for Stata support")
        import pyreadstat
        df, meta = pyreadstat.read_dta(str(path), row_limit=nrows or 0)
        return df

    def _load_arff(self, path: Path) -> pd.DataFrame:
        if not HAS_SCIPY:
            raise ImportError("[INGESTION] pip install scipy for ARFF support")
        from scipy.io.arff import loadarff
        data, meta = loadarff(str(path))
        df = pd.DataFrame(data)
        # Decode bytes columns
        for col in df.select_dtypes(["object"]).columns:
            df[col] = df[col].apply(
                lambda x: x.decode("utf-8") if isinstance(x, bytes) else x
            )
        return df

    def _load_orc(self, path: Path) -> pd.DataFrame:
        if not HAS_PYARROW:
            raise ImportError("[INGESTION] pip install pyarrow for ORC support")
        import pyarrow.orc as orc
        return orc.read_table(str(path)).to_pandas()

    def _load_avro(self, path: Path) -> pd.DataFrame:
        if not HAS_FASTAVRO:
            raise ImportError("[INGESTION] pip install fastavro for Avro support")
        import fastavro
        with open(path, "rb") as f:
            records = list(fastavro.reader(f))
        return pd.DataFrame(records)

    def _load_directory(
        self, directory: Path, nrows: Optional[int] = None
    ) -> pd.DataFrame:
        """Concatenate all files of the same detected format in a directory."""
        files = sorted(directory.iterdir())
        if not files:
            raise ValueError(f"[INGESTION] Directory is empty: {directory}")

        # Find dominant extension
        from collections import Counter
        ext_counts = Counter(f.suffix.lower() for f in files if f.is_file())
        dominant_ext = ext_counts.most_common(1)[0][0]
        matched = [f for f in files if f.suffix.lower() == dominant_ext]

        logger.info(
            f"[INGESTION] Directory mode: {len(matched)} {dominant_ext} files"
        )
        dfs = []
        for f in matched:
            try:
                dfs.append(self.load(f, nrows=nrows))
            except Exception as e:
                logger.warning(f"[INGESTION] Skipping {f.name}: {e}")
        if not dfs:
            raise ValueError(f"[INGESTION] No loadable files in {directory}")
        return pd.concat(dfs, ignore_index=True)

    # ── Big-data path ─────────────────────────────────────────────────────

    def _big_data_load(
        self, path: Path, fmt: str, nrows: Optional[int] = None
    ) -> pd.DataFrame:
        """
        For datasets > threshold_mb:
        1. Try PySpark (if available)
        2. Fall back to chunked pandas + concat
        """
        if HAS_PYSPARK:
            return self._load_via_spark(path, fmt)
        else:
            logger.info(
                "[INGESTION] PySpark not installed — using chunked pandas"
            )
            return self._load_chunked(path, fmt)

    def _load_via_spark(self, path: Path, fmt: str) -> pd.DataFrame:
        """Load with PySpark and convert to pandas via sample."""
        try:
            from automl_spark import SparkMLBridge
            bridge = SparkMLBridge()
            sdf = bridge.load_spark_df(str(path))
            logger.info(
                f"[INGESTION] Loaded via Spark: {sdf.count():,} rows. "
                f"Converting sample to pandas."
            )
            return bridge.sample_to_pandas(sdf, n=500_000)
        except Exception as e:
            logger.warning(
                f"[INGESTION] Spark load failed ({e}); falling back to chunked pandas"
            )
            return self._load_chunked(path, fmt)

    def _load_chunked(self, path: Path, fmt: str) -> pd.DataFrame:
        """Chunked read for large CSVs / TSVs."""
        if fmt not in ("csv", "tsv"):
            logger.warning(
                f"[INGESTION] Chunked read only supports CSV/TSV; "
                f"loading {fmt} directly (may be slow)"
            )
            return self._dispatch(path, fmt, None, 0, "data", None, None)

        enc = self.detect_encoding(path)
        sep = "\t" if fmt == "tsv" else ","
        chunk_size = 50_000
        chunks = []
        for chunk in pd.read_csv(path, sep=sep, encoding=enc,
                                  chunksize=chunk_size, low_memory=False):
            chunks.append(chunk)

        df = pd.concat(chunks, ignore_index=True)
        logger.info(f"[INGESTION] Chunked load complete: {df.shape[0]:,} rows")
        return df

    # ── Schema hardening ──────────────────────────────────────────────────

    def _harden_schema(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Post-load schema repair:
        1. Strip whitespace from string column names
        2. Coerce pseudo-numeric columns (e.g. "1,234" → 1234.0)
        3. Auto-parse date columns
        4. Decode remaining bytes columns
        5. Drop fully-empty columns
        """
        # 1. Column name cleanup
        df.columns = [str(c).strip() for c in df.columns]

        # 2. Bytes decode
        for col in df.select_dtypes(["object"]).columns:
            sample = df[col].dropna().head(10)
            if sample.apply(lambda x: isinstance(x, bytes)).any():
                df[col] = df[col].apply(
                    lambda x: x.decode("utf-8", errors="replace")
                    if isinstance(x, bytes) else x
                )

        # 3. Comma-formatted numbers
        for col in df.select_dtypes(["object"]).columns:
            sample = df[col].dropna().astype(str).head(100)
            has_comma_num = sample.str.match(r"^-?[\d,]+\.?\d*$").sum() > len(sample) * 0.5
            if has_comma_num:
                try:
                    df[col] = (
                        df[col].astype(str)
                        .str.replace(",", "", regex=False)
                        .pipe(pd.to_numeric, errors="coerce")
                    )
                    continue
                except Exception:
                    pass
            # 4. Numeric coercion for fully-numeric object columns
            try:
                converted = pd.to_numeric(df[col], errors="coerce")
                if converted.notna().sum() > df[col].notna().sum() * 0.8:
                    df[col] = converted
            except Exception:
                pass

        # 5. Date auto-parse
        for col in df.select_dtypes(["object"]).columns:
            sample = df[col].dropna().astype(str).head(50)
            date_like = sample.str.match(
                r"\d{4}[-/]\d{2}[-/]\d{2}|\d{2}[-/]\d{2}[-/]\d{4}"
            ).sum()
            if date_like > len(sample) * 0.7:
                try:
                    df[col] = pd.to_datetime(df[col], infer_datetime_format=True,
                                              errors="coerce")
                except Exception:
                    pass

        # 6. Drop fully-empty columns
        before = df.shape[1]
        df = df.dropna(axis=1, how="all")
        dropped = before - df.shape[1]
        if dropped:
            logger.info(f"[INGESTION] Dropped {dropped} fully-empty columns")

        return df

    # ── Metadata ──────────────────────────────────────────────────────────

    def profile_source(self, path: Union[str, Path]) -> Dict[str, Any]:
        """Return lightweight metadata about a source without fully loading it."""
        p = Path(path)
        size_mb = p.stat().st_size / (1024 * 1024)
        fmt = self.detect_format(p)
        return {
            "path": str(p),
            "format": fmt,
            "size_mb": round(size_mb, 2),
            "is_big_dataset": size_mb > self._threshold_mb,
            "pyspark_available": HAS_PYSPARK,
            "encoding": self.detect_encoding(p) if fmt in ("csv", "tsv") else "n/a",
        }
