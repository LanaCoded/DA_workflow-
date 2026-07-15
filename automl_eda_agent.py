"""
automl_eda_agent.py — LangChain + Groq EDA Agent
==================================================
Drives a ReAct agent that calls 14 EDA tools against a DataFrame,
produces an interactive Plotly Dash dashboard, and returns a
structured EDAReport with plots, narrative, and recommendations.

Requires: langchain-groq, langchain-core, plotly, dash
Gracefully degrades to rule-based EDA if Groq key is absent.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger("AutoML")

# ── Optional deps ─────────────────────────────────────────────────────────────
try:
    from langchain_groq import ChatGroq
    from langchain.agents import AgentExecutor, create_react_agent
    from langchain_core.prompts import PromptTemplate
    from langchain_core.tools import tool
    HAS_LANGCHAIN = True
    HAS_GROQ = True
except ImportError:
    HAS_LANGCHAIN = False
    HAS_GROQ = False

try:
    import plotly.graph_objects as go
    import plotly.express as px
    from plotly.subplots import make_subplots
    HAS_PLOTLY = True
except ImportError:
    HAS_PLOTLY = False

try:
    import dash
    from dash import dcc, html
    import dash_bootstrap_components as dbc
    HAS_DASH = True
except ImportError:
    HAS_DASH = False

try:
    from scipy import stats as scipy_stats
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False


# ─────────────────────────────────────────────────────────────────────────────
# EDAReport dataclass
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class EDAReport:
    summary_text: str = ""
    recommended_features: List[str] = field(default_factory=list)
    drop_suggestions: List[Dict] = field(default_factory=list)      # [{col, reason}]
    engineering_suggestions: List[str] = field(default_factory=list)
    plots: Dict[str, Any] = field(default_factory=dict)             # tool_name → go.Figure
    agent_reasoning_log: List[str] = field(default_factory=list)
    raw_tool_outputs: Dict[str, str] = field(default_factory=dict)  # tool_name → json str
    dashboard_path: Optional[str] = None


# ─────────────────────────────────────────────────────────────────────────────
# EDA Tool Functions (14 tools, each returns a JSON string + optional Figure)
# ─────────────────────────────────────────────────────────────────────────────

class EDATools:
    """
    Stateful tool container. Holds the DataFrame so tool functions can
    close over it without passing it as an argument (LangChain tool signature).
    """

    MAX_REPR = 2000   # Truncate output to stay under Groq token limits

    def __init__(self, df: pd.DataFrame, target_col: Optional[str] = None):
        self._df = df
        self._target = target_col
        self._figures: Dict[str, Any] = {}

    def _trunc(self, s: str) -> str:
        return s[:self.MAX_REPR] + "…" if len(s) > self.MAX_REPR else s

    # ── Tool 1 ─────────────────────────────────────────────────────────────

    def describe_dataframe(self, _input: str = "") -> str:
        """Return shape, dtypes, describe() and a Plotly figure of col type distribution."""
        df = self._df
        dtype_counts = df.dtypes.apply(lambda d: str(d)).value_counts().to_dict()
        result = {
            "shape": list(df.shape),
            "dtype_counts": dtype_counts,
            "describe": df.describe(include="all").round(4).to_dict(),
        }
        if HAS_PLOTLY:
            fig = px.pie(
                names=list(dtype_counts.keys()),
                values=list(dtype_counts.values()),
                title="Column Data Type Distribution",
                template="plotly_dark",
                color_discrete_sequence=px.colors.sequential.Plasma_r,
            )
            self._figures["describe_dataframe"] = fig
        return self._trunc(json.dumps(result, default=str))

    # ── Tool 2 ─────────────────────────────────────────────────────────────

    def check_missing_values(self, _input: str = "") -> str:
        """Return missing value counts and render a heatmap."""
        df = self._df
        missing = df.isnull().sum()
        pct = (missing / len(df) * 100).round(2)
        result = {col: {"count": int(missing[col]), "pct": float(pct[col])}
                  for col in df.columns if missing[col] > 0}

        if HAS_PLOTLY and result:
            miss_df = pd.DataFrame(result).T.reset_index()
            miss_df.columns = ["column", "count", "pct"]
            fig = px.bar(
                miss_df.sort_values("pct", ascending=True),
                x="pct", y="column", orientation="h",
                title="Missing Values (% per column)",
                color="pct", color_continuous_scale="Reds",
                template="plotly_dark",
            )
            self._figures["check_missing_values"] = fig
        return self._trunc(json.dumps(result))

    # ── Tool 3 ─────────────────────────────────────────────────────────────

    def check_class_balance(self, _input: str = "") -> str:
        """Check target class balance and render a bar chart."""
        if not self._target or self._target not in self._df.columns:
            return json.dumps({"error": "No target column specified"})
        counts = self._df[self._target].value_counts().to_dict()
        total  = sum(counts.values())
        ratios = {str(k): round(v / total * 100, 2) for k, v in counts.items()}
        result = {"counts": {str(k): int(v) for k, v in counts.items()}, "pct": ratios}

        if HAS_PLOTLY:
            fig = px.bar(
                x=list(ratios.keys()), y=list(ratios.values()),
                title=f"Target Class Distribution — '{self._target}'",
                labels={"x": "Class", "y": "% of samples"},
                color=list(ratios.values()),
                color_continuous_scale="Viridis",
                template="plotly_dark",
            )
            self._figures["check_class_balance"] = fig
        return self._trunc(json.dumps(result))

    # ── Tool 4 ─────────────────────────────────────────────────────────────

    def plot_distributions(self, _input: str = "") -> str:
        """Plot histograms for up to 12 numeric columns."""
        df = self._df
        num_cols = df.select_dtypes(include=np.number).columns.tolist()[:12]
        stats_out = {}
        for col in num_cols:
            s = df[col].dropna()
            stats_out[col] = {
                "mean": round(float(s.mean()), 4),
                "std":  round(float(s.std()), 4),
                "skew": round(float(s.skew()), 4),
                "kurt": round(float(s.kurtosis()), 4),
            }

        if HAS_PLOTLY and num_cols:
            n = len(num_cols)
            cols_per_row = min(3, n)
            rows = (n + cols_per_row - 1) // cols_per_row
            fig = make_subplots(rows=rows, cols=cols_per_row,
                                subplot_titles=num_cols)
            for i, col in enumerate(num_cols):
                r, c = divmod(i, cols_per_row)
                fig.add_trace(
                    go.Histogram(x=df[col].dropna(), name=col,
                                 marker_color="#6366F1", showlegend=False,
                                 nbinsx=30),
                    row=r + 1, col=c + 1,
                )
            fig.update_layout(title="Numeric Feature Distributions",
                              template="plotly_dark", height=300 * rows,
                              paper_bgcolor="#0f172a")
            self._figures["plot_distributions"] = fig
        return self._trunc(json.dumps(stats_out))

    # ── Tool 5 ─────────────────────────────────────────────────────────────

    def plot_correlation_heatmap(self, _input: str = "") -> str:
        """Compute correlation matrix for top-30 numeric columns by variance."""
        df = self._df
        num_df = df.select_dtypes(include=np.number)
        if num_df.empty:
            return json.dumps({"error": "No numeric columns"})

        # Subsample wide datasets
        if num_df.shape[1] > 30:
            top_cols = num_df.var().nlargest(30).index.tolist()
            num_df = num_df[top_cols]

        corr = num_df.corr(method="pearson").round(3)

        if HAS_PLOTLY:
            fig = px.imshow(
                corr, text_auto=".2f",
                title="Pearson Correlation Heatmap",
                color_continuous_scale="RdBu_r",
                zmin=-1, zmax=1,
                template="plotly_dark",
            )
            fig.update_layout(height=max(400, len(corr) * 30),
                              paper_bgcolor="#0f172a")
            self._figures["plot_correlation_heatmap"] = fig

        # Return top correlated pairs
        pairs = []
        cols = corr.columns.tolist()
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                v = corr.iloc[i, j]
                if abs(v) > 0.7:
                    pairs.append({"col_a": cols[i], "col_b": cols[j], "r": round(v, 3)})
        pairs.sort(key=lambda x: abs(x["r"]), reverse=True)
        return self._trunc(json.dumps({"high_correlation_pairs": pairs[:20]}))

    # ── Tool 6 ─────────────────────────────────────────────────────────────

    def detect_outliers(self, _input: str = "") -> str:
        """Detect outliers using IQR method. Returns per-column outlier counts."""
        df = self._df
        num_cols = df.select_dtypes(include=np.number).columns
        result = {}
        for col in num_cols:
            s = df[col].dropna()
            q1, q3 = s.quantile(0.25), s.quantile(0.75)
            iqr = q3 - q1
            outliers = ((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum()
            if outliers > 0:
                result[col] = {
                    "outlier_count": int(outliers),
                    "outlier_pct": round(outliers / len(s) * 100, 2),
                    "iqr_bounds": [round(float(q1 - 1.5 * iqr), 4),
                                   round(float(q3 + 1.5 * iqr), 4)],
                }

        if HAS_PLOTLY and result:
            fig = px.bar(
                x=list(result.keys()),
                y=[v["outlier_pct"] for v in result.values()],
                title="Outlier Percentage per Column (IQR method)",
                labels={"x": "Column", "y": "% Outliers"},
                color=[v["outlier_pct"] for v in result.values()],
                color_continuous_scale="YlOrRd",
                template="plotly_dark",
            )
            self._figures["detect_outliers"] = fig
        return self._trunc(json.dumps(result))

    # ── Tool 7 ─────────────────────────────────────────────────────────────

    def plot_target_relationships(self, _input: str = "") -> str:
        """Plot target vs top-5 correlated numeric features."""
        if not self._target or self._target not in self._df.columns:
            return json.dumps({"error": "No target column"})
        df = self._df
        num_cols = [c for c in df.select_dtypes(include=np.number).columns
                    if c != self._target]
        if not num_cols:
            return json.dumps({"error": "No numeric feature columns"})

        corrs = df[num_cols].corrwith(df[self._target]).abs().sort_values(ascending=False)
        top5  = corrs.head(5).index.tolist()
        result = {col: round(float(corrs[col]), 4) for col in top5}

        if HAS_PLOTLY and top5:
            fig = make_subplots(rows=1, cols=len(top5),
                                subplot_titles=[f"vs {c}" for c in top5])
            for i, col in enumerate(top5):
                sample = df[[col, self._target]].dropna().sample(
                    min(2000, len(df)), random_state=42
                )
                fig.add_trace(
                    go.Scatter(x=sample[col], y=sample[self._target],
                               mode="markers", name=col,
                               marker=dict(opacity=0.5, color="#A855F7"),
                               showlegend=False),
                    row=1, col=i + 1,
                )
            fig.update_layout(title=f"Target '{self._target}' vs Top-5 Correlated Features",
                              template="plotly_dark", height=400,
                              paper_bgcolor="#0f172a")
            self._figures["plot_target_relationships"] = fig
        return self._trunc(json.dumps(result))

    # ── Tool 8 ─────────────────────────────────────────────────────────────

    def detect_multicollinearity(self, _input: str = "") -> str:
        """Flag pairs with |r| > 0.9 as strongly multicollinear."""
        df = self._df
        num_df = df.select_dtypes(include=np.number)
        if num_df.shape[1] < 2:
            return json.dumps({"multicollinear_pairs": []})
        corr = num_df.corr().abs()
        pairs = []
        cols = corr.columns.tolist()
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                v = corr.iloc[i, j]
                if v > 0.9:
                    pairs.append({"col_a": cols[i], "col_b": cols[j], "r": round(v, 4)})
        return self._trunc(json.dumps({"multicollinear_pairs": pairs[:30]}))

    # ── Tool 9 ─────────────────────────────────────────────────────────────

    def feature_importance_quick(self, _input: str = "") -> str:
        """Quick mutual information importance estimate."""
        if not self._target or self._target not in self._df.columns:
            return json.dumps({"error": "No target column"})
        try:
            from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
            df = self._df.dropna(subset=[self._target])
            num_cols = [c for c in df.select_dtypes(include=np.number).columns
                        if c != self._target]
            if not num_cols:
                return json.dumps({"error": "No numeric feature columns"})
            X = df[num_cols].fillna(df[num_cols].median())
            y = df[self._target]
            if y.dtype.kind in ("f", "i") and y.nunique() > 20:
                mi = mutual_info_regression(X, y, random_state=42)
            else:
                mi = mutual_info_classif(X, y, random_state=42)
            scores = dict(zip(num_cols, mi.tolist()))
            scores = dict(sorted(scores.items(), key=lambda x: x[1], reverse=True)[:20])

            if HAS_PLOTLY:
                fig = px.bar(
                    x=list(scores.values()), y=list(scores.keys()),
                    orientation="h",
                    title="Quick Feature Importance (Mutual Information)",
                    template="plotly_dark",
                    color=list(scores.values()),
                    color_continuous_scale="Viridis",
                )
                self._figures["feature_importance_quick"] = fig
            return self._trunc(json.dumps(scores))
        except Exception as e:
            return json.dumps({"error": str(e)})

    # ── Tool 10 ────────────────────────────────────────────────────────────

    def data_quality_report(self, _input: str = "") -> str:
        """Comprehensive data quality: duplicates, constant cols, high-cardinality."""
        df = self._df
        n = len(df)
        dups = int(df.duplicated().sum())
        constant_cols = [c for c in df.columns if df[c].nunique() <= 1]
        high_card = [
            {"col": c, "n_unique": int(df[c].nunique())}
            for c in df.select_dtypes(include="object").columns
            if df[c].nunique() > n * 0.5
        ]
        mixed_type_cols = []
        for col in df.select_dtypes(include="object").columns:
            sample = df[col].dropna().head(100).apply(type).unique()
            if len(sample) > 1:
                mixed_type_cols.append(col)
        result = {
            "duplicate_rows": dups,
            "duplicate_pct": round(dups / n * 100, 2),
            "constant_cols": constant_cols,
            "high_cardinality_cols": high_card[:10],
            "mixed_type_cols": mixed_type_cols[:10],
        }
        return self._trunc(json.dumps(result))

    # ── Tool 11 ────────────────────────────────────────────────────────────

    def suggest_feature_engineering(self, _input: str = "") -> str:
        """Suggest feature engineering based on column types and distributions."""
        df = self._df
        suggestions = []
        num_cols = df.select_dtypes(include=np.number).columns.tolist()
        for col in num_cols:
            s = df[col].dropna()
            if s.skew() > 1.5:
                suggestions.append(f"Log-transform '{col}' (skewness={s.skew():.2f})")
        dt_cols = df.select_dtypes(include=["datetime64"]).columns
        for col in dt_cols:
            suggestions.append(
                f"Extract year/month/day/hour/dayofweek from '{col}'"
            )
        obj_cols = df.select_dtypes(include="object").columns
        for col in obj_cols:
            nu = df[col].nunique()
            if 2 <= nu <= 10:
                suggestions.append(f"One-hot encode '{col}' ({nu} categories)")
            elif nu > 10:
                suggestions.append(f"Target-encode or hash '{col}' ({nu} categories)")
        # Interaction suggestion for top correlated pair
        if len(num_cols) >= 2:
            corr = df[num_cols].corr().abs()
            for i in range(len(num_cols)):
                for j in range(i + 1, len(num_cols)):
                    v = corr.iloc[i, j]
                    if v > 0.5 and self._target:
                        suggestions.append(
                            f"Create interaction feature: "
                            f"'{num_cols[i]}' × '{num_cols[j]}' (r={v:.2f})"
                        )
                        break
                break
        return self._trunc(json.dumps({"suggestions": suggestions[:20]}))

    # ── Tool 12 ────────────────────────────────────────────────────────────

    def time_series_decompose(self, _input: str = "") -> str:
        """Detect and decompose time patterns if a datetime column exists."""
        df = self._df
        dt_cols = df.select_dtypes(include=["datetime64"]).columns.tolist()
        if not dt_cols and hasattr(df.index, "dtype"):
            if str(df.index.dtype).startswith("datetime"):
                dt_cols = ["__index__"]

        if not dt_cols:
            return json.dumps({"error": "No datetime column detected"})

        result = {"detected_datetime_col": dt_cols[0], "seasonality_hints": []}
        if self._target and self._target in df.columns:
            tc = df[self._target]
            if hasattr(tc, "autocorr"):
                lag7  = tc.autocorr(lag=7) if len(tc) > 7 else None
                lag30 = tc.autocorr(lag=30) if len(tc) > 30 else None
                result["autocorr_lag7"]  = round(lag7, 4) if lag7 else None
                result["autocorr_lag30"] = round(lag30, 4) if lag30 else None
                if lag7 and abs(lag7) > 0.3:
                    result["seasonality_hints"].append("weekly")
                if lag30 and abs(lag30) > 0.3:
                    result["seasonality_hints"].append("monthly")
        return self._trunc(json.dumps(result))

    # ── Tool 13 ────────────────────────────────────────────────────────────

    def run_pairplot(self, _input: str = "") -> str:
        """Scatter matrix of top-5 numeric columns."""
        df = self._df
        num_cols = df.select_dtypes(include=np.number).columns.tolist()
        if len(num_cols) < 2:
            return json.dumps({"error": "Need at least 2 numeric columns"})
        top5 = num_cols[:5]
        if HAS_PLOTLY:
            sample = df[top5 + ([self._target] if self._target in df.columns else [])].dropna()
            sample = sample.sample(min(2000, len(sample)), random_state=42)
            fig = px.scatter_matrix(
                sample, dimensions=top5,
                color=self._target if self._target in sample.columns else None,
                title="Pairplot — Top-5 Numeric Features",
                template="plotly_dark",
                opacity=0.5,
                color_continuous_scale="Plasma",
            )
            fig.update_traces(diagonal_visible=False, marker=dict(size=3))
            self._figures["run_pairplot"] = fig
        return json.dumps({"pairplot_columns": top5})

    # ── Tool 14 ────────────────────────────────────────────────────────────

    def plot_categorical_distributions(self, _input: str = "") -> str:
        """Bar charts for top-5 categorical columns by nunique."""
        df = self._df
        cat_cols = df.select_dtypes(include="object").columns.tolist()[:5]
        result = {}
        for col in cat_cols:
            vc = df[col].value_counts().head(15)
            result[col] = {str(k): int(v) for k, v in vc.items()}

        if HAS_PLOTLY and result:
            fig = make_subplots(rows=1, cols=len(result),
                                subplot_titles=list(result.keys()))
            for i, (col, vc) in enumerate(result.items()):
                fig.add_trace(
                    go.Bar(x=list(vc.keys()), y=list(vc.values()),
                           name=col, showlegend=False,
                           marker_color="#EC4899"),
                    row=1, col=i + 1,
                )
            fig.update_layout(title="Categorical Column Value Counts",
                              template="plotly_dark", height=400,
                              paper_bgcolor="#0f172a")
            self._figures["plot_categorical_distributions"] = fig
        return self._trunc(json.dumps(result))


# ─────────────────────────────────────────────────────────────────────────────
# EDAAgent
# ─────────────────────────────────────────────────────────────────────────────

class EDAAgent:
    """
    LangChain ReAct agent over 14 EDA tools.
    Falls back to rule-based full EDA if Groq key absent.

    Usage:
        agent = EDAAgent(
            groq_api_key="gsk_...",
            output_dir="./automl_outputs/eda"
        )
        report = agent.run(df, target_col="churn", mode="full")
    """

    _SYSTEM_PROMPT = """\
You are an expert data scientist performing exploratory data analysis.
You have access to the following tools: {tools}

Use them to thoroughly analyse the dataset and produce a structured report.
After each tool call, reason about what you found and decide what to look at next.

Available tools: {tool_names}

Dataset info: {dataset_info}

Task description: {task_description}

Think step by step. Use at least 8 tools for a 'full' EDA.
When done, write a FINAL ANSWER that summarises:
1. Key dataset characteristics
2. Data quality issues found
3. Top features recommended for modelling
4. Features to drop and why
5. Feature engineering suggestions

{agent_scratchpad}"""

    def __init__(
        self,
        groq_api_key: Optional[str] = None,
        groq_model: str = "llama3-70b-8192",
        output_dir: str = "./automl_outputs/eda",
        max_iterations: int = 14,
    ):
        self._groq_key    = groq_api_key
        self._groq_model  = groq_model
        self.output_dir   = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._max_iter    = max_iterations

    # ── Public API ────────────────────────────────────────────────────────

    def run(
        self,
        df: pd.DataFrame,
        target_col: Optional[str] = None,
        task_description: str = "",
        mode: str = "full",  # "full" | "quick" | "report_only"
    ) -> EDAReport:
        """Run the EDA agent and return an EDAReport."""
        if not HAS_GROQ or not self._groq_key:
            logger.warning(
                "[EDA] Groq API key not set — running rule-based EDA"
            )
            return self._rule_based_eda(df, target_col)

        try:
            return self._agent_eda(df, target_col, task_description, mode)
        except Exception as e:
            logger.warning(f"[EDA] Agent failed ({e}) — falling back to rule-based EDA")
            return self._rule_based_eda(df, target_col)

    # ── Agent-driven EDA ──────────────────────────────────────────────────

    def _agent_eda(
        self,
        df: pd.DataFrame,
        target_col: Optional[str],
        task_description: str,
        mode: str,
    ) -> EDAReport:
        eda_tools_instance = EDATools(df, target_col)
        lc_tools = self._build_langchain_tools(eda_tools_instance, mode)

        llm = ChatGroq(
            api_key=self._groq_key,
            model=self._groq_model,
            temperature=0.0,
            max_tokens=1024,
        )

        dataset_info = (
            f"Rows={df.shape[0]}, Cols={df.shape[1]}, "
            f"Target='{target_col or 'not specified'}', "
            f"Dtypes={df.dtypes.value_counts().to_dict()}"
        )
        prompt = PromptTemplate.from_template(self._SYSTEM_PROMPT)
        agent  = create_react_agent(llm, lc_tools, prompt)
        executor = AgentExecutor(
            agent=agent,
            tools=lc_tools,
            verbose=True,
            max_iterations=self._max_iter,
            handle_parsing_errors=True,
            return_intermediate_steps=True,
        )

        response = executor.invoke({
            "tools": "\n".join(f"{t.name}: {t.description}" for t in lc_tools),
            "tool_names": ", ".join(t.name for t in lc_tools),
            "dataset_info": dataset_info,
            "task_description": task_description or "general EDA",
            "agent_scratchpad": "",
        })

        # Build report
        report = EDAReport()
        report.plots  = dict(eda_tools_instance._figures)
        report.agent_reasoning_log = [
            f"Action: {step[0].tool}\nInput: {step[0].tool_input}\nResult: {step[1][:300]}"
            for step in response.get("intermediate_steps", [])
        ]
        report.summary_text = str(response.get("output", ""))
        report = self._enrich_report(report, eda_tools_instance)
        report.dashboard_path = self.build_dashboard(report, df, target_col)
        self._save_report(report)
        return report

    # ── Rule-based fallback ───────────────────────────────────────────────

    def _rule_based_eda(
        self,
        df: pd.DataFrame,
        target_col: Optional[str],
    ) -> EDAReport:
        """Run all 14 tools sequentially without an LLM."""
        logger.info("[EDA] Running rule-based full EDA (no LLM)")
        tools_inst = EDATools(df, target_col)
        report     = EDAReport()
        outputs    = {}

        tool_methods = [
            ("describe_dataframe",           tools_inst.describe_dataframe),
            ("check_missing_values",         tools_inst.check_missing_values),
            ("check_class_balance",          tools_inst.check_class_balance),
            ("plot_distributions",           tools_inst.plot_distributions),
            ("plot_correlation_heatmap",     tools_inst.plot_correlation_heatmap),
            ("detect_outliers",              tools_inst.detect_outliers),
            ("plot_target_relationships",    tools_inst.plot_target_relationships),
            ("detect_multicollinearity",     tools_inst.detect_multicollinearity),
            ("feature_importance_quick",     tools_inst.feature_importance_quick),
            ("data_quality_report",          tools_inst.data_quality_report),
            ("suggest_feature_engineering",  tools_inst.suggest_feature_engineering),
            ("time_series_decompose",        tools_inst.time_series_decompose),
            ("run_pairplot",                 tools_inst.run_pairplot),
            ("plot_categorical_distributions", tools_inst.plot_categorical_distributions),
        ]
        for name, fn in tool_methods:
            try:
                outputs[name] = fn()
            except Exception as e:
                outputs[name] = json.dumps({"error": str(e)})

        report.plots           = dict(tools_inst._figures)
        report.raw_tool_outputs = outputs
        report = self._enrich_report(report, tools_inst)
        report.summary_text    = self._auto_narrative(df, target_col, outputs)
        report.dashboard_path  = self.build_dashboard(report, df, target_col)
        self._save_report(report)
        return report

    # ── Report enrichment ─────────────────────────────────────────────────

    def _enrich_report(self, report: EDAReport, tools: EDATools) -> EDAReport:
        """Parse tool outputs to fill recommended_features, drop_suggestions, etc."""
        df = tools._df

        # Drop suggestions
        miss_out = report.raw_tool_outputs.get("check_missing_values", "{}")
        try:
            miss_data = json.loads(miss_out)
            for col, info in miss_data.items():
                if info.get("pct", 0) > 50:
                    report.drop_suggestions.append(
                        {"col": col, "reason": f">{info['pct']:.0f}% missing"}
                    )
        except Exception:
            pass

        # Constant cols
        quality_out = report.raw_tool_outputs.get("data_quality_report", "{}")
        try:
            q = json.loads(quality_out)
            for col in q.get("constant_cols", []):
                report.drop_suggestions.append({"col": col, "reason": "constant column"})
        except Exception:
            pass

        # Feature engineering suggestions
        eng_out = report.raw_tool_outputs.get("suggest_feature_engineering", "{}")
        try:
            report.engineering_suggestions = json.loads(eng_out).get("suggestions", [])
        except Exception:
            pass

        # Recommended features (top MI)
        mi_out = report.raw_tool_outputs.get("feature_importance_quick", "{}")
        try:
            mi_scores = json.loads(mi_out)
            if isinstance(mi_scores, dict) and "error" not in mi_scores:
                top = sorted(mi_scores.items(), key=lambda x: x[1], reverse=True)[:15]
                report.recommended_features = [k for k, v in top if v > 0]
        except Exception:
            pass

        return report

    def _auto_narrative(self, df, target_col, outputs) -> str:
        lines = [
            f"## EDA Summary (Rule-Based)\n",
            f"**Dataset:** {df.shape[0]:,} rows × {df.shape[1]} columns",
            f"**Target:** {target_col or 'not specified'}\n",
        ]
        miss = json.loads(outputs.get("check_missing_values", "{}"))
        if miss:
            lines.append(
                f"**Missing data:** {len(miss)} column(s) have missing values. "
                f"Worst: {max(miss.items(), key=lambda x: x[1].get('pct',0))[0]}"
            )
        quality = json.loads(outputs.get("data_quality_report", "{}"))
        if quality.get("duplicate_rows", 0) > 0:
            lines.append(f"**Duplicates:** {quality['duplicate_rows']:,} rows ({quality['duplicate_pct']}%)")
        if quality.get("constant_cols"):
            lines.append(f"**Constant columns to drop:** {quality['constant_cols']}")
        eng = json.loads(outputs.get("suggest_feature_engineering", "{}"))
        if eng.get("suggestions"):
            lines.append(f"\n**Feature Engineering Suggestions:**")
            for s in eng["suggestions"][:5]:
                lines.append(f"- {s}")
        return "\n".join(lines)

    # ── Plotly Dash Dashboard ─────────────────────────────────────────────

    def build_dashboard(
        self,
        report: EDAReport,
        df: pd.DataFrame,
        target_col: Optional[str],
    ) -> Optional[str]:
        """
        Build a standalone interactive Plotly Dash dashboard.
        Returns path to saved HTML file.
        """
        if not report.plots:
            return None

        # Save as static HTML if Dash not available or for portability
        out_path = self.output_dir / "eda_dashboard.html"
        try:
            self._save_plotly_html_dashboard(report, df, out_path)
            logger.info(f"[EDA] Dashboard saved → {out_path}")
            return str(out_path)
        except Exception as e:
            logger.warning(f"[EDA] Dashboard generation failed: {e}")
            return None

    def _save_plotly_html_dashboard(
        self, report: EDAReport, df: pd.DataFrame, out_path: Path
    ) -> None:
        """Combine all Plotly figures into a single self-contained HTML file."""
        import plotly.io as pio

        html_parts = [
            """<!DOCTYPE html><html lang="en"><head>
<meta charset="utf-8">
<title>EDA Dashboard — DA_workflow</title>
<script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
<style>
  body { background: #0f172a; color: #f1f5f9;
         font-family: Inter, sans-serif; margin: 0; padding: 20px; }
  h1   { background: linear-gradient(135deg,#6366F1,#A855F7,#EC4899);
         -webkit-background-clip: text; -webkit-text-fill-color: transparent;
         font-size: 2.2rem; margin-bottom: 4px; }
  h2   { color: #94a3b8; font-size: 1rem; margin-top: 0; }
  .card { background: #1e293b; border: 1px solid #334155;
          border-radius: 12px; padding: 16px; margin: 12px 0; }
  .grid { display: grid; grid-template-columns: repeat(auto-fit,minmax(480px,1fr)); gap:16px; }
  .summary { background: #1e293b; border-left: 4px solid #6366F1;
             border-radius: 8px; padding: 16px; margin: 16px 0;
             white-space: pre-wrap; }
  .badges { display: flex; flex-wrap: wrap; gap: 8px; margin: 10px 0; }
  .badge  { background: #312e81; color: #a5b4fc; border-radius: 20px;
             padding: 4px 12px; font-size: 0.8rem; }
  .badge-warn { background: #451a03; color: #fcd34d; }
</style>
</head><body>
""",
            f"<h1>EDA Dashboard</h1>",
            f"<h2>{df.shape[0]:,} rows × {df.shape[1]} columns"
            f"{' | Target: ' + target_col if (target_col := report.raw_tool_outputs.get('target','')) else ''}</h2>",
        ]

        # Summary narrative
        if report.summary_text:
            html_parts.append(
                f'<div class="summary">{report.summary_text}</div>'
            )

        # Recommended features + drop suggestions badges
        if report.recommended_features:
            badges = "".join(
                f'<span class="badge">✓ {f}</span>'
                for f in report.recommended_features[:15]
            )
            html_parts.append(f'<div><b>Recommended Features:</b><div class="badges">{badges}</div></div>')

        if report.drop_suggestions:
            badges = "".join(
                f'<span class="badge badge-warn">✗ {d["col"]} ({d["reason"]})</span>'
                for d in report.drop_suggestions[:10]
            )
            html_parts.append(f'<div><b>Drop Suggestions:</b><div class="badges">{badges}</div></div>')

        # Engineering suggestions
        if report.engineering_suggestions:
            items = "".join(f"<li>{s}</li>" for s in report.engineering_suggestions[:10])
            html_parts.append(f'<div class="card"><b>Feature Engineering Ideas:</b><ul>{items}</ul></div>')

        # All plots in a responsive grid
        html_parts.append('<div class="grid">')
        for tool_name, fig in report.plots.items():
            try:
                fig_html = pio.to_html(fig, full_html=False, include_plotlyjs=False)
                title = tool_name.replace("_", " ").title()
                html_parts.append(
                    f'<div class="card"><h3>{title}</h3>{fig_html}</div>'
                )
            except Exception:
                pass
        html_parts.append("</div>")
        html_parts.append("</body></html>")

        out_path.write_text("".join(html_parts), encoding="utf-8")

    # ── LangChain tool builder ────────────────────────────────────────────

    def _build_langchain_tools(self, eda_tools: EDATools, mode: str) -> list:
        if not HAS_LANGCHAIN:
            return []

        tool_map = {
            "describe_dataframe":           eda_tools.describe_dataframe,
            "check_missing_values":         eda_tools.check_missing_values,
            "check_class_balance":          eda_tools.check_class_balance,
            "plot_distributions":           eda_tools.plot_distributions,
            "plot_correlation_heatmap":     eda_tools.plot_correlation_heatmap,
            "detect_outliers":              eda_tools.detect_outliers,
            "plot_target_relationships":    eda_tools.plot_target_relationships,
            "detect_multicollinearity":     eda_tools.detect_multicollinearity,
            "feature_importance_quick":     eda_tools.feature_importance_quick,
            "data_quality_report":          eda_tools.data_quality_report,
            "suggest_feature_engineering":  eda_tools.suggest_feature_engineering,
            "time_series_decompose":        eda_tools.time_series_decompose,
            "run_pairplot":                 eda_tools.run_pairplot,
            "plot_categorical_distributions": eda_tools.plot_categorical_distributions,
        }

        if mode == "quick":
            active = ["describe_dataframe", "check_missing_values",
                      "plot_distributions", "feature_importance_quick",
                      "data_quality_report"]
        else:
            active = list(tool_map.keys())

        lc_tools = []
        for name in active:
            fn = tool_map[name]

            def make_tool(n, f):
                @tool(n)
                def _t(input: str = "") -> str:
                    f"""EDA tool: {n}"""
                    try:
                        return f(input)
                    except Exception as e:
                        return json.dumps({"error": str(e)})
                return _t

            lc_tools.append(make_tool(name, fn))
        return lc_tools

    # ── Save text report ──────────────────────────────────────────────────

    def _save_report(self, report: EDAReport) -> None:
        import datetime
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        out = self.output_dir / f"eda_report_{ts}.md"
        lines = [
            "# EDA Report\n",
            report.summary_text,
            "\n## Recommended Features\n",
            "\n".join(f"- {f}" for f in report.recommended_features),
            "\n## Drop Suggestions\n",
            "\n".join(f"- `{d['col']}`: {d['reason']}" for d in report.drop_suggestions),
            "\n## Feature Engineering Suggestions\n",
            "\n".join(f"- {s}" for s in report.engineering_suggestions),
        ]
        out.write_text("\n".join(lines), encoding="utf-8")
        logger.info(f"[EDA] Report saved → {out}")
