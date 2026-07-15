"""
Enterprise AutoML - Interactive Streamlit Web Application
===========================================================
Re-architected premium 8-tab platform to run end-to-end AutoML
with universal ingestion, NL task inference, execution plans,
intelligent EDA, model diagnostics, SOTA inspection, and lineage tracking.
"""

import streamlit as st
import pandas as pd
import numpy as np
import time
import logging
import traceback
import io
import os
import yaml
from pathlib import Path
from datetime import datetime

# Plotly imports
import plotly.graph_objects as go
import plotly.express as px
import plotly.figure_factory as ff
from sklearn.metrics import confusion_matrix, roc_curve

# AutoML imports
from automl_pipeline import AutoMLPipeline
from automl_core import TaskType, logger
from automl_registry import registry
from automl_lineage import LineageTracker

# ==================== PAGE CONFIG ====================
st.set_page_config(
    page_title="Enterprise AutoML Platform",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom premium dark styling
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    
    .stApp {
        background-color: #0F172A;
        color: #F1F5F9;
    }
    
    /* Headers */
    h1, h2, h3, h4, h5, h6 {
        color: #F8FAFC !important;
        font-weight: 700 !important;
    }
    
    /* Main logo/header gradient */
    .title-gradient {
        background: linear-gradient(135deg, #6366F1 0%, #A855F7 50%, #EC4899 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.8rem !important;
        font-weight: 800 !important;
        margin-bottom: 0.2rem !important;
        letter-spacing: -0.025em;
    }
    
    /* Premium Cards */
    .metric-card {
        background-color: #1E293B;
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -2px rgba(0, 0, 0, 0.1);
        transition: transform 0.2s, border-color 0.2s;
    }
    .metric-card:hover {
        transform: translateY(-2px);
        border-color: #6366F1;
    }
    .metric-label {
        font-size: 0.75rem;
        text-transform: uppercase;
        color: #94A3B8;
        font-weight: 600;
        letter-spacing: 0.05em;
        margin-bottom: 8px;
    }
    .metric-value {
        font-size: 1.5rem;
        font-weight: 700;
        color: #6366F1;
        font-family: 'JetBrains Mono', monospace;
        word-break: break-all;
    }
    .metric-sub {
        font-size: 0.75rem;
        color: #64748B;
        margin-top: 6px;
    }
    
    /* Severity Badges */
    .sev-badge {
        padding: 4px 10px;
        border-radius: 12px;
        font-size: 0.75rem;
        font-weight: 600;
        display: inline-block;
    }
    .sev-critical { background-color: #7f1d1d; color: #fca5a5; border: 1px solid #b91c1c; }
    .sev-warning { background-color: #7c2d12; color: #fdba74; border: 1px solid #c2410c; }
    .sev-info { background-color: #1e3a8a; color: #93c5fd; border: 1px solid #1d4ed8; }
    .sev-ok { background-color: #064e3b; color: #6ee7b7; border: 1px solid #047857; }
    
    /* Console Log Box */
    .console-box {
        background-color: #020617;
        border: 1px solid #1E293B;
        border-radius: 8px;
        padding: 16px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.85rem;
        color: #38BDF8;
        max-height: 350px;
        overflow-y: auto;
    }
</style>
""", unsafe_allow_html=True)


# ==================== LOG CAPTURING ====================
class StreamlitLogHandler(logging.Handler):
    """Custom logging handler to push log entries into a Streamlit text container."""
    def __init__(self, placeholder):
        super().__init__()
        self.placeholder = placeholder
        self.log_buffer = []

    def emit(self, record):
        try:
            msg = self.format(record)
            self.log_buffer.append(msg)
            display_text = "\n".join(self.log_buffer[-60:])
            self.placeholder.code(display_text, language="bash")
        except Exception:
            self.handleError(record)


# ==================== SESSION STATE INIT ====================
if 'result' not in st.session_state:
    st.session_state.result = None
if 'df' not in st.session_state:
    st.session_state.df = None
if 'file_path' not in st.session_state:
    st.session_state.file_path = None


# ==================== MAIN HEADER ====================
st.markdown('<p class="title-gradient">Enterprise AutoML Platform</p>', unsafe_allow_html=True)
st.markdown('<p style="color: #94A3B8; font-size: 1.1rem; margin-top: -10px;">End-to-End Deep Learning, Ingestion, Lineage, & Diagnostics</p>', unsafe_allow_html=True)
st.markdown("---")


# ==================== SIDEBAR CONFIGURATION ====================
with st.sidebar:
    st.image("https://img.icons8.com/nolan/128/artificial-intelligence.png", width=70)
    st.header("⚙️ Configuration")
    
    # 1. Dataset Selection
    dataset_source = st.radio("Dataset Source", ["Upload File", "Use California Housing (Pre-loaded)"])
    uploaded_file = None
    df = None
    file_path = None
    
    # Ensure temporary upload directory exists
    tmp_upload_dir = Path("./automl_outputs/tmp_upload")
    tmp_upload_dir.mkdir(parents=True, exist_ok=True)

    if dataset_source == "Upload File":
        uploaded_file = st.file_uploader(
            "Upload Dataset (20+ formats)",
            type=["csv", "tsv", "xlsx", "xls", "parquet", "json", "jsonl", "feather", "h5", "db", "sqlite", "sas7bdat", "dta", "arff", "orc", "avro"]
        )
        if uploaded_file is not None:
            # Write to temporary file
            file_path = tmp_upload_dir / uploaded_file.name
            with open(file_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            
            # Load preview
            from automl_ingestion import DataIngestionEngine
            ingestor = DataIngestionEngine()
            df = ingestor.load(file_path, nrows=500) # preview head
            st.session_state.df = df
            st.session_state.file_path = str(file_path)
            st.success(f"Uploaded: {uploaded_file.name}")
    else:
        housing_path = Path("housing.csv")
        if housing_path.exists():
            df = pd.read_csv(housing_path)
            st.session_state.df = df
            st.session_state.file_path = str(housing_path)
            st.success("Loaded California Housing Dataset")
        else:
            st.error("housing.csv not found in workspace.")
            
    # Config parameters if dataset is loaded
    if st.session_state.df is not None:
        df = st.session_state.df
        file_path = st.session_state.file_path
        
        task_description = st.text_area(
            "🎯 Task Description (Natural Language)",
            placeholder="e.g. 'predict which customers will churn next month' or 'predict median house value'",
            value=""
        )
        
        target_cols = [None] + df.columns.tolist()
        target_col = st.selectbox(
            "Select Target Column (None for unsupervised)",
            target_cols,
            index=target_cols.index("median_house_value") if "median_house_value" in target_cols else 0
        )
        
        task_options = {
            "Auto-infer Task Type": None,
            "Regression": "regression",
            "Binary Classification": "binary_classification",
            "Multiclass Classification": "multiclass_classification",
            "Clustering": "clustering",
            "Dimensionality Reduction": "dimensionality_reduction",
            "Time-Series Forecasting": "time_series",
            "NLP Classification": "nlp_classification"
        }
        task_label = st.selectbox("Task Type Override", list(task_options.keys()))
        task_type = task_options[task_label]
        
        st.markdown("### 🏎️ Pipeline Settings")
        budget = st.selectbox("Time Budget", ["fast", "normal", "exhaustive"], index=1)
        hpo_method = st.selectbox("HPO Method", ["optuna", "random", "grid"], index=0)
        hpo_trials = st.slider("HPO Trials", min_value=2, max_value=50, value=15)
        
        st.markdown("### 🔬 EDA Settings")
        run_eda = st.checkbox("Run EDA Agent", value=True)
        eda_mode = st.selectbox("EDA Mode", ["full", "quick"], index=0)
        
        st.markdown("### 💾 Export Options")
        export_formats = st.multiselect("Export Formats", ["joblib", "onnx"], default=["joblib", "onnx"])
        
        groq_api_key = st.text_input("Groq API Key (Optional)", type="password", value=os.environ.get("GROQ_API_KEY", ""))
        
        st.markdown("---")
        run_btn = st.button("🚀 Run AutoML Pipeline", use_container_width=True)
    else:
        st.info("👈 Upload or select a dataset to configure the pipeline.")
        run_btn = False


# ==================== MAIN CONTENT AREA (8 TABS) ====================
if st.session_state.df is not None:
    # 8-Tab Re-architecture
    tab_preview, tab_plan, tab_eda, tab_train, tab_diagnostics, tab_features, tab_lineage, tab_export = st.tabs([
        "📂 Data Preview",
        "🗺️ Execution Plan",
        "🔬 EDA Intelligence",
        "🧠 AutoML Training",
        "📈 Model Diagnostics",
        "🧬 Features & Inspection",
        "🗂️ Data Lineage",
        "💾 Export & Deploy"
    ])
    
    # ─── TAB 1: DATA PREVIEW ──────────────────────────────────────────────────
    with tab_preview:
        st.subheader("Dataset Profiling Preview")
        col_shape1, col_shape2, col_shape3 = st.columns(3)
        with col_shape1:
            st.metric("Estimated Rows", f"{df.shape[0]:,}")
        with col_shape2:
            st.metric("Columns", f"{df.shape[1]}")
        with col_shape3:
            missing_cells = df.isnull().sum().sum()
            total_cells = df.size
            st.metric("Missing Cells", f"{missing_cells:,} ({ (missing_cells / total_cells * 100):.2f}%)")
            
        st.markdown("### 📂 Data Sample (Top 5 rows)")
        st.dataframe(df.head(5), use_container_width=True)
        
        st.markdown("### 📊 Column Type Breakdown")
        dtype_counts = df.dtypes.apply(lambda d: str(d)).value_counts().to_dict()
        fig_pie = px.pie(
            names=list(dtype_counts.keys()),
            values=list(dtype_counts.values()),
            title="Column Dtypes",
            template="plotly_dark",
            color_discrete_sequence=px.colors.sequential.Plasma_r
        )
        st.plotly_chart(fig_pie, use_container_width=True)
        
        st.markdown("### 📈 Numerical Feature Descriptives")
        st.dataframe(df.describe().T, use_container_width=True)
        
    # ─── TAB 2: EXECUTION PLAN ────────────────────────────────────────────────
    with tab_plan:
        st.subheader("AutoML Execution Plan")
        if st.session_state.result is not None:
            res = st.session_state.result
            plan_md = res.get("output_paths", {}).get("plan_md")
            if plan_md and Path(plan_md).exists():
                st.markdown(Path(plan_md).read_text())
            else:
                st.info("Plan file not found.")
        elif st.session_state.df is not None:
            # Generate preview of the plan dynamically based on sidebar configuration
            df_preview = st.session_state.df
            target_col_val = target_col
            task_type_val = task_type
            
            # Infer task type if Auto-infer selected
            if task_type_val is None:
                target_series = df_preview[target_col_val].dropna() if target_col_val and target_col_val in df_preview.columns else df_preview.iloc[:, -1].dropna()
                n_unique = target_series.nunique()
                is_numeric = np.issubdtype(target_series.dtype, np.number)
                if not is_numeric or n_unique <= 10:
                    inferred_task = "binary_classification" if n_unique == 2 else "multiclass_classification"
                else:
                    inferred_task = "regression"
            else:
                inferred_task = task_type_val
                
            st.markdown(f"""
            ### 🗺️ Dynamic Plan Preview
            Based on your configured sidebar settings, here is the execution plan draft:
            
            - **Input Source:** `{uploaded_file.name if uploaded_file else 'California Housing'}`
            - **Target Column:** `{target_col_val or '(None - Unsupervised)'}`
            - **Inferred/Target Task:** `{inferred_task.upper()}`
            - **Resource Budget:** `{budget.upper()}`
            - **HPO Config:** `{hpo_method.upper()} with {hpo_trials} trials`
            - **Lineage Observability:** `ENABLED (automatic tracking & diffing)`
            - **EDA Intelligence Agent:** `{'ENABLED' if run_eda else 'DISABLED'} (mode: {eda_mode})`
            - **Expected Outputs:** `Joblib model, SOTA diagnostic reports, Mermaid lineage chart`
            
            > [!TIP]
            > Review the sidebar settings on the left. Once satisfied, click **Run AutoML Pipeline** in the sidebar to start execution.
            """)
        else:
            st.info("Please upload a file or select a dataset in the sidebar to view the execution plan.")

    # ─── TAB 3: EDA INTELLIGENCE ──────────────────────────────────────────────
    with tab_eda:
        st.subheader("Intelligent EDA Report")
        if st.session_state.result is not None:
            res = st.session_state.result
            eda_report = res.get("eda_report")
            
            if eda_report is not None:
                st.success("EDA Analysis completed successfully!")
                
                # Show summary
                if eda_report.summary_text:
                    st.markdown("### 📝 Executive Summary")
                    st.markdown(eda_report.summary_text)
                    
                col_eda_left, col_eda_right = st.columns(2)
                
                with col_eda_left:
                    # Show recommended features
                    if eda_report.recommended_features:
                        st.markdown("#### 🎯 Recommended Features for Modelling")
                        for f in eda_report.recommended_features:
                            st.markdown(f"- `{f}`")
                            
                    # Show drops
                    if eda_report.drop_suggestions:
                        st.markdown("#### 🗑️ Columns Suggested to Drop")
                        df_drops = pd.DataFrame(eda_report.drop_suggestions)
                        st.dataframe(df_drops, use_container_width=True)
                        
                with col_eda_right:
                    # Show engineering suggestions
                    if eda_report.engineering_suggestions:
                        st.markdown("#### 🛠️ Feature Engineering Recommendations")
                        for s in eda_report.engineering_suggestions:
                            st.markdown(f"- {s}")
                            
                # Show native Plotly charts
                if eda_report.plots:
                    st.markdown("---")
                    st.markdown("### 📊 Interactive EDA Visualizations")
                    for plot_name, fig in eda_report.plots.items():
                        title = plot_name.replace("_", " ").title()
                        st.markdown(f"##### {title}")
                        st.plotly_chart(fig, use_container_width=True)
            else:
                # Fallback to HTML dashboard file
                eda_dashboard_path = res.get("output_paths", {}).get("eda_dashboard")
                if eda_dashboard_path and Path(eda_dashboard_path).exists():
                    st.success("EDA Analysis completed (HTML fallback)!")
                    st.markdown("### 📊 Interactive Dashboard")
                    with open(eda_dashboard_path, "r", encoding="utf-8") as f:
                        html_content = f.read()
                    st.components.v1.html(html_content, height=800, scrolling=True)
                else:
                    st.info("No EDA report available for this run.")
        else:
            st.info("Run the AutoML pipeline to trigger EDA Agent analysis.")

    # ─── TAB 4: AUTOML TRAINING ───────────────────────────────────────────────
    with tab_train:
        # Trigger run
        if run_btn:
            st.session_state.result = None
            
            # Setup log box
            st.subheader("⏳ Live Execution Log Console")
            log_placeholder = st.empty()
            
            # Setup stream handler
            streamlit_handler = StreamlitLogHandler(log_placeholder)
            streamlit_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s', datefmt='%Y-%m-%d %H:%M:%S'))
            
            main_logger = logging.getLogger('AutoML')
            main_logger.addHandler(streamlit_handler)
            
            with st.spinner("Executing Unified LangGraph Workflow Pipeline..."):
                try:
                    pipeline = AutoMLPipeline(
                        budget=budget,
                        hpo_method=hpo_method,
                        hpo_trials=hpo_trials,
                        open_dashboard=False
                    )
                    
                    start_time = time.time()
                    result = pipeline.run_file(
                        file_path=st.session_state.file_path,
                        task_description=task_description,
                        target_col=target_col,
                        task_type=task_type,
                        run_eda=run_eda,
                        eda_mode=eda_mode,
                        interactive=False, # auto-proceed in UI
                        export_formats=export_formats,
                        groq_api_key=groq_api_key
                    )
                    end_time = time.time()
                    
                    st.success(f"🎉 Pipeline Run Completed in { (end_time - start_time):.2f} seconds!")
                    st.session_state.result = result
                except Exception as e:
                    st.error("Pipeline failed with exception!")
                    st.exception(e)
                    main_logger.error(f"Pipeline crash: {str(e)}\n{traceback.format_exc()}")
                finally:
                    main_logger.removeHandler(streamlit_handler)
                    
        # Outcome Summary
        if st.session_state.result is not None:
            res = st.session_state.result
            task_str = str(res.get('task_type')).replace('TaskType.', '').upper()
            
            st.markdown("### 🏆 Best Model Metrics Summary")
            col_res1, col_res2, col_res3, col_res4 = st.columns(4)
            with col_res1:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">Best Model</div>
                    <div class="metric-value">{res.get('model_name', 'N/A')}</div>
                    <div class="metric-sub">{task_str}</div>
                </div>
                """, unsafe_allow_html=True)
            with col_res2:
                main_metric_name = "Score"
                main_metric_val = 0.0
                if "REGRESSION" in task_str:
                    main_metric_name = "R² Score"
                    main_metric_val = res.get('metrics', {}).get('r2', 0.0)
                elif "CLASSIFICATION" in task_str:
                    main_metric_name = "Accuracy"
                    main_metric_val = res.get('metrics', {}).get('accuracy', 0.0)
                elif "CLUSTERING" in task_str:
                    main_metric_name = "Silhouette"
                    main_metric_val = res.get('metrics', {}).get('silhouette_score', 0.0)
                    
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">{main_metric_name}</div>
                    <div class="metric-value">{main_metric_val:.4f}</div>
                    <div class="metric-sub">Test Evaluation Metric</div>
                </div>
                """, unsafe_allow_html=True)
            with col_res3:
                training_time_val = res.get('training_time', 0.0) or 0.0
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">Training Duration</div>
                    <div class="metric-value">{training_time_val:.2f}s</div>
                    <div class="metric-sub">Total HPO + fitting overhead</div>
                </div>
                """, unsafe_allow_html=True)
            with col_res4:
                features_count = len(res.get('feature_cols', []))
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">Selected Features</div>
                    <div class="metric-value">{features_count}</div>
                    <div class="metric-sub">Total columns processed</div>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.info("No training runs recorded in this session.")

    # ─── TAB 5: MODEL DIAGNOSTICS ─────────────────────────────────────────────
    with tab_diagnostics:
        st.subheader("Model Diagnostic Curves & Metrics")
        if st.session_state.result is not None:
            res = st.session_state.result
            
            col_diag_left, col_diag_right = st.columns(2)
            
            # Leaderboard (ML tasks only)
            leaderboard = res.get('results', {}).get('leaderboard', [])
            if leaderboard:
                with col_diag_left:
                    st.markdown("#### Model Leaderboard (Sorted by CV)")
                    df_lb = pd.DataFrame(leaderboard)
                    st.dataframe(df_lb, use_container_width=True)
                    
                    fig_lb = px.bar(
                        df_lb, x="model", y="cv_mean",
                        title="CV Performance Comparison",
                        color="cv_mean", template="plotly_dark"
                    )
                    st.plotly_chart(fig_lb, use_container_width=True)
            
            # HPO Convergence
            hpo_data = res.get('results', {}).get('hpo', {})
            hpo_history = hpo_data.get('history', [])
            if hpo_history:
                with col_diag_right:
                    st.markdown("#### HPO Trials History")
                    df_hpo = pd.DataFrame(hpo_history)
                    score_col = 'score' if 'score' in df_hpo.columns else 'mean_score' if 'mean_score' in df_hpo.columns else None
                    if score_col:
                        fig_hpo = px.scatter(
                            df_hpo, x="trial", y=score_col,
                            title="HPO Parameter Search Convergence",
                            template="plotly_dark"
                        )
                        st.plotly_chart(fig_hpo, use_container_width=True)
                        
            # Dynamic diagnostic charts based on predictions
            task_str = str(res.get('task_type')).replace('TaskType.', '').upper()
            X_test = res.get('X_test')
            y_test = res.get('y_test')
            model = res.get('model')
            
            if X_test is not None and y_test is not None and model is not None:
                # Load values from npy if needed
                from automl_orchestrator import AutoMLOrchestrator
                orch = AutoMLOrchestrator()
                X_test_loaded = orch._load_data_split(X_test)
                y_test_loaded = orch._load_data_split(y_test)
                
                try:
                    y_pred = model.predict(X_test_loaded)
                    st.markdown("---")
                    st.markdown("### 📊 Test Set Predictions Visuals")
                    
                    col_chart1, col_chart2 = st.columns(2)
                    if "REGRESSION" in task_str:
                        with col_chart1:
                            fig_scat = go.Figure()
                            fig_scat.add_trace(go.Scatter(x=y_test_loaded, y=y_pred, mode="markers", marker=dict(opacity=0.6)))
                            lims = [min(y_test_loaded.min(), y_pred.min()), max(y_test_loaded.max(), y_pred.max())]
                            fig_scat.add_trace(go.Scatter(x=lims, y=lims, mode="lines", line=dict(dash="dash", color="red")))
                            fig_scat.update_layout(title="Actual vs Predicted Plot", template="plotly_dark")
                            st.plotly_chart(fig_scat, use_container_width=True)
                        with col_chart2:
                            residuals = y_test_loaded - y_pred
                            fig_res = px.histogram(x=residuals, nbins=30, title="Residual Errors Distribution", template="plotly_dark")
                            st.plotly_chart(fig_res, use_container_width=True)
                    elif "CLASSIFICATION" in task_str:
                        with col_chart1:
                            cm = confusion_matrix(y_test_loaded, y_pred)
                            fig_cm = ff.create_annotated_heatmap(z=cm, colorscale="Blues")
                            fig_cm.update_layout(title="Confusion Matrix", template="plotly_dark")
                            st.plotly_chart(fig_cm, use_container_width=True)
                        with col_chart2:
                            if hasattr(model, "predict_proba"):
                                probas = model.predict_proba(X_test_loaded)
                                if probas.shape[1] == 2:
                                    fpr, tpr, _ = roc_curve(y_test_loaded, probas[:, 1])
                                    fig_roc = px.line(x=fpr, y=tpr, title="ROC Curve", template="plotly_dark")
                                    st.plotly_chart(fig_roc, use_container_width=True)
                except Exception as e:
                    st.warning(f"Failed to generate prediction plots: {e}")
        else:
            st.info("Run the AutoML pipeline to explore diagnostics charts.")

    # ─── TAB 6: FEATURES & INSPECTION ─────────────────────────────────────────
    with tab_features:
        st.subheader("Feature Importance & SOTA Diagnostic Checks")
        if st.session_state.result is not None:
            res = st.session_state.result
            
            col_fi, col_insp = st.columns(2)
            
            with col_fi:
                st.markdown("#### Feature Importances")
                model = res.get('model')
                feature_names = res.get('feature_cols', [])
                importances = None
                if model is not None:
                    if hasattr(model, 'feature_importances_'):
                        importances = model.feature_importances_
                    elif hasattr(model, 'coef_'):
                        coef = model.coef_
                        importances = np.abs(coef).mean(axis=0) if coef.ndim > 1 else np.abs(coef)
                
                if importances is not None and len(importances) == len(feature_names):
                    df_imp = pd.DataFrame({'feature': feature_names, 'importance': importances}).sort_values(by='importance', ascending=True)
                    fig_imp = px.bar(df_imp, y='feature', x='importance', orientation='h', title='Feature Contribution', template="plotly_dark")
                    st.plotly_chart(fig_imp, use_container_width=True)
                else:
                    st.info("Feature importance not supported for this model class.")
                    
            with col_insp:
                st.markdown("#### SOTA Inspector Findings")
                report = res.get("inspection_report")
                if report:
                    overall_sev = report.get("overall_severity", "ok").upper()
                    st.markdown(f"Overall Severity Status: **{overall_sev}**")
                    
                    # Roadmap list
                    roadmap = report.get("improvement_roadmap", [])
                    if roadmap:
                        st.markdown("##### Improvement Recommendations:")
                        for idx, step in enumerate(roadmap, 1):
                            st.info(f"{idx}. {step}")
                            
                    # Detailed Findings list
                    findings = report.get("findings", [])
                    if findings:
                        st.markdown("##### Detailed Findings Table:")
                        for f in findings:
                            sev = f.get("severity", "ok")
                            sev_class = f"sev-{sev}"
                            st.markdown(f"""
                            <div style='background-color:#1e293b; padding:10px; border-radius:8px; margin-bottom:8px; border-left: 4px solid { '#ef4444' if sev=='critical' else '#f97316' if sev=='warning' else '#3b82f6' if sev=='info' else '#10b981' }'>
                                <span class="sev-badge {sev_class}">{sev.upper()}</span> 
                                <b>{f.get('check_name')}</b>: {f.get('headline')}
                                <br><small style='color:#94a3b8'>{f.get('detail')}</small>
                            </div>
                            """, unsafe_allow_html=True)
                else:
                    st.info("No inspection report generated.")
        else:
            st.info("Run the AutoML pipeline to inspect metrics.")

    # ─── TAB 7: DATA LINEAGE ──────────────────────────────────────────────────
    with tab_lineage:
        st.subheader("Observability Data Lineage Flowchart")
        if st.session_state.result is not None:
            res = st.session_state.result
            lineage_paths = res.get("lineage_paths", {})
            
            # Interactive Plotly Flowchart
            plotly_lineage_html = lineage_paths.get("plotly")
            if plotly_lineage_html and Path(plotly_lineage_html).exists():
                st.markdown("#### Interactive Plotly Flow")
                with open(plotly_lineage_html, "r", encoding="utf-8") as f:
                    html_content = f.read()
                st.components.v1.html(html_content, height=800, scrolling=True)
                
            # Mermaid static graph
            mermaid_path = lineage_paths.get("mermaid")
            if mermaid_path and Path(mermaid_path).exists():
                st.markdown("#### Pipeline Flowchart (Mermaid)")
                mmd_text = Path(mermaid_path).read_text(encoding="utf-8")
                st.components.v1.html(f"""
                <script src="https://cdn.jsdelivr.net/npm/mermaid/dist/mermaid.min.js"></script>
                <script>mermaid.initialize({{startOnLoad:true, theme:'dark'}});</script>
                <div class="mermaid" style="background:#0f172a; padding:20px; border-radius:8px;">{mmd_text}</div>
                """, height=500, scrolling=True)
                
            # Lineage Markdown Report
            report_md_path = lineage_paths.get("report")
            if report_md_path and Path(report_md_path).exists():
                st.markdown("---")
                st.markdown("#### Lineage Execution Log Summary")
                st.markdown(Path(report_md_path).read_text(encoding="utf-8"))
        else:
            st.info("Lineage tracking flowchart will be generated on execution.")

    # ─── TAB 8: EXPORT & DEPLOY ───────────────────────────────────────────────
    with tab_export:
        st.subheader("Download Artifacts & Model Card")
        if st.session_state.result is not None:
            res = st.session_state.result
            export_paths = res.get("export_paths", {})
            output_paths = res.get("output_paths", {})
            lineage_paths = res.get("lineage_paths", {})
            
            # Show Model Card
            st.markdown("### 📄 Model Card")
            st.markdown(f"""
            - **Model Identifier:** `{res.get('model_name')}`
            - **Task Classification:** `{task_str}`
            - **Ingestion File:** `{file_path}`
            - **Date Trained:** `{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}`
            - **Total Features:** `{len(res.get('feature_cols', []))}`
            """)
            
            # Models Download
            st.markdown("### 💾 Model Files")
            col_dl1, col_dl2 = st.columns(2)
            
            joblib_path = export_paths.get("joblib")
            if joblib_path and Path(joblib_path).exists():
                with open(joblib_path, "rb") as f:
                    st.download_button(
                        label="📥 Download joblib Model Bundle (.joblib)",
                        data=f,
                        file_name=Path(joblib_path).name,
                        mime="application/octet-stream",
                        use_container_width=True
                    )
            else:
                st.error("joblib export failed or was skipped.")
                
            onnx_path = export_paths.get("onnx")
            if onnx_path and Path(onnx_path).exists():
                with open(onnx_path, "rb") as f:
                    st.download_button(
                        label="📥 Download ONNX Model (.onnx)",
                        data=f,
                        file_name=Path(onnx_path).name,
                        mime="application/octet-stream",
                        use_container_width=True
                    )
            else:
                st.info("ONNX model file not available for download. Ensure ONNX modules are installed.")
                
            # Report Files Download
            st.markdown("### 📋 Executive Reports")
            col_rep1, col_rep2, col_rep3 = st.columns(3)
            
            plan_md = output_paths.get("plan_md")
            if plan_md and Path(plan_md).exists():
                with open(plan_md, "rb") as f:
                    st.download_button("📋 Download Execution Plan (.md)", data=f, file_name="plan.md", use_container_width=True)
                    
            insp_report = output_paths.get("markdown")
            if insp_report and Path(insp_report).exists():
                with open(insp_report, "rb") as f:
                    st.download_button("🔬 Download SOTA Report (.md)", data=f, file_name="inspection_report.md", use_container_width=True)
                    
            lineage_rep = lineage_paths.get("report")
            if lineage_rep and Path(lineage_rep).exists():
                with open(lineage_rep, "rb") as f:
                    st.download_button("🗂️ Download Lineage Report (.md)", data=f, file_name="lineage_report.md", use_container_width=True)
        else:
            st.info("Exports will be enabled after model training.")
else:
    st.info("👈 Please load a dataset in the sidebar configuration to begin.")
