"""
Enterprise AutoML - Interactive Streamlit Web Application
Provides comprehensive UI for uploading datasets, configuring tasks, monitoring runs with live logs,
and exploring rich model leaderboards, HPO convergence curves, and diagnostic plots.
"""

import streamlit as st
import pandas as pd
import numpy as np
import time
import logging
import traceback
import io
import os
import pickle
from pathlib import Path
from datetime import datetime

# Plotly imports
import plotly.graph_objects as go
import plotly.express as px
import plotly.figure_factory as ff
from sklearn.metrics import roc_curve, auc, confusion_matrix

# AutoML imports
from automl_pipeline import AutoMLPipeline
from automl_core import TaskType, logger
from automl_registry import registry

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
    /* Fonts and global bg */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    
    .stApp {
        background-color: #0F172A;
        color: #F1F5F9;
    }
    
    /* Headers */
    h1, h2, h3 {
        color: #F8FAFC !important;
        font-weight: 700 !important;
    }
    
    /* Main logo/header gradient */
    .title-gradient {
        background: linear-gradient(135deg, #6366F1 0%, #A855F7 50%, #EC4899 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 3rem !important;
        font-weight: 800 !important;
        margin-bottom: 0.5rem !important;
        letter-spacing: -0.025em;
    }
    
    /* Cards */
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
        font-size: 1.75rem;
        font-weight: 700;
        color: #6366F1;
        font-family: 'JetBrains Mono', monospace;
    }
    .metric-sub {
        font-size: 0.75rem;
        color: #64748B;
        margin-top: 6px;
    }
    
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
    
    /* Status Badge styling */
    .status-badge {
        padding: 6px 12px;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 600;
        display: inline-block;
    }
    .badge-regression { background-color: #1E1B4B; color: #A5B4FC; border: 1px solid #3730A3; }
    .badge-classification { background-color: #064E3B; color: #6EE7B7; border: 1px solid #047857; }
    .badge-clustering { background-color: #451A03; color: #FCD34D; border: 1px solid #78350F; }
    .badge-dr { background-color: #311042; color: #F472B6; border: 1px solid #701A75; }
    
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
            # Render the last 50 log messages in a scrolling box
            display_text = "\n".join(self.log_buffer[-50:])
            self.placeholder.code(display_text, language="bash")
        except Exception:
            self.handleError(record)


# ==================== SESSION STATE INIT ====================
if 'result' not in st.session_state:
    st.session_state.result = None
if 'df' not in st.session_state:
    st.session_state.df = None


# ==================== MAIN HEADER ====================
st.markdown('<p class="title-gradient">Enterprise AutoML Platform</p>', unsafe_allow_html=True)
st.markdown('<p style="color: #94A3B8; font-size: 1.1rem; margin-top: -10px;">Polish, Train, and Evaluate Models in Real-Time</p>', unsafe_allow_html=True)
st.markdown("---")


# ==================== SIDEBAR CONFIGURATION ====================
with st.sidebar:
    st.image("https://img.icons8.com/nolan/128/artificial-intelligence.png", width=70)
    st.header("⚙️ Configuration")
    
    # 1. Dataset Selection
    dataset_source = st.radio("Dataset Source", ["Upload CSV", "Use California Housing (Pre-loaded)"])
    uploaded_file = None
    df = None
    
    if dataset_source == "Upload CSV":
        uploaded_file = st.file_uploader("Upload CSV Dataset", type=["csv"])
        if uploaded_file is not None:
            df = pd.read_csv(uploaded_file)
            st.session_state.df = df
            st.success(f"Loaded: {uploaded_file.name}")
    else:
        # Pre-loaded California Housing
        housing_path = Path("housing.csv")
        if housing_path.exists():
            df = pd.read_csv(housing_path)
            st.session_state.df = df
            st.success("Loaded California Housing Dataset")
        else:
            st.error("housing.csv not found in workspace.")
            
    # If dataset is loaded, allow configuration
    if df is not None:
        target_cols = [None] + df.columns.tolist()
        target_col = st.selectbox("Select Target Column (None for unsupervised)", target_cols, index=target_cols.index("median_house_value") if "median_house_value" in target_cols else 0)
        
        # Select task type
        task_options = {
            "Auto-infer Task Type": None,
            "Regression": TaskType.REGRESSION,
            "Binary Classification": TaskType.BINARY_CLASSIFICATION,
            "Multiclass Classification": TaskType.MULTICLASS_CLASSIFICATION,
            "Clustering": TaskType.CLUSTERING,
            "Dimensionality Reduction": TaskType.DIMENSIONALITY_REDUCTION
        }
        task_label = st.selectbox("Task Type", list(task_options.keys()))
        task_type = task_options[task_label]
        
        st.markdown("### 🏎️ Pipeline Tunings")
        budget = st.selectbox("Time Budget", ["fast", "normal", "exhaustive"], index=1)
        hpo_method = st.selectbox("HPO Method", ["optuna", "random", "grid"], index=0)
        hpo_trials = st.slider("HPO Trials", min_value=2, max_value=50, value=10)
        
        # Advanced configurations
        st.markdown("### 🛠️ Advanced Options")
        include_hpo = st.checkbox("Include Hyperparameter Optimization", value=True)
        include_benchmark = st.checkbox("Include Leaderboard Benchmark", value=True)
        
        st.markdown("---")
        run_btn = st.button("🚀 Run AutoML Pipeline", use_container_width=True)
    else:
        st.info("Upload or select a dataset to configure the pipeline.")
        run_btn = False


# ==================== MAIN CONTENT AREA ====================
if df is not None:
    # Top level tabs: Data Preview & Model Training
    tab_data, tab_train = st.tabs(["📊 Dataset Explorer", "🧠 AutoML Workspace"])
    
    # ─── DATA PREVIEW TAB ──────────────────────────────────────────────────
    with tab_data:
        st.subheader("Dataset Profiling")
        col_shape1, col_shape2, col_shape3 = st.columns(3)
        with col_shape1:
            st.metric("Rows", f"{df.shape[0]:,}")
        with col_shape2:
            st.metric("Columns", f"{df.shape[1]}")
        with col_shape3:
            missing_cells = df.isnull().sum().sum()
            total_cells = df.size
            st.metric("Missing Values", f"{missing_cells:,} ({ (missing_cells / total_cells * 100):.2f}%)")
            
        st.markdown("### 📂 Data Sample (Top 5 rows)")
        st.dataframe(df.head(5), use_container_width=True)
        
        st.markdown("### 📈 Numerical Features Statistics")
        st.dataframe(df.describe().T, use_container_width=True)
        
    # ─── AUTOML WORKSPACE TAB ──────────────────────────────────────────────
    with tab_train:
        # Action triggered
        if run_btn:
            st.session_state.result = None
            
            # Setup log placeholder
            st.subheader("⏳ Execution Console Log")
            log_placeholder = st.empty()
            
            # Setup logger handler
            streamlit_handler = StreamlitLogHandler(log_placeholder)
            streamlit_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s', datefmt='%Y-%m-%d %H:%M:%S'))
            
            # Add to the global AutoML logger
            main_logger = logging.getLogger('AutoML')
            main_logger.addHandler(streamlit_handler)
            
            # Run AutoML Pipeline
            with st.spinner("Orchestrating AutoML Graph Pipeline..."):
                try:
                    pipeline = AutoMLPipeline(
                        budget=budget,
                        hpo_method=hpo_method,
                        hpo_trials=hpo_trials,
                        open_dashboard=False
                    )
                    
                    # Convert Streamlit inputs to dict and run
                    start_time = time.time()
                    result = pipeline.run_dataframe(
                        df,
                        target_col=target_col,
                        task_type=task_type,
                        include_hpo=include_hpo,
                        include_benchmark=include_benchmark
                    )
                    end_time = time.time()
                    
                    st.success(f"🎉 Pipeline Execution Complete in { (end_time - start_time):.2f} seconds!")
                    st.session_state.result = result
                    
                except Exception as e:
                    st.error("Pipeline failed with an error!")
                    st.exception(e)
                    main_logger.error(f"Pipeline error: {str(e)}\n{traceback.format_exc()}")
                finally:
                    # Cleanup logging handler
                    main_logger.removeHandler(streamlit_handler)
                    
        # Render Results if available in Session State
        if st.session_state.result is not None:
            res = st.session_state.result
            
            # Clean task string for badges
            task_str = str(res.get('task_type')).replace('TaskType.', '').upper()
            
            # Visual Layout of the summary
            st.markdown("### 🏆 Training Outcome Summary")
            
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
                # Get main performance metric based on task type
                main_metric_name = "Score"
                main_metric_val = 0.0
                if task_str in ["REGRESSION"]:
                    main_metric_name = "R² Score"
                    main_metric_val = res.get('metrics', {}).get('r2', 0.0)
                elif task_str in ["BINARY_CLASSIFICATION", "MULTICLASS_CLASSIFICATION"]:
                    main_metric_name = "Accuracy"
                    main_metric_val = res.get('metrics', {}).get('accuracy', 0.0)
                elif task_str in ["CLUSTERING"]:
                    main_metric_name = "Silhouette Score"
                    main_metric_val = res.get('metrics', {}).get('silhouette', 0.0)
                    
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">{main_metric_name}</div>
                    <div class="metric-value">{main_metric_val:.4f}</div>
                    <div class="metric-sub">Test set evaluation</div>
                </div>
                """, unsafe_allow_html=True)
            with col_res3:
                # HPO Best Score
                hpo_score = res.get('results', {}).get('hpo', {}).get('best_score', 0.0)
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">HPO Best Score</div>
                    <div class="metric-value">{hpo_score:.4f}</div>
                    <div class="metric-sub">CV mean test score</div>
                </div>
                """, unsafe_allow_html=True)
            with col_res4:
                # Features count
                features_count = len(res.get('feature_cols', []))
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">Total Features</div>
                    <div class="metric-value">{features_count}</div>
                    <div class="metric-sub">Input cols: {len(df.columns) - (1 if target_col else 0)}</div>
                </div>
                """, unsafe_allow_html=True)
                
            st.markdown("---")
            
            # Interactive visualization sections
            st.subheader("📈 Visualization & Diagnostics")
            
            # Tabs for different graphs
            tab_graph_leaderboard, tab_graph_hpo, tab_graph_diagnostics, tab_graph_importance = st.tabs([
                "🥇 Benchmark Leaderboard", 
                "🔍 HPO Tuning Convergence", 
                "📊 Model Diagnostics & Metrics",
                "🧬 Feature Importances"
            ])
            
            # ─── TAB 1: LEADERBOARD COMPARISON ─────────────────────────────────
            with tab_graph_leaderboard:
                leaderboard = res.get('results', {}).get('leaderboard', [])
                if leaderboard:
                    df_lb = pd.DataFrame(leaderboard)
                    
                    # Clean and sort
                    df_lb = df_lb.sort_values(by='cv_mean', ascending=True) # Negative values, so smaller magnitude (larger value) is better
                    
                    # Create comparison plots
                    fig_lb_cv = px.bar(
                        df_lb, 
                        y='model', 
                        x='cv_mean',
                        orientation='h',
                        title='Model Comparison: Cross-Validation Score (Higher is Better)',
                        labels={'model': 'Model Name', 'cv_mean': 'CV Score (Mean)'},
                        color='cv_mean',
                        color_continuous_scale='Bluered_r',
                        text_auto='.4f'
                    )
                    fig_lb_cv.update_layout(template="plotly_dark", height=400)
                    st.plotly_chart(fig_lb_cv, use_container_width=True)
                    
                    # Comparison of Test Set metrics
                    metric_cols = [c for c in df_lb.columns if c.startswith('test_') and c not in ['test_metric', 'test_adj_r2']]
                    if metric_cols:
                        selected_metric = st.selectbox("Select Test Metric for Comparison", metric_cols)
                        fig_lb_test = px.bar(
                            df_lb,
                            x='model',
                            y=selected_metric,
                            title=f'Model Comparison: {selected_metric.replace("test_", "").upper()}',
                            labels={'model': 'Model Name', selected_metric: selected_metric.upper()},
                            color=selected_metric,
                            color_continuous_scale='Turbo'
                        )
                        fig_lb_test.update_layout(template="plotly_dark", height=400)
                        st.plotly_chart(fig_lb_test, use_container_width=True)
                        
                    # Staging detailed dataframe
                    st.markdown("#### Full Leaderboard Data Table")
                    st.dataframe(df_lb, use_container_width=True)
                else:
                    st.info("No leaderboard data generated (benchmarking might have been disabled).")
                    
            # ─── TAB 2: HPO PROGRESS ──────────────────────────────────────────
            with tab_graph_hpo:
                hpo_data = res.get('results', {}).get('hpo', {})
                hpo_history = hpo_data.get('history', [])
                if hpo_history:
                    df_hpo = pd.DataFrame(hpo_history)
                    
                    # Calculate running best score
                    direction = hpo_data.get('direction', 'maximize')
                    running_best = []
                    current_best = float('-inf') if direction == 'maximize' else float('inf')
                    for s in df_hpo['score']:
                         if direction == 'maximize':
                             current_best = max(current_best, s)
                         else:
                             current_best = min(current_best, s)
                         running_best.append(current_best)
                    df_hpo['best_score'] = running_best
                    
                    # Plot trials
                    fig_hpo = go.Figure()
                    fig_hpo.add_trace(go.Scatter(
                        x=df_hpo['trial'], 
                        y=df_hpo['score'], 
                        mode='markers', 
                        name='Trial Score',
                        marker=dict(size=8, color='#8B5CF6', opacity=0.7)
                    ))
                    fig_hpo.add_trace(go.Scatter(
                        x=df_hpo['trial'], 
                        y=df_hpo['best_score'], 
                        mode='lines+markers', 
                        name='Running Best Score',
                        line=dict(color='#F59E0B', width=2.5)
                    ))
                    fig_hpo.update_layout(
                        title=f"Hyperparameter Optimization History ({hpo_data.get('method', 'optuna').upper()})",
                        xaxis_title="Optuna Trial Index",
                        yaxis_title="Evaluation Score (Neg RMSE / Accuracy / R²)",
                        template="plotly_dark",
                        height=450
                    )
                    st.plotly_chart(fig_hpo, use_container_width=True)
                    
                    st.markdown("#### Optimal Model Hyperparameters Chosen")
                    st.json(hpo_data.get('best_params', {}))
                else:
                    st.info("No hyperparameter optimization history available.")
                    
            # ─── TAB 3: MODEL DIAGNOSTICS & METRICS ────────────────────────────
            with tab_graph_diagnostics:
                st.markdown(f"#### Performance Metrics List ({res.get('model_name')})")
                
                # Show complete metrics dictionary
                df_metrics = pd.DataFrame([res.get('metrics', {})]).T.rename(columns={0: 'Value'})
                st.table(df_metrics)
                
                # Fetch test set data for actual vs predicted diagnostic charts
                X_test = res.get('X_test')
                y_test = res.get('y_test')
                model = res.get('model')
                
                if X_test is not None and y_test is not None and model is not None:
                    # Generate predictions
                    y_pred = model.predict(X_test)
                    
                    if task_str == "REGRESSION":
                        col_diag1, col_diag2 = st.columns(2)
                        
                        # Actual vs Predicted Plot
                        with col_diag1:
                            fig_pred_act = go.Figure()
                            fig_pred_act.add_trace(go.Scatter(
                                x=y_test, 
                                y=y_pred, 
                                mode='markers', 
                                name='Predictions',
                                marker=dict(color='#10B981', opacity=0.6)
                            ))
                            # Add y=x line
                            line_min = min(y_test.min(), y_pred.min())
                            line_max = max(y_test.max(), y_pred.max())
                            fig_pred_act.add_trace(go.Scatter(
                                x=[line_min, line_max], 
                                y=[line_min, line_max], 
                                mode='lines', 
                                name='Perfect Prediction',
                                line=dict(color='#EF4444', dash='dash')
                            ))
                            fig_pred_act.update_layout(
                                title="Actual vs. Predicted Values Plot",
                                xaxis_title="Actual Values",
                                yaxis_title="Predicted Values",
                                template="plotly_dark",
                                height=450
                            )
                            st.plotly_chart(fig_pred_act, use_container_width=True)
                            
                        # Residuals Histogram
                        with col_diag2:
                            residuals = y_test - y_pred
                            fig_resid = px.histogram(
                                x=residuals,
                                nbins=50,
                                title="Distribution of Residuals (Errors)",
                                labels={'x': 'Residual Value (Actual - Predicted)'},
                                color_discrete_sequence=['#4F46E5']
                            )
                            fig_resid.update_layout(template="plotly_dark", height=450)
                            st.plotly_chart(fig_resid, use_container_width=True)
                            
                    elif task_str in ["BINARY_CLASSIFICATION", "MULTICLASS_CLASSIFICATION"]:
                        col_diag1, col_diag2 = st.columns(2)
                        
                        # Confusion Matrix Heatmap
                        with col_diag1:
                            cm = confusion_matrix(y_test, y_pred)
                            labels = list(range(cm.shape[0]))
                            if res.get('preprocessor') and getattr(res.get('preprocessor'), 'target_encoder', None):
                                labels = list(res.get('preprocessor').target_encoder.classes_)
                                
                            fig_cm = ff.create_annotated_heatmap(
                                z=cm, 
                                x=[str(l) for l in labels],
                                y=[str(l) for l in labels],
                                colorscale='Blues',
                                showscale=True
                            )
                            fig_cm.update_layout(
                                title="Confusion Matrix Heatmap",
                                xaxis_title="Predicted Class",
                                yaxis_title="Actual Class",
                                template="plotly_dark",
                                height=450
                            )
                            st.plotly_chart(fig_cm, use_container_width=True)
                            
                        # ROC Curve (for Binary Classification)
                        with col_diag2:
                            if task_str == "BINARY_CLASSIFICATION" and hasattr(model, 'predict_proba'):
                                y_probs = model.predict_proba(X_test)[:, 1]
                                fpr, tpr, _ = roc_curve(y_test, y_probs)
                                roc_auc = auc(fpr, tpr)
                                
                                fig_roc = go.Figure()
                                fig_roc.add_trace(go.Scatter(
                                    x=fpr, 
                                    y=tpr, 
                                    mode='lines',
                                    name=f'ROC Curve (AUC = {roc_auc:.4f})',
                                    line=dict(color='#8B5CF6', width=3)
                                ))
                                fig_roc.add_trace(go.Scatter(
                                    x=[0, 1], 
                                    y=[0, 1], 
                                    mode='lines', 
                                    name='Random Guess',
                                    line=dict(color='#94A3B8', dash='dash')
                                ))
                                fig_roc.update_layout(
                                    title="ROC (Receiver Operating Characteristic) Curve",
                                    xaxis_title="False Positive Rate",
                                    yaxis_title="True Positive Rate",
                                    template="plotly_dark",
                                    height=450
                                )
                                st.plotly_chart(fig_roc, use_container_width=True)
                            else:
                                st.info("ROC curves require binary classification with probability support.")
                else:
                    st.info("Diagnostics charts require test set evaluations.")
                    
            # ─── TAB 4: FEATURE IMPORTANCE ─────────────────────────────────────
            with tab_graph_importance:
                model = res.get('model')
                feature_names = res.get('feature_cols', [])
                
                # Extract importances using a generic helper
                importances = None
                if model is not None:
                    if hasattr(model, 'feature_importances_'):
                        importances = model.feature_importances_
                    elif hasattr(model, 'coef_'):
                        coef = model.coef_
                        importances = np.abs(coef).mean(axis=0) if coef.ndim > 1 else np.abs(coef)
                        
                if importances is not None and len(importances) == len(feature_names):
                    df_imp = pd.DataFrame({
                        'feature': feature_names,
                        'importance': importances
                    }).sort_values(by='importance', ascending=True)
                    
                    fig_imp = px.bar(
                        df_imp,
                        y='feature',
                        x='importance',
                        orientation='h',
                        title='Relative Feature Importances (Top Contributing Features)',
                        labels={'feature': 'Feature Name', 'importance': 'Importance Metric'},
                        color='importance',
                        color_continuous_scale='Viridis'
                    )
                    fig_imp.update_layout(template="plotly_dark", height=min(800, len(feature_names) * 30 + 100))
                    st.plotly_chart(fig_imp, use_container_width=True)
                else:
                    st.info("Feature importance metrics are not supported or available for the chosen model type.")
                    
            # ─── DOWNLOAD SECTION ──────────────────────────────────────────────
            st.markdown("---")
            st.subheader("💾 Export Trained Model")
            
            # Serialize preprocessor and model into bytes
            model_buffer = io.BytesIO()
            pickle.dump({
                'model': res.get('model'),
                'preprocessor': res.get('preprocessor'),
                'feature_cols': res.get('feature_cols'),
                'task_type': res.get('task_type'),
                'metrics': res.get('metrics')
            }, model_buffer)
            model_bytes = model_buffer.getvalue()
            
            st.markdown(f"The best model **{res.get('model_name')}** is trained and ready for download.")
            st.download_button(
                label="📥 Download Model Bundle (.pkl)",
                data=model_bytes,
                file_name=f"{res.get('model_name')}_tuned_bundle.pkl",
                mime="application/octet-stream",
                use_container_width=True
            )
else:
    st.info("👈 Please load a dataset in the sidebar configuration to begin.")
