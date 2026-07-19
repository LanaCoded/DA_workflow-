"""
AutoML Unified Dashboard
Live HTML dashboard (Plotly) + optional terminal summary.
Auto-generates static report pages for any task type.
Sections: System Status · Live Metrics · Leaderboard · HPO Progress · Evaluation Plots
"""

import json
import time
import platform
import subprocess
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, List, Optional, Tuple
import warnings

warnings.filterwarnings('ignore')

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False

try:
    import pandas as pd
    HAS_PANDAS = True
except ImportError:
    HAS_PANDAS = False

try:
    import plotly.graph_objects as go
    import plotly.subplots as sp
    from plotly.io import to_html
    HAS_PLOTLY = True
except ImportError:
    HAS_PLOTLY = False

try:
    import psutil
    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


# ==================== SYSTEM STATS ====================

def get_system_stats() -> Dict[str, Any]:
    """Collect current CPU, RAM, GPU stats."""
    stats: Dict[str, Any] = {
        'cpu_percent': 0.0,
        'ram_used_gb': 0.0,
        'ram_total_gb': 0.0,
        'ram_percent': 0.0,
        'gpu_available': False,
        'gpu_name': 'N/A',
        'vram_used_gb': 0.0,
        'vram_total_gb': 0.0,
        'vram_percent': 0.0,
        'platform': platform.system(),
        'python_version': platform.python_version(),
    }

    if HAS_PSUTIL:
        stats['cpu_percent'] = float(psutil.cpu_percent(interval=0.1))
        ram = psutil.virtual_memory()
        stats['ram_used_gb'] = round(ram.used / 1e9, 2)
        stats['ram_total_gb'] = round(ram.total / 1e9, 2)
        stats['ram_percent'] = float(ram.percent)

    if HAS_TORCH and torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        vram_total = props.total_memory / 1e9
        vram_used = torch.cuda.memory_allocated(0) / 1e9
        stats['gpu_available'] = True
        stats['gpu_name'] = props.name
        stats['vram_used_gb'] = round(vram_used, 2)
        stats['vram_total_gb'] = round(vram_total, 2)
        stats['vram_percent'] = round((vram_used / vram_total) * 100, 1) if vram_total > 0 else 0.0

    return stats


# ==================== PLOTLY DASHBOARD ====================

class UnifiedDashboard:
    """
    Generates unified HTML dashboards for any AutoML run.
    Includes system stats, live training curves, leaderboard, HPO, evaluation plots.
    """

    DARK_THEME = dict(
        paper_bgcolor='#0F172A',
        plot_bgcolor='#1E293B',
        font=dict(color='#F1F5F9', family='Inter, system-ui, sans-serif'),
        xaxis=dict(gridcolor='#334155', linecolor='#475569'),
        yaxis=dict(gridcolor='#334155', linecolor='#475569'),
    )

    COLORS = {
        'primary':   '#4F46E5',
        'secondary': '#7C3AED',
        'success':   '#10B981',
        'danger':    '#EF4444',
        'warning':   '#F59E0B',
        'info':      '#0EA5E9',
        'violet':    '#8B5CF6',
        'orange':    '#F97316',
        'pink':      '#EC4899',
        'teal':      '#14B8A6',
    }

    def __init__(self, output_dir: str = './automl_outputs/dashboard'):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    # ─── System Status Panel ──────────────────────────────────────────────────

    def _build_system_panel(self, stats: Dict[str, Any]) -> go.Figure:
        fig = go.Figure()

        # CPU gauge
        fig.add_trace(go.Indicator(
            mode="gauge+number",
            value=stats['cpu_percent'],
            title={'text': 'CPU %', 'font': {'color': '#CBD5E1', 'size': 13}},
            number={'font': {'color': '#4F46E5'}},
            gauge={
                'axis': {'range': [0, 100], 'tickcolor': '#94A3B8'},
                'bar': {'color': '#4F46E5'},
                'bgcolor': '#1E293B',
                'bordercolor': '#334155',
                'steps': [
                    {'range': [0, 50], 'color': '#1E293B'},
                    {'range': [50, 80], 'color': '#292524'},
                    {'range': [80, 100], 'color': '#450a0a'},
                ],
                'threshold': {'line': {'color': '#EF4444', 'width': 3}, 'value': 90}
            },
            domain={'x': [0, 0.33], 'y': [0, 1]}
        ))

        # RAM gauge
        fig.add_trace(go.Indicator(
            mode="gauge+number",
            value=stats['ram_percent'],
            title={'text': f"RAM {stats['ram_used_gb']} / {stats['ram_total_gb']} GB",
                   'font': {'color': '#CBD5E1', 'size': 11}},
            number={'suffix': '%', 'font': {'color': '#10B981'}},
            gauge={
                'axis': {'range': [0, 100], 'tickcolor': '#94A3B8'},
                'bar': {'color': '#10B981'},
                'bgcolor': '#1E293B',
                'bordercolor': '#334155',
                'threshold': {'line': {'color': '#EF4444', 'width': 3}, 'value': 90}
            },
            domain={'x': [0.33, 0.66], 'y': [0, 1]}
        ))

        # VRAM gauge
        vram_pct = stats['vram_percent'] if stats['gpu_available'] else 0
        gpu_label = stats['gpu_name'][:20] if stats['gpu_available'] else 'No GPU'
        fig.add_trace(go.Indicator(
            mode="gauge+number",
            value=vram_pct,
            title={'text': f"VRAM ({gpu_label})", 'font': {'color': '#CBD5E1', 'size': 11}},
            number={'suffix': '%', 'font': {'color': '#8B5CF6'}},
            gauge={
                'axis': {'range': [0, 100], 'tickcolor': '#94A3B8'},
                'bar': {'color': '#8B5CF6'},
                'bgcolor': '#1E293B',
                'bordercolor': '#334155',
                'threshold': {'line': {'color': '#EF4444', 'width': 3}, 'value': 90}
            },
            domain={'x': [0.66, 1.0], 'y': [0, 1]}
        ))

        fig.update_layout(
            height=200,
            title=dict(text='System Resources', font=dict(color='#CBD5E1', size=14)),
            **{k: v for k, v in self.DARK_THEME.items() if k != 'xaxis' and k != 'yaxis'}
        )
        return fig

    # ─── Training Curves Panel ────────────────────────────────────────────────

    def _build_training_panel(self, metrics_df: 'pd.DataFrame') -> go.Figure:
        if not HAS_PANDAS or metrics_df.empty:
            fig = go.Figure()
            fig.add_annotation(text="No training data yet", x=0.5, y=0.5,
                             xref="paper", yref="paper", showarrow=False,
                             font=dict(color='#94A3B8', size=14))
            fig.update_layout(height=350, **{k: v for k, v in self.DARK_THEME.items()
                                             if k not in ['xaxis', 'yaxis']})
            return fig

        fig = sp.make_subplots(
            rows=2, cols=2,
            subplot_titles=('Loss Curves', 'Metric Curves', 'Learning Rate', 'GPU / VRAM'),
            vertical_spacing=0.15, horizontal_spacing=0.12
        )
        x = metrics_df['epoch']

        fig.add_trace(go.Scatter(x=x, y=metrics_df['train_loss'], name='Train Loss',
                                  line=dict(color=self.COLORS['primary'], width=2)), row=1, col=1)
        fig.add_trace(go.Scatter(x=x, y=metrics_df['val_loss'], name='Val Loss',
                                  line=dict(color=self.COLORS['warning'], width=2)), row=1, col=1)
        fig.add_trace(go.Scatter(x=x, y=metrics_df['train_metric'], name='Train Metric',
                                  line=dict(color=self.COLORS['primary'], width=2)), row=1, col=2)
        fig.add_trace(go.Scatter(x=x, y=metrics_df['val_metric'], name='Val Metric',
                                  line=dict(color=self.COLORS['warning'], width=2)), row=1, col=2)
        fig.add_trace(go.Scatter(x=x, y=metrics_df['learning_rate'], name='LR',
                                  line=dict(color=self.COLORS['success'], width=2)), row=2, col=1)
        if metrics_df['gpu_usage'].sum() > 0:
            fig.add_trace(go.Scatter(x=x, y=metrics_df['gpu_usage'], name='GPU %',
                                      line=dict(color=self.COLORS['danger'], width=2)), row=2, col=2)
            fig.add_trace(go.Scatter(x=x, y=metrics_df['vram_usage'], name='VRAM %',
                                      line=dict(color=self.COLORS['violet'], width=2)), row=2, col=2)

        fig.update_layout(
            height=450,
            title=dict(text='Live Training Monitor', font=dict(color='#CBD5E1', size=14)),
            showlegend=True,
            legend=dict(bgcolor='#1E293B', bordercolor='#334155', font=dict(color='#F1F5F9')),
            **{k: v for k, v in self.DARK_THEME.items() if k not in ['xaxis', 'yaxis']}
        )
        fig.update_xaxes(gridcolor='#334155', linecolor='#475569', tickfont=dict(color='#94A3B8'))
        fig.update_yaxes(gridcolor='#334155', linecolor='#475569', tickfont=dict(color='#94A3B8'))
        return fig

    # ─── Leaderboard Panel ────────────────────────────────────────────────────

    def _build_leaderboard_panel(self, leaderboard: List[Dict[str, Any]]) -> go.Figure:
        if not leaderboard:
            fig = go.Figure()
            fig.add_annotation(text="No leaderboard data yet", x=0.5, y=0.5,
                             xref="paper", yref="paper", showarrow=False,
                             font=dict(color='#94A3B8', size=14))
            fig.update_layout(height=300, **{k: v for k, v in self.DARK_THEME.items()
                                             if k not in ['xaxis', 'yaxis']})
            return fig

        models = [r.get('model', '') for r in leaderboard]
        cv_means = [r.get('cv_mean', 0) for r in leaderboard]
        cv_stds = [r.get('cv_std', 0) for r in leaderboard]

        fig = go.Figure()
        colors = [self.COLORS['success'] if i == 0 else self.COLORS['primary']
                  for i in range(len(models))]

        fig.add_trace(go.Bar(
            y=models, x=cv_means,
            error_x=dict(type='data', array=cv_stds, color='#94A3B8', thickness=1.5),
            orientation='h',
            marker=dict(color=colors, line=dict(color='#334155', width=1)),
            text=[f'{v:.4f}' for v in cv_means],
            textposition='outside',
            textfont=dict(color='#F1F5F9', size=10),
        ))

        fig.update_layout(
            height=max(250, len(models) * 40 + 80),
            title=dict(text='Model Leaderboard (CV Score)', font=dict(color='#CBD5E1', size=14)),
            xaxis=dict(gridcolor='#334155', linecolor='#475569', tickfont=dict(color='#94A3B8'),
                       title=dict(text='CV Score', font=dict(color='#CBD5E1'))),
            yaxis=dict(gridcolor='#334155', linecolor='#475569', tickfont=dict(color='#94A3B8')),
            **{k: v for k, v in self.DARK_THEME.items() if k not in ['xaxis', 'yaxis']}
        )
        return fig

    # ─── HPO Panel ────────────────────────────────────────────────────────────

    def _build_hpo_panel(self, hpo_result: Dict[str, Any]) -> go.Figure:
        history = hpo_result.get('history', [])
        if not history:
            fig = go.Figure()
            fig.add_annotation(text="No HPO data yet", x=0.5, y=0.5,
                             xref="paper", yref="paper", showarrow=False,
                             font=dict(color='#94A3B8', size=14))
            fig.update_layout(height=250, **{k: v for k, v in self.DARK_THEME.items()
                                             if k not in ['xaxis', 'yaxis']})
            return fig

        trials = [h.get('trial', i) for i, h in enumerate(history)]
        scores = [h.get('score', 0) for h in history]
        best_scores = [max(scores[:i+1]) for i in range(len(scores))]

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=trials, y=scores, mode='markers', name='Trial Score',
                                  marker=dict(color=self.COLORS['primary'], size=5, opacity=0.6)))
        fig.add_trace(go.Scatter(x=trials, y=best_scores, mode='lines', name='Best Score',
                                  line=dict(color=self.COLORS['warning'], width=2.5)))

        fig.update_layout(
            height=280,
            title=dict(text=f"HPO Convergence — {hpo_result.get('method', 'unknown').upper()}",
                       font=dict(color='#CBD5E1', size=14)),
            xaxis=dict(title='Trial', gridcolor='#334155', tickfont=dict(color='#94A3B8')),
            yaxis=dict(title='Score', gridcolor='#334155', tickfont=dict(color='#94A3B8')),
            legend=dict(bgcolor='#1E293B', bordercolor='#334155', font=dict(color='#F1F5F9')),
            **{k: v for k, v in self.DARK_THEME.items() if k not in ['xaxis', 'yaxis']}
        )
        return fig

    # ─── Metrics Summary Panel ────────────────────────────────────────────────

    def _build_metrics_panel(self, metrics: Dict[str, float], model_name: str,
                              task_type: str) -> go.Figure:
        fig = go.Figure()
        if not metrics:
            fig.add_annotation(text="No metrics yet", x=0.5, y=0.5,
                             xref="paper", yref="paper", showarrow=False,
                             font=dict(color='#94A3B8', size=14))
        else:
            names = list(metrics.keys())
            values = list(metrics.values())
            colors_bar = [self.COLORS['success'] if v > 0.8 else
                         self.COLORS['warning'] if v > 0.6 else
                         self.COLORS['danger'] for v in values]
            fig.add_trace(go.Bar(
                x=names, y=values,
                marker=dict(color=colors_bar, line=dict(color='#334155', width=1)),
                text=[f'{v:.4f}' for v in values],
                textposition='outside',
                textfont=dict(color='#F1F5F9', size=10),
            ))

        fig.update_layout(
            height=280,
            title=dict(text=f'Performance Metrics — {model_name} ({task_type})',
                       font=dict(color='#CBD5E1', size=13)),
            yaxis=dict(range=[0, 1.1], gridcolor='#334155', tickfont=dict(color='#94A3B8')),
            xaxis=dict(gridcolor='#334155', tickfont=dict(color='#94A3B8')),
            **{k: v for k, v in self.DARK_THEME.items() if k not in ['xaxis', 'yaxis']}
        )
        return fig

    # ─── Main HTML Generator ──────────────────────────────────────────────────

    def generate_html_dashboard(
        self,
        run_result: Dict[str, Any],
        metrics_df: Optional['pd.DataFrame'] = None,
        output_filename: Optional[str] = None,
    ) -> str:
        """
        Generate a complete standalone HTML dashboard for a run.

        Args:
            run_result: Final state dict from AutoMLOrchestrator.run()
            metrics_df: DataFrame from TrainingMonitor.get_metrics_dataframe()
            output_filename: Custom output filename (defaults to timestamp-based)
        Returns:
            Path to generated HTML file
        """
        if not HAS_PLOTLY:
            print("  [Dashboard] Plotly not installed — skipping HTML dashboard")
            return ''

        stats = get_system_stats()
        model_name = run_result.get('model_name', 'unknown')
        task_type = str(run_result.get('task_type', '')).replace('TaskType.', '')
        metrics = run_result.get('metrics', {})
        leaderboard = run_result.get('results', {}).get('leaderboard', [])
        hpo_result = run_result.get('results', {}).get('hpo', {})
        training_time = run_result.get('training_time', 0)
        report_path = run_result.get('report_path', '')
        errors = run_result.get('errors_log', [])
        warnings_list = run_result.get('warnings_log', [])

        # Build panels
        sys_fig = self._build_system_panel(stats)
        training_fig = self._build_training_panel(
            metrics_df if metrics_df is not None and HAS_PANDAS else
            (pd.DataFrame() if HAS_PANDAS else None)
        )
        metrics_fig = self._build_metrics_panel(metrics, model_name, task_type)
        leaderboard_fig = self._build_leaderboard_panel(leaderboard)
        hpo_fig = self._build_hpo_panel(hpo_result)

        # Convert to HTML divs
        sys_html = to_html(sys_fig, full_html=False, include_plotlyjs=False)
        training_html = to_html(training_fig, full_html=False, include_plotlyjs=False)
        metrics_html = to_html(metrics_fig, full_html=False, include_plotlyjs=False)
        lb_html = to_html(leaderboard_fig, full_html=False, include_plotlyjs=False)
        hpo_html = to_html(hpo_fig, full_html=False, include_plotlyjs=False)

        # Status badges
        error_badge = f'<span class="badge badge-error">{len(errors)} Errors</span>' if errors else \
                      '<span class="badge badge-ok">No Errors</span>'
        warn_badge = f'<span class="badge badge-warn">{len(warnings_list)} Warnings</span>'
        gpu_badge = f'<span class="badge badge-gpu">GPU: {stats["gpu_name"][:20]}</span>' \
                    if stats['gpu_available'] else '<span class="badge badge-cpu">CPU Only</span>'

        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

        html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>AutoML Dashboard — {model_name}</title>
<script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">
<style>
  :root {{
    --bg: #0F172A; --surface: #1E293B; --surface2: #0F172A;
    --border: #334155; --text: #F1F5F9; --muted: #94A3B8;
    --primary: #4F46E5; --success: #10B981; --danger: #EF4444;
    --warning: #F59E0B; --violet: #8B5CF6;
  }}
  * {{ margin:0; padding:0; box-sizing:border-box; }}
  body {{ background:var(--bg); color:var(--text); font-family:'Inter',sans-serif; min-height:100vh; }}

  .topbar {{
    background:linear-gradient(135deg,#1e1b4b 0%,#312e81 50%,#1e1b4b 100%);
    border-bottom:1px solid var(--border);
    padding:16px 28px; display:flex; align-items:center; justify-content:space-between;
    position:sticky; top:0; z-index:100;
    box-shadow:0 4px 20px rgba(0,0,0,0.4);
  }}
  .topbar-left {{ display:flex; align-items:center; gap:14px; }}
  .logo {{ font-size:22px; font-weight:700; background:linear-gradient(135deg,#818cf8,#a78bfa);
           -webkit-background-clip:text; -webkit-text-fill-color:transparent; }}
  .run-info {{ font-size:13px; color:var(--muted); }}
  .run-info strong {{ color:var(--text); }}
  .topbar-right {{ display:flex; gap:10px; align-items:center; }}

  .badge {{ padding:4px 10px; border-radius:20px; font-size:11px; font-weight:600; }}
  .badge-ok {{ background:#052e16; color:#4ade80; border:1px solid #166534; }}
  .badge-error {{ background:#450a0a; color:#f87171; border:1px solid #991b1b; }}
  .badge-warn {{ background:#431407; color:#fb923c; border:1px solid #9a3412; }}
  .badge-gpu {{ background:#1e1b4b; color:#a5b4fc; border:1px solid #3730a3; }}
  .badge-cpu {{ background:#1c1917; color:#a8a29e; border:1px solid #44403c; }}
  .badge-task {{ background:#0c0a09; color:#fbbf24; border:1px solid #92400e; }}

  .container {{ max-width:1600px; margin:0 auto; padding:24px 28px; }}

  .stats-row {{
    display:grid; grid-template-columns:repeat(auto-fit,minmax(200px,1fr));
    gap:16px; margin-bottom:24px;
  }}
  .stat-card {{
    background:var(--surface); border:1px solid var(--border);
    border-radius:12px; padding:18px 20px;
    transition:transform 0.2s,box-shadow 0.2s;
  }}
  .stat-card:hover {{ transform:translateY(-2px); box-shadow:0 8px 24px rgba(0,0,0,0.3); }}
  .stat-label {{ font-size:11px; font-weight:600; color:var(--muted); text-transform:uppercase;
                letter-spacing:0.08em; margin-bottom:6px; }}
  .stat-value {{ font-size:28px; font-weight:700; font-family:'JetBrains Mono',monospace; }}
  .stat-sub {{ font-size:11px; color:var(--muted); margin-top:4px; }}
  .accent-primary {{ color:var(--primary); }}
  .accent-success {{ color:var(--success); }}
  .accent-warning {{ color:var(--warning); }}
  .accent-violet {{ color:var(--violet); }}

  .grid-2 {{ display:grid; grid-template-columns:1fr 1fr; gap:20px; margin-bottom:24px; }}
  .grid-3 {{ display:grid; grid-template-columns:1fr 1fr 1fr; gap:20px; margin-bottom:24px; }}
  @media (max-width:1100px) {{ .grid-2,.grid-3 {{ grid-template-columns:1fr; }} }}

  .panel {{
    background:var(--surface); border:1px solid var(--border);
    border-radius:14px; overflow:hidden;
    box-shadow:0 2px 12px rgba(0,0,0,0.2);
  }}
  .panel-header {{
    padding:14px 20px; border-bottom:1px solid var(--border);
    background:rgba(255,255,255,0.02);
    display:flex; align-items:center; justify-content:space-between;
  }}
  .panel-title {{ font-size:13px; font-weight:600; color:var(--text); display:flex; align-items:center; gap:8px; }}
  .panel-body {{ padding:0; }}

  .section-title {{
    font-size:15px; font-weight:700; color:var(--text); margin:28px 0 14px;
    display:flex; align-items:center; gap:10px;
  }}
  .section-title::after {{
    content:''; flex:1; height:1px;
    background:linear-gradient(to right, var(--border), transparent);
  }}

  table.leaderboard {{ width:100%; border-collapse:collapse; font-size:13px; }}
  table.leaderboard th {{
    padding:10px 14px; text-align:left; font-size:11px; font-weight:600;
    text-transform:uppercase; letter-spacing:0.06em; color:var(--muted);
    border-bottom:1px solid var(--border); background:rgba(255,255,255,0.02);
  }}
  table.leaderboard td {{ padding:10px 14px; border-bottom:1px solid rgba(51,65,85,0.5); }}
  table.leaderboard tr:hover td {{ background:rgba(255,255,255,0.03); }}
  table.leaderboard tr:first-child td {{ color:var(--warning); font-weight:600; }}
  .rank-1 {{ color:var(--warning) !important; }}
  .mono {{ font-family:'JetBrains Mono',monospace; }}

  .errors-list {{ padding:14px 20px; }}
  .errors-list li {{ padding:6px 0; border-bottom:1px solid rgba(51,65,85,0.4);
                    font-size:13px; color:#f87171; }}
  .warnings-list li {{ color:#fb923c; }}

  .footer {{
    text-align:center; padding:24px; color:var(--muted); font-size:12px;
    border-top:1px solid var(--border); margin-top:40px;
  }}
</style>
</head>
<body>

<div class="topbar">
  <div class="topbar-left">
    <div class="logo">[FAST] AutoML</div>
    <div class="run-info">
      Model: <strong>{model_name}</strong> &nbsp;|&nbsp;
      Task: <strong>{task_type}</strong> &nbsp;|&nbsp;
      {timestamp}
    </div>
  </div>
  <div class="topbar-right">
    <span class="badge badge-task">{task_type}</span>
    {gpu_badge}
    {error_badge}
    {warn_badge}
  </div>
</div>

<div class="container">

  <!-- ── Key Metrics Cards ───────────────────────────────── -->
  <div class="stats-row" style="margin-top:20px;">
    <div class="stat-card">
      <div class="stat-label">Best Model</div>
      <div class="stat-value accent-primary" style="font-size:18px;">{model_name}</div>
      <div class="stat-sub">{task_type}</div>
    </div>
    <div class="stat-card">
      <div class="stat-label">Training Time</div>
      <div class="stat-value accent-success">{training_time:.1f}s</div>
      <div class="stat-sub">Wall clock time</div>
    </div>
    {''.join(
      f'<div class="stat-card"><div class="stat-label">{k.upper()}</div>'
      f'<div class="stat-value accent-{'warning' if float(v) > 0.8 else 'primary'} mono">{float(v):.4f}</div>'
      f'<div class="stat-sub">Test set</div></div>'
      for k, v in list(metrics.items())[:4]
    )}
    <div class="stat-card">
      <div class="stat-label">CPU</div>
      <div class="stat-value accent-violet">{stats['cpu_percent']:.0f}%</div>
      <div class="stat-sub">Current usage</div>
    </div>
    <div class="stat-card">
      <div class="stat-label">RAM</div>
      <div class="stat-value accent-success">{stats['ram_used_gb']:.1f} GB</div>
      <div class="stat-sub">of {stats['ram_total_gb']:.1f} GB</div>
    </div>
  </div>

  <!-- ── System Status ──────────────────────────────────── -->
  <div class="section-title">🖥 System Status</div>
  <div class="panel">
    <div class="panel-body">{sys_html}</div>
  </div>

  <!-- ── Training Monitor ───────────────────────────────── -->
  <div class="section-title">[CHART] Training Monitor</div>
  <div class="panel">
    <div class="panel-body">{training_html}</div>
  </div>

  <!-- ── Metrics + Leaderboard ─────────────────────────── -->
  <div class="section-title">[BEST] Model Performance</div>
  <div class="grid-2">
    <div class="panel">
      <div class="panel-header">
        <div class="panel-title">[STATS] Performance Metrics</div>
      </div>
      <div class="panel-body">{metrics_html}</div>
    </div>
    <div class="panel">
      <div class="panel-header">
        <div class="panel-title">🥇 Benchmark Leaderboard</div>
      </div>
      <div class="panel-body">{lb_html}</div>
    </div>
  </div>

  <!-- ── HPO ───────────────────────────────────────────── -->
  {'<div class="section-title">🔍 Hyperparameter Optimization</div><div class="panel"><div class="panel-body">' + hpo_html + '</div></div>' if hpo_result else ''}

  <!-- ── Leaderboard Table ──────────────────────────────── -->
  {f'''<div class="section-title">[REPORT] Full Leaderboard</div>
  <div class="panel">
    <div class="panel-body" style="overflow-x:auto;">
      <table class="leaderboard">
        <thead>
          <tr>
            <th>#</th><th>Model</th><th>CV Mean</th><th>CV Std</th><th>Test Metric</th><th>Time (s)</th>
          </tr>
        </thead>
        <tbody>
          {"".join(
            f"<tr><td class='mono {'rank-1' if i==0 else ''}'>{'* ' if i==0 else ''}{i+1}</td>"
            f"<td>{r.get('model','')}</td>"
            f"<td class='mono'>{r.get('cv_mean',0):.4f}</td>"
            f"<td class='mono'>{r.get('cv_std',0):.4f}</td>"
            f"<td class='mono'>{r.get('test_metric',0):.4f}</td>"
            f"<td class='mono'>{r.get('cv_time_s',0):.1f}</td></tr>"
            for i, r in enumerate(leaderboard)
          )}
        </tbody>
      </table>
    </div>
  </div>''' if leaderboard else ''}

  <!-- ── Errors / Warnings ──────────────────────────────── -->
  {f'''<div class="section-title">[WARN] Issues</div>
  <div class="panel">
    {"<ul class='errors-list'>" + "".join(f"<li>[ERR] {e}</li>" for e in errors) + "</ul>" if errors else ""}
    {"<ul class='errors-list warnings-list'>" + "".join(f"<li>[WARN] {w}</li>" for w in warnings_list) + "</ul>" if warnings_list else ""}
  </div>''' if errors or warnings_list else ''}

</div>

<div class="footer">
  Generated by AutoML Platform · {timestamp} · Report: {report_path or 'N/A'}
</div>

</body>
</html>"""

        if output_filename is None:
            ts = datetime.now().strftime('%Y%m%d_%H%M%S')
            output_filename = f'dashboard_{ts}.html'

        output_path = self.output_dir / output_filename
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(html)

        print(f"\n  [WEB] Dashboard saved -> {output_path}")
        return str(output_path)

    # ─── Terminal Summary ─────────────────────────────────────────────────────

    def print_terminal_summary(self, run_result: Dict[str, Any]):
        """Print a rich terminal summary of the run."""
        model_name = run_result.get('model_name', 'unknown')
        task_type = run_result.get('task_type', '')
        metrics = run_result.get('metrics', {})
        training_time = run_result.get('training_time', 0)
        leaderboard = run_result.get('results', {}).get('leaderboard', [])
        stats = get_system_stats()

        print(f"\n{'═'*72}")
        print(f"  [FAST] AutoML Run Complete")
        print(f"{'═'*72}")
        print(f"  Task:          {task_type}")
        print(f"  Best Model:    {model_name}")
        print(f"  Training Time: {training_time:.1f}s")
        print(f"  CPU: {stats['cpu_percent']:.0f}%  RAM: {stats['ram_used_gb']:.1f}/{stats['ram_total_gb']:.1f}GB", end='')
        if stats['gpu_available']:
            print(f"  GPU: {stats['gpu_name'][:20]}  VRAM: {stats['vram_used_gb']:.1f}/{stats['vram_total_gb']:.1f}GB")
        else:
            print()
        print(f"{'─'*72}")
        if metrics:
            print(f"  {'Metric':<22} {'Value':>12}")
            print(f"  {'─'*36}")
            for k, v in metrics.items():
                val = f"{v:.6f}" if isinstance(v, float) else str(v)
                print(f"  {k:<22} {val:>12}")
        if leaderboard:
            print(f"\n  {'#':<4} {'Model':<30} {'CV Mean':>10} {'CV Std':>8}")
            print(f"  {'─'*56}")
            for i, row in enumerate(leaderboard[:8]):
                mark = '*' if i == 0 else ' '
                print(f"  {mark}{i+1:<3} {row.get('model',''):<30} {row.get('cv_mean',0):>10.4f} {row.get('cv_std',0):>8.4f}")
        print(f"{'═'*72}\n")


# ==================== QUICK LAUNCH FUNCTION ====================

def launch_dashboard(run_result: Dict[str, Any],
                     metrics_df: Optional[Any] = None,
                     output_dir: str = './automl_outputs/dashboard',
                     open_browser: bool = True) -> str:
    """
    Quick function to generate and optionally open the dashboard.
    Args:
        run_result: state dict from AutoMLOrchestrator
        metrics_df: optional pd.DataFrame from TrainingMonitor
        output_dir: where to save the HTML
        open_browser: if True, auto-opens in default browser
    Returns:
        Path to the HTML dashboard
    """
    dashboard = UnifiedDashboard(output_dir)
    path = dashboard.generate_html_dashboard(run_result, metrics_df)
    dashboard.print_terminal_summary(run_result)

    if open_browser and path:
        import webbrowser
        try:
            webbrowser.open(f'file:///{path.replace(chr(92), "/")}')
        except Exception:
            pass

    return path
