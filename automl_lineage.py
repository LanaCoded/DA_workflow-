"""
automl_lineage.py — Data Lineage & Provenance Tracker
======================================================
Always-on, fault-tolerant observability module.
Intercepts every AutoMLState mutation between pipeline nodes via
a lightweight decorator and serialises the full provenance graph
on both normal completion AND on crash.

Zero optional dependencies — stdlib only (threading, atexit, sys,
itertools, uuid) + plotly (already required by the project).
"""

from __future__ import annotations

import atexit
import datetime
import functools
import itertools
import json
import sys
import threading
import traceback
import uuid
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import logging

logger = logging.getLogger("AutoML")

# ─────────────────────────────────────────────────────────────────────────────
# Enums & Dataclasses
# ─────────────────────────────────────────────────────────────────────────────

class NodeStatus(str, Enum):
    PENDING   = "pending"
    RUNNING   = "running"
    COMPLETED = "completed"
    FAILED    = "failed"
    SKIPPED   = "skipped"


@dataclass
class LineageEvent:
    """Atomic record of a single AutoMLState field mutation."""
    seq: int
    timestamp: str
    node_name: str
    field: str
    before_repr: str
    after_repr: str
    delta_summary: Optional[str] = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class LineageNode:
    """One pipeline stage in the provenance graph."""
    name: str
    display_label: str
    status: NodeStatus = NodeStatus.PENDING
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    duration_s: Optional[float] = None
    events: List[LineageEvent] = field(default_factory=list)
    error_type: Optional[str] = None
    error_message: Optional[str] = None
    input_shape: Optional[tuple] = None
    output_shape: Optional[tuple] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["status"] = self.status.value
        d["events"] = [e.to_dict() for e in self.events]
        return d


@dataclass
class LineageGraph:
    """Full provenance record for one pipeline run."""
    run_id: str
    started_at: str
    completed_at: Optional[str] = None
    status: str = "running"           # "completed" | "failed" | "interrupted"
    task_type: Optional[str] = None
    source_path: Optional[str] = None
    nodes: List[LineageNode] = field(default_factory=list)
    edges: List[Tuple[str, str]] = field(default_factory=list)
    crash_node: Optional[str] = None
    total_events: int = 0

    def to_dict(self) -> dict:
        return {
            "run_id": self.run_id,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "status": self.status,
            "task_type": self.task_type,
            "source_path": self.source_path,
            "nodes": [n.to_dict() for n in self.nodes],
            "edges": list(self.edges),
            "crash_node": self.crash_node,
            "total_events": self.total_events,
        }


# ─────────────────────────────────────────────────────────────────────────────
# State Diff Helpers
# ─────────────────────────────────────────────────────────────────────────────

_MAX_REPR = 300


def _safe_repr(val: Any, max_len: int = _MAX_REPR) -> str:
    try:
        r = repr(val)
    except Exception:
        r = f"<{type(val).__name__}>"
    return r[:max_len] + "…" if len(r) > max_len else r


def _delta_summary(fname: str, before: Any, after: Any) -> Optional[str]:
    """Human-readable change description."""
    try:
        import numpy as np  # optional — only imported if needed
        import pandas as pd

        if isinstance(after, pd.DataFrame):
            b_shape = getattr(before, "shape", None) if before is not None else None
            added   = set(after.columns) - (set(before.columns) if hasattr(before, "columns") else set())
            removed = (set(before.columns) if hasattr(before, "columns") else set()) - set(after.columns)
            parts = [f"shape {b_shape}→{after.shape}"]
            if added:   parts.append(f"+cols:{list(added)[:5]}")
            if removed: parts.append(f"-cols:{list(removed)[:5]}")
            return " | ".join(parts)

        if isinstance(after, np.ndarray):
            b_shape = getattr(before, "shape", None)
            b_dtype = getattr(before, "dtype", None)
            return f"shape {b_shape}→{after.shape} | dtype {b_dtype}→{after.dtype}"

    except ImportError:
        pass

    if isinstance(after, dict) and isinstance(before, dict):
        added = {k: after[k] for k in after if k not in before}
        changed = {k: (before[k], after[k]) for k in after if k in before and before[k] != after[k]}
        parts = []
        if added:   parts.append(f"+{list(added.keys())[:4]}")
        if changed: parts.append(f"~{list(changed.keys())[:4]}")
        return " | ".join(parts) or None

    if isinstance(after, list):
        return f"len {len(before) if isinstance(before, list) else '?'}→{len(after)}"

    # scalar / string
    before_str = _safe_repr(before, 80)
    after_str  = _safe_repr(after, 80)
    if before_str != after_str:
        return f"{before_str} → {after_str}"
    return None


def _diff_states(
    before: dict,
    after: dict,
    node_name: str,
    seq_counter: itertools.count,
) -> List[LineageEvent]:
    """Compare two state dicts and return one LineageEvent per changed field."""
    events: List[LineageEvent] = []
    all_keys = set(before.keys()) | set(after.keys())

    for key in sorted(all_keys):
        bval = before.get(key)
        aval = after.get(key)

        # Skip unchanged
        try:
            import numpy as np
            import pandas as pd
            if isinstance(aval, pd.DataFrame) and isinstance(bval, pd.DataFrame):
                if aval.shape == bval.shape and list(aval.columns) == list(bval.columns):
                    continue
            elif isinstance(aval, np.ndarray) and isinstance(bval, np.ndarray):
                if aval.shape == bval.shape and aval.dtype == bval.dtype:
                    continue
            else:
                if bval is aval or bval == aval:
                    continue
        except Exception:
            if bval is aval:
                continue

        events.append(LineageEvent(
            seq=next(seq_counter),
            timestamp=datetime.datetime.utcnow().isoformat(),
            node_name=node_name,
            field=key,
            before_repr=_safe_repr(bval),
            after_repr=_safe_repr(aval),
            delta_summary=_delta_summary(key, bval, aval),
        ))
    return events


def _shallow_meta_copy(state: dict) -> dict:
    """
    Copy only lightweight metadata fields (str, int, float, list of str, None).
    Avoids deep-copying large DataFrames or numpy arrays.
    """
    lightweight = {}
    for k, v in state.items():
        if v is None or isinstance(v, (str, int, float, bool)):
            lightweight[k] = v
        elif isinstance(v, list) and all(isinstance(i, str) for i in v):
            lightweight[k] = list(v)
        elif isinstance(v, dict):
            try:
                lightweight[k] = dict(v)
            except Exception:
                lightweight[k] = None
        else:
            # Store type name as proxy for large objects
            lightweight[k] = f"<{type(v).__name__}>"
    return lightweight


# ─────────────────────────────────────────────────────────────────────────────
# LineageTracker
# ─────────────────────────────────────────────────────────────────────────────

class LineageTracker:
    """
    Always-on observability module.

    Usage:
        tracker = LineageTracker(output_dir="./automl_outputs/lineage")
        # then wrap node functions with track_node(tracker, label)(fn)

    On crash: sys.excepthook fires serialize() + render_flowchart()
    On Ctrl+C / exit: atexit fires the same
    On SIGKILL: lineage_events.jsonl has partial record (written per-event)
    """

    def __init__(
        self,
        output_dir: str = "./automl_outputs/lineage",
        max_repr_len: int = 300,
    ):
        self._run_id = (
            f"run_{datetime.datetime.utcnow().strftime('%Y%m%d_%H%M%S')}"
            f"_{uuid.uuid4().hex[:6]}"
        )
        self.output_dir = Path(output_dir) / self._run_id
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self._max_repr = max_repr_len
        self._graph = LineageGraph(
            run_id=self._run_id,
            started_at=datetime.datetime.utcnow().isoformat(),
        )
        self._node_map: Dict[str, LineageNode] = {}
        self._edge_list: List[Tuple[str, str]] = []
        self._prev_node: Optional[str] = None
        self._current_node: Optional[str] = None
        self._seq = itertools.count()
        self._lock = threading.Lock()

        # Streaming event log — always written per-event for SIGKILL resilience
        self._jsonl_handle = open(self.output_dir / "lineage_events.jsonl", "w", encoding="utf-8")

        # Register crash & exit handlers
        self._original_excepthook = sys.excepthook
        sys.excepthook = self._on_uncaught_exception
        atexit.register(self._on_exit)

        logger.info(f"[LINEAGE] Tracker started — run_id: {self._run_id}")

    # ── Node lifecycle ─────────────────────────────────────────────────────

    def begin_node(
        self,
        node_name: str,
        display_label: str,
        input_state: dict,
    ) -> None:
        with self._lock:
            node = LineageNode(
                name=node_name,
                display_label=display_label,
                status=NodeStatus.RUNNING,
                started_at=datetime.datetime.utcnow().isoformat(),
            )
            # Record input shape if X_train present
            xt = input_state.get("X_train")
            if xt is not None and hasattr(xt, "shape"):
                node.input_shape = tuple(xt.shape)

            self._node_map[node_name] = node
            self._graph.nodes.append(node)

            # Track edge from previous node
            if self._prev_node and self._prev_node != node_name:
                edge = (self._prev_node, node_name)
                self._edge_list.append(edge)
                self._graph.edges.append(edge)

            self._current_node = node_name
            logger.debug(f"[LINEAGE] → {node_name}")

    def end_node(self, node_name: str, output_state: dict) -> None:
        with self._lock:
            node = self._node_map.get(node_name)
            if node is None:
                return
            now = datetime.datetime.utcnow()
            node.status = NodeStatus.COMPLETED
            node.completed_at = now.isoformat()
            if node.started_at:
                started = datetime.datetime.fromisoformat(node.started_at)
                node.duration_s = (now - started).total_seconds()

            # Record output shape
            xt = output_state.get("X_train")
            if xt is not None and hasattr(xt, "shape"):
                node.output_shape = tuple(xt.shape)

            self._prev_node = node_name
            self._current_node = None
            logger.debug(f"[LINEAGE] ✓ {node_name} ({node.duration_s:.2f}s)")

    def record_events(self, node_name: str, events: List[LineageEvent]) -> None:
        """Attach diff events to a node and write them to the streaming JSONL."""
        with self._lock:
            node = self._node_map.get(node_name)
            if node:
                node.events.extend(events)
            self._graph.total_events += len(events)
            for ev in events:
                line = json.dumps(ev.to_dict()) + "\n"
                self._jsonl_handle.write(line)
                self._jsonl_handle.flush()

    def fail_node(self, node_name: str, exc: Exception) -> None:
        with self._lock:
            node = self._node_map.get(node_name)
            if node is None:
                # Node was never begin_node'd (crash in wrapper before begin)
                node = LineageNode(
                    name=node_name,
                    display_label=node_name.replace("_", " ").title(),
                    status=NodeStatus.FAILED,
                )
                self._node_map[node_name] = node
                self._graph.nodes.append(node)
            now = datetime.datetime.utcnow()
            node.status = NodeStatus.FAILED
            node.completed_at = now.isoformat()
            node.error_type = type(exc).__name__
            node.error_message = "".join(
                traceback.format_exception(type(exc), exc, exc.__traceback__)
            )[:2000]
            self._graph.crash_node = node_name
            logger.error(f"[LINEAGE] ✗ {node_name}: {type(exc).__name__}: {exc}")

    def skip_node(self, node_name: str, display_label: str, reason: str = "") -> None:
        with self._lock:
            node = LineageNode(
                name=node_name,
                display_label=display_label,
                status=NodeStatus.SKIPPED,
                metadata={"skip_reason": reason},
            )
            self._node_map[node_name] = node
            self._graph.nodes.append(node)
            logger.debug(f"[LINEAGE] ⏭ {node_name} skipped — {reason}")

    def close(self) -> None:
        """Close open files/handles."""
        with self._lock:
            if hasattr(self, "_jsonl_handle") and self._jsonl_handle is not None:
                try:
                    self._jsonl_handle.close()
                except Exception:
                    pass
                self._jsonl_handle = None

    def finalise(self) -> Dict[str, str]:
        """Called on successful pipeline completion."""
        with self._lock:
            self._graph.status = "completed"
            self._graph.completed_at = datetime.datetime.utcnow().isoformat()
        paths = self.serialize()
        paths.update(self.render_flowchart())
        self.close()
        logger.info(f"[LINEAGE] Run complete — outputs at {self.output_dir}")
        return paths

    # ── Crash / exit handlers ──────────────────────────────────────────────

    def _on_uncaught_exception(self, exc_type, exc_value, exc_tb) -> None:
        node = self._current_node or "unknown"
        try:
            self.fail_node(node, exc_value if exc_value else RuntimeError(str(exc_type)))
            self._graph.status = "failed"
            self._graph.completed_at = datetime.datetime.utcnow().isoformat()
            self.serialize()
            self.render_flowchart()
            self.close()
            logger.error(
                f"[LINEAGE] Crash serialised at node '{node}' → {self.output_dir}"
            )
        except Exception:
            pass  # never let lineage crash shadow the original error
        self._original_excepthook(exc_type, exc_value, exc_tb)

    def _on_exit(self) -> None:
        if self._graph.status == "running":
            self._graph.status = "interrupted"
            self._graph.completed_at = datetime.datetime.utcnow().isoformat()
            try:
                self.serialize()
                self.render_flowchart()
            except Exception:
                pass
        self.close()

    # ── Serialisation ──────────────────────────────────────────────────────

    def serialize(self) -> Dict[str, str]:
        path = self.output_dir / "lineage_graph.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self._graph.to_dict(), f, indent=2, default=str)
        return {"json": str(path)}

    @classmethod
    def load(cls, json_path: str) -> LineageGraph:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        g = LineageGraph(run_id=data["run_id"], started_at=data["started_at"])
        g.completed_at  = data.get("completed_at")
        g.status        = data.get("status", "unknown")
        g.task_type     = data.get("task_type")
        g.source_path   = data.get("source_path")
        g.crash_node    = data.get("crash_node")
        g.total_events  = data.get("total_events", 0)
        g.edges         = [tuple(e) for e in data.get("edges", [])]
        for nd in data.get("nodes", []):
            node = LineageNode(
                name=nd["name"],
                display_label=nd.get("display_label", nd["name"]),
                status=NodeStatus(nd.get("status", "pending")),
                started_at=nd.get("started_at"),
                completed_at=nd.get("completed_at"),
                duration_s=nd.get("duration_s"),
                error_type=nd.get("error_type"),
                error_message=nd.get("error_message"),
                input_shape=tuple(nd["input_shape"]) if nd.get("input_shape") else None,
                output_shape=tuple(nd["output_shape"]) if nd.get("output_shape") else None,
                metadata=nd.get("metadata", {}),
            )
            for ev in nd.get("events", []):
                node.events.append(LineageEvent(**ev))
            g.nodes.append(node)
        return g

    # ── Flowchart generation ───────────────────────────────────────────────

    def render_flowchart(self) -> Dict[str, str]:
        paths: Dict[str, str] = {}
        paths["mermaid"] = self._render_mermaid()
        paths["plotly"]  = self._render_plotly()
        paths["report"]  = self._render_markdown_report()
        return paths

    # ── STATUS COLOUR MAP ──────────────────────────────────────────────────
    _STATUS_COLOURS = {
        NodeStatus.COMPLETED: "#2d8a4e",
        NodeStatus.FAILED:    "#c0392b",
        NodeStatus.SKIPPED:   "#7f8c8d",
        NodeStatus.RUNNING:   "#2471a3",
        NodeStatus.PENDING:   "#bdc3c7",
    }
    _STATUS_ICONS = {
        NodeStatus.COMPLETED: "✅",
        NodeStatus.FAILED:    "❌",
        NodeStatus.SKIPPED:   "⏭",
        NodeStatus.RUNNING:   "▶",
        NodeStatus.PENDING:   "⏳",
    }

    def _render_mermaid(self) -> str:
        lines: List[str] = ["flowchart TD"]
        id_map: Dict[str, str] = {}

        for i, node in enumerate(self._graph.nodes):
            nid = f"N{i}"
            id_map[node.name] = nid
            icon  = self._STATUS_ICONS.get(node.status, "")
            label = node.display_label
            dur   = f"\\n{node.duration_s:.2f}s" if node.duration_s else ""
            err   = ""
            if node.status == NodeStatus.FAILED and node.error_type:
                short_err = (node.error_message or "")[:120].replace('"', "'").replace("\n", " ")
                err = f"\\n{node.error_type}: {short_err}"
            in_s  = f"\\nin:{node.input_shape}" if node.input_shape else ""
            out_s = f"\\nout:{node.output_shape}" if node.output_shape else ""
            full_label = f"{icon} {label}{dur}{in_s}{out_s}{err}"
            lines.append(f'    {nid}["{full_label}"]')

        for src, dst in self._graph.edges:
            if src in id_map and dst in id_map:
                lines.append(f"    {id_map[src]} --> {id_map[dst]}")

        for i, node in enumerate(self._graph.nodes):
            nid = id_map[node.name]
            colour = self._STATUS_COLOURS.get(node.status, "#bdc3c7")
            if node.status == NodeStatus.FAILED:
                lines.append(
                    f"    style {nid} fill:{colour},color:#fff,"
                    f"stroke:#7b241c,stroke-width:3px"
                )
            else:
                lines.append(f"    style {nid} fill:{colour},color:#fff")

        mmd_text = "\n".join(lines)
        path = self.output_dir / "lineage_flowchart.mmd"
        path.write_text(mmd_text, encoding="utf-8")
        return str(path)

    def _render_plotly(self) -> str:
        try:
            import plotly.graph_objects as go

            nodes = self._graph.nodes
            if not nodes:
                raise ValueError("No nodes to render")

            # Layout: nodes left-to-right in execution order
            # Branch nodes (parallel training) in separate vertical lanes
            LANE_Y: Dict[str, float] = {
                "train_ml_model": 0.2,
                "train_dl_model": 0.5,
                "train_timeseries_model": 0.7,
                "train_nlp_model": 0.9,
            }
            x_positions: List[float] = []
            y_positions: List[float] = []
            main_x = 0.0
            for i, node in enumerate(nodes):
                y = LANE_Y.get(node.name, 0.5)
                x_positions.append(main_x)
                y_positions.append(y)
                if node.name not in LANE_Y:
                    main_x += 1.0
                elif i > 0 and nodes[i - 1].name not in LANE_Y:
                    pass  # keep same x for parallel lane start

            colours = [
                self._STATUS_COLOURS.get(n.status, "#bdc3c7") for n in nodes
            ]
            hover_texts = []
            for node in nodes:
                events_str = "<br>".join(
                    f"  {ev.field}: {ev.delta_summary or ev.after_repr[:80]}"
                    for ev in node.events[:10]
                ) or "No state changes"
                err_str = ""
                if node.error_type:
                    err_str = f"<br><b>ERROR:</b> {node.error_type}<br>{(node.error_message or '')[:300]}"
                hover_texts.append(
                    f"<b>{node.display_label}</b><br>"
                    f"Status: {node.status.value}<br>"
                    f"Duration: {node.duration_s:.2f}s<br>"
                    f"Input: {node.input_shape}<br>"
                    f"Output: {node.output_shape}<br>"
                    f"Events:<br>{events_str}"
                    f"{err_str}"
                )

            name_to_idx = {n.name: i for i, n in enumerate(nodes)}

            # Edge traces
            edge_traces = []
            for src, dst in self._graph.edges:
                si = name_to_idx.get(src)
                di = name_to_idx.get(dst)
                if si is None or di is None:
                    continue
                edge_traces.append(go.Scatter(
                    x=[x_positions[si], x_positions[di], None],
                    y=[y_positions[si], y_positions[di], None],
                    mode="lines",
                    line=dict(color="#4a5568", width=2),
                    hoverinfo="none",
                    showlegend=False,
                ))

            # Node trace
            node_trace = go.Scatter(
                x=x_positions,
                y=y_positions,
                mode="markers+text",
                marker=dict(
                    size=40,
                    color=colours,
                    line=dict(width=2, color="#1a202c"),
                    symbol="square",
                ),
                text=[
                    f"{self._STATUS_ICONS.get(n.status,'')} {n.display_label[:20]}"
                    for n in nodes
                ],
                textposition="bottom center",
                hovertext=hover_texts,
                hoverinfo="text",
                textfont=dict(size=10, color="#f8fafc"),
                showlegend=False,
            )

            # Gantt timeline bar
            gantt_traces = []
            for i, node in enumerate(nodes):
                if node.duration_s and node.duration_s > 0:
                    gantt_traces.append(go.Bar(
                        x=[node.duration_s],
                        y=[node.display_label],
                        orientation="h",
                        marker_color=self._STATUS_COLOURS.get(node.status, "#bdc3c7"),
                        showlegend=False,
                        hovertemplate=f"{node.display_label}: {node.duration_s:.2f}s<extra></extra>",
                    ))

            # Compose figure
            from plotly.subplots import make_subplots
            fig = make_subplots(
                rows=2, cols=1,
                row_heights=[0.7, 0.3],
                subplot_titles=["Pipeline Flow", "Duration Timeline (s)"],
                vertical_spacing=0.1,
            )
            for et in edge_traces:
                fig.add_trace(et, row=1, col=1)
            fig.add_trace(node_trace, row=1, col=1)
            for gt in gantt_traces:
                fig.add_trace(gt, row=2, col=1)

            # Inject pulsing red border for failed node via CSS
            failed_css = ""
            for node in nodes:
                if node.status == NodeStatus.FAILED:
                    failed_css = """
                    <style>
                    @keyframes pulse-red {
                        0%   { box-shadow: 0 0 0 0 rgba(192,57,43,0.7); }
                        70%  { box-shadow: 0 0 0 15px rgba(192,57,43,0); }
                        100% { box-shadow: 0 0 0 0 rgba(192,57,43,0); }
                    }
                    .failed-node { animation: pulse-red 2s infinite; }
                    </style>
                    """
                    break

            title = (
                f"DA_workflow Lineage — {self._graph.run_id} "
                f"[{self._graph.status.upper()}]"
            )
            if self._graph.crash_node:
                title += f"  ❌ crash@{self._graph.crash_node}"

            fig.update_layout(
                title=title,
                template="plotly_dark",
                paper_bgcolor="#0f172a",
                plot_bgcolor="#1e293b",
                font=dict(family="Inter, sans-serif", color="#f1f5f9"),
                height=800,
                margin=dict(l=40, r=40, t=60, b=40),
                xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            )

            html_path = self.output_dir / "lineage_flowchart.html"
            html_content = fig.to_html(
                full_html=True,
                include_plotlyjs="cdn",
            )
            if failed_css:
                html_content = html_content.replace("</head>", failed_css + "</head>")
            html_path.write_text(html_content, encoding="utf-8")
            return str(html_path)

        except Exception as e:
            logger.warning(f"[LINEAGE] Plotly render failed: {e}")
            return ""

    def _render_markdown_report(self) -> str:
        g = self._graph
        lines = [
            "# Data Lineage Report",
            f"**Run ID:** {g.run_id}  ",
            f"**Status:** {'❌ FAILED' if g.status == 'failed' else '✅ COMPLETED' if g.status == 'completed' else '⚠️ ' + g.status.upper()}  ",
        ]
        if g.task_type:
            lines.append(f"**Task:** {g.task_type}  ")
        if g.source_path:
            lines.append(f"**Source:** {g.source_path}  ")
        lines.append("")
        lines.append("## Provenance Chain")
        lines.append("")
        lines.append("| Step | Node | Status | Duration | Input Shape | Output Shape | Events |")
        lines.append("|---|---|---|---|---|---|---|")
        for i, node in enumerate(g.nodes, 1):
            icon = self._STATUS_ICONS.get(node.status, "")
            dur  = f"{node.duration_s:.2f}s" if node.duration_s else "—"
            lines.append(
                f"| {i} | **{node.display_label}** | {icon} {node.status.value} "
                f"| {dur} | {node.input_shape or '—'} "
                f"| {node.output_shape or '—'} | {len(node.events)} |"
            )
        lines.append("")

        if g.crash_node:
            crashed = self._node_map.get(g.crash_node)
            if crashed:
                lines += [
                    "## Crash Details",
                    f"**Node:** `{crashed.name}`  ",
                    f"**Exception:** `{crashed.error_type}`  ",
                    "```",
                    (crashed.error_message or "")[:800],
                    "```",
                    "",
                ]

        lines.append(f"## State Mutations Captured ({g.total_events} events)")
        lines.append("")
        for node in g.nodes:
            if not node.events:
                continue
            lines.append(f"### Node: {node.display_label} ({len(node.events)} events)")
            for ev in node.events[:20]:
                delta = ev.delta_summary or ev.after_repr[:100]
                lines.append(f"- `{ev.field}`: {delta}")
            lines.append("")

        md_path = self.output_dir / "lineage_report.md"
        md_path.write_text("\n".join(lines), encoding="utf-8")
        return str(md_path)

    @property
    def run_id(self) -> str:
        return self._run_id

    @property
    def graph(self) -> LineageGraph:
        return self._graph


# ─────────────────────────────────────────────────────────────────────────────
# Decorator
# ─────────────────────────────────────────────────────────────────────────────

def track_node(tracker: LineageTracker, display_label: str = ""):
    """
    Decorator factory. Wraps any LangGraph node function:
        state_out = node_fn(state_in)
    to transparently record begin / diff / end / fail events.
    """
    def decorator(fn):
        @functools.wraps(fn)
        def wrapper(state: dict) -> dict:
            name  = fn.__name__
            label = display_label or name.replace("_", " ").title()

            state_before = _shallow_meta_copy(state)
            tracker.begin_node(name, label, state)
            try:
                result = fn(state)
                tracker.end_node(name, result)
                # Diff and record events
                events = _diff_states(
                    state_before,
                    _shallow_meta_copy(result),
                    name,
                    tracker._seq,
                )
                if events:
                    tracker.record_events(name, events)
                return result
            except Exception as exc:
                tracker.fail_node(name, exc)
                raise
        return wrapper
    return decorator


# ─────────────────────────────────────────────────────────────────────────────
# Post-mortem CLI  (python -m automl_lineage postmortem <json_path>)
# ─────────────────────────────────────────────────────────────────────────────

def _postmortem_cli() -> None:
    import argparse
    parser = argparse.ArgumentParser(
        description="Re-render lineage flowchart from a saved JSON."
    )
    parser.add_argument("json_path", help="Path to lineage_graph.json")
    args = parser.parse_args(sys.argv[2:])

    json_path = Path(args.json_path)
    if not json_path.exists():
        print(f"[LINEAGE] File not found: {json_path}", file=sys.stderr)
        sys.exit(1)

    graph = LineageTracker.load(str(json_path))

    # Build a minimal tracker to render
    tracker = LineageTracker.__new__(LineageTracker)
    tracker._run_id = graph.run_id
    tracker.output_dir = json_path.parent
    tracker._graph = graph
    tracker._node_map = {n.name: n for n in graph.nodes}
    tracker._edge_list = list(graph.edges)
    tracker._seq = itertools.count(graph.total_events)
    tracker._lock = threading.Lock()
    tracker._jsonl_handle = open(os.devnull, "w")  # no-op handle

    paths = tracker.render_flowchart()
    print(f"[LINEAGE] Crash node: {graph.crash_node or 'none'}")
    print(f"[LINEAGE] {graph.total_events} events captured")
    for fmt, p in paths.items():
        print(f"[LINEAGE] {fmt}: {p}")
    sys.exit(0)


if __name__ == "__main__":
    import os
    if len(sys.argv) >= 2 and sys.argv[1] == "postmortem":
        _postmortem_cli()
    else:
        print("Usage: python -m automl_lineage postmortem <lineage_graph.json>")
