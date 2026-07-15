"""
automl_planner.py — Orchestrator Execution Planner
===================================================
Generates a human-readable, structured execution plan before any
training begins. Displays it on the console and saves it as both
plan.md and plan.json.

No external dependencies beyond stdlib + Rich (falls back gracefully).
"""

from __future__ import annotations

import datetime
import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("AutoML")

# Rich for pretty console output (optional — degrades to plain print)
try:
    from rich.console import Console
    from rich.panel import Panel
    from rich.table import Table
    from rich import box
    HAS_RICH = True
    _console = Console()
except ImportError:
    HAS_RICH = False


# ─────────────────────────────────────────────────────────────────────────────
# ExecutionPlan dataclass
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class ExecutionPlan:
    task_type: str
    inferred_from: str                  # "user description" | "auto-detected" | "groq-inferred"
    dataset_summary: Dict[str, Any]     # {path, rows, cols, size_mb, format}
    eda_steps: List[str]                # tools the EDA agent will run
    preprocessing_steps: List[str]      # imputation, encoding, scaling
    models_to_train: List[Dict]         # [{name, rationale, estimated_time}]
    hpo_plan: Optional[Dict] = None     # {method, n_trials, scoring}
    export_formats: List[str] = field(default_factory=lambda: ["joblib"])
    estimated_total_time: str = "unknown"
    inspection_enabled: bool = True
    inspection_target: Optional[str] = None  # "roc_auc ≥ 0.85 (SOTA)"
    warnings: List[str] = field(default_factory=list)
    generated_at: str = field(
        default_factory=lambda: datetime.datetime.now().isoformat()
    )

    def to_dict(self) -> dict:
        return asdict(self)


# ─────────────────────────────────────────────────────────────────────────────
# OrchestratorPlanner
# ─────────────────────────────────────────────────────────────────────────────

class OrchestratorPlanner:
    """
    Generates, displays, and saves the execution plan.

    Usage:
        planner = OrchestratorPlanner(output_dir="./automl_outputs/plans")
        plan = planner.generate_plan(...)
        planner.display_plan(plan)
        planner.save_plan(plan)
        planner.confirm(plan, interactive=True)
    """

    def __init__(self, output_dir: str = "./automl_outputs/plans"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    # ── Plan generation ───────────────────────────────────────────────────

    def generate_plan(
        self,
        source_path: str,
        task_description: str,
        profile: Any,                       # DatasetProfile
        recommendations: List[Any],         # List[ModelRecommendation]
        budget: str = "medium",
        include_eda: bool = True,
        eda_mode: str = "full",
        include_hpo: bool = True,
        hpo_method: str = "optuna",
        hpo_trials: int = 50,
        export_formats: Optional[List[str]] = None,
        include_inspection: bool = True,
        sota_reference: Optional[str] = None,
        inferred_from: str = "auto-detected",
    ) -> ExecutionPlan:
        """Build an ExecutionPlan from current pipeline state."""
        if export_formats is None:
            export_formats = ["joblib"]

        # Dataset summary
        p = Path(source_path) if source_path != "dataframe" else None
        ds_summary: Dict[str, Any] = {
            "path": source_path,
            "rows": getattr(profile, "n_samples", "?"),
            "cols": getattr(profile, "n_features", "?"),
            "size_mb": round(p.stat().st_size / 1e6, 2) if p and p.exists() else "?",
            "format": p.suffix.lower() if p else "dataframe",
            "complexity": getattr(profile, "complexity", {}).value
                          if hasattr(getattr(profile, "complexity", None), "value")
                          else str(getattr(profile, "complexity", "?")),
        }

        # EDA steps
        eda_steps: List[str] = []
        if include_eda:
            eda_steps = self._plan_eda_steps(profile, eda_mode)

        # Preprocessing steps
        preproc_steps = self._plan_preprocessing(profile)

        # Models
        model_list = [
            {
                "name": r.name,
                "category": r.category.value if hasattr(r.category, "value") else str(r.category),
                "rationale": r.rationale,
                "estimated_time": r.estimated_training_time,
                "library": r.library,
            }
            for r in recommendations
        ]

        # HPO plan
        hpo_plan = None
        if include_hpo and recommendations:
            primary_metric = self._primary_metric(getattr(profile, "task_type", None)
                                                   or task_description)
            hpo_plan = {
                "method": hpo_method,
                "n_trials": hpo_trials,
                "scoring": primary_metric,
                "target_model": "best from training step",
            }

        # Estimate time
        estimated_time = self._estimate_time(
            eda_steps, model_list, hpo_plan, budget
        )

        # Warnings
        warnings = self._collect_warnings(profile)

        # SOTA inspection reference
        inspection_target = sota_reference

        plan = ExecutionPlan(
            task_type=str(getattr(profile, "task_type", task_description)),
            inferred_from=inferred_from,
            dataset_summary=ds_summary,
            eda_steps=eda_steps,
            preprocessing_steps=preproc_steps,
            models_to_train=model_list,
            hpo_plan=hpo_plan,
            export_formats=export_formats,
            estimated_total_time=estimated_time,
            inspection_enabled=include_inspection,
            inspection_target=inspection_target,
            warnings=warnings,
        )
        return plan

    # ── Display ───────────────────────────────────────────────────────────

    def display_plan(self, plan: ExecutionPlan) -> None:
        """Pretty-print plan to console (Rich if available, else plain text)."""
        if HAS_RICH:
            self._display_rich(plan)
        else:
            self._display_plain(plan)

    def _display_rich(self, plan: ExecutionPlan) -> None:
        _console.rule("[bold cyan]AutoML Execution Plan[/bold cyan]")

        # Header info
        ds = plan.dataset_summary
        _console.print(
            f"[bold]Task:[/bold]     {plan.task_type}\n"
            f"[bold]Inferred:[/bold] {plan.inferred_from}\n"
            f"[bold]Dataset:[/bold]  {ds.get('path','?')}  "
            f"({ds.get('rows','?'):,} rows × {ds.get('cols','?')} cols, "
            f"{ds.get('size_mb','?')} MB)\n"
            f"[bold]Budget:[/bold]   {plan.hpo_plan and plan.hpo_plan.get('method','') or 'no HPO'}\n"
            f"[bold]Export:[/bold]   {', '.join(plan.export_formats)}"
        )

        # Warnings
        for w in plan.warnings:
            _console.print(f"  [yellow]⚠ {w}[/yellow]")

        # EDA
        if plan.eda_steps:
            _console.print("\n[bold green]Step 1 — EDA Agent Analysis[/bold green]")
            for s in plan.eda_steps:
                _console.print(f"  • {s}")

        # Preprocessing
        _console.print("\n[bold green]Step 2 — Preprocessing[/bold green]")
        for s in plan.preprocessing_steps:
            _console.print(f"  • {s}")

        # Models table
        _console.print(
            f"\n[bold green]Step 3 — Train {len(plan.models_to_train)} Models[/bold green]"
        )
        tbl = Table(box=box.SIMPLE, show_header=True, header_style="bold magenta")
        tbl.add_column("#", style="dim", width=3)
        tbl.add_column("Model")
        tbl.add_column("Category")
        tbl.add_column("Est. Time")
        for i, m in enumerate(plan.models_to_train, 1):
            tbl.add_row(str(i), m["name"], m["category"], m["estimated_time"])
        _console.print(tbl)

        # HPO
        if plan.hpo_plan:
            hp = plan.hpo_plan
            _console.print(
                f"\n[bold green]Step 4 — HPO[/bold green] "
                f"({hp['method'].upper()}, {hp['n_trials']} trials, "
                f"scoring: {hp['scoring']})"
            )

        # Export + Inspection
        _console.print(
            f"\n[bold green]Step 5 — Export[/bold green]: "
            + ", ".join(plan.export_formats)
        )
        if plan.inspection_enabled:
            ref = f" (ref: {plan.inspection_target})" if plan.inspection_target else ""
            _console.print(f"[bold green]Step 6 — Model Inspection[/bold green]{ref}")

        _console.print(
            f"\n[bold cyan]Estimated Total: {plan.estimated_total_time}[/bold cyan]"
        )
        _console.rule()

    def _display_plain(self, plan: ExecutionPlan) -> None:
        sep = "=" * 62
        print(f"\n{sep}")
        print("  AUTOML EXECUTION PLAN")
        ds = plan.dataset_summary
        print(f"  Task:    {plan.task_type}")
        print(f"  Dataset: {ds.get('path','?')}  "
              f"({ds.get('rows','?')} rows, {ds.get('cols','?')} cols)")
        print(sep)
        for w in plan.warnings:
            print(f"  ⚠  {w}")
        if plan.eda_steps:
            print("  STEP 1 — EDA Agent")
            for s in plan.eda_steps:
                print(f"    - {s}")
        print("  STEP 2 — Preprocessing")
        for s in plan.preprocessing_steps:
            print(f"    - {s}")
        print(f"  STEP 3 — Train {len(plan.models_to_train)} Models")
        for i, m in enumerate(plan.models_to_train, 1):
            print(f"    {i}. {m['name']:<30} [{m['estimated_time']}]")
        if plan.hpo_plan:
            hp = plan.hpo_plan
            print(f"  STEP 4 — HPO ({hp['method']}, {hp['n_trials']} trials)")
        print(f"  STEP 5 — Export: {', '.join(plan.export_formats)}")
        if plan.inspection_enabled:
            print(f"  STEP 6 — Model Inspection")
        print(f"  Estimated Total: {plan.estimated_total_time}")
        print(f"{sep}\n")

    # ── Save ──────────────────────────────────────────────────────────────

    def save_plan(self, plan: ExecutionPlan) -> Tuple[str, str]:
        """
        Save plan as plan.md and plan.json.
        Returns (md_path, json_path).
        """
        ts   = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        md   = self.output_dir / f"plan_{ts}.md"
        js   = self.output_dir / f"plan_{ts}.json"

        md.write_text(self._render_markdown(plan), encoding="utf-8")
        js.write_text(json.dumps(plan.to_dict(), indent=2, default=str), encoding="utf-8")

        logger.info(f"[PLANNER] Plan saved → {md}")
        return str(md), str(js)

    def _render_markdown(self, plan: ExecutionPlan) -> str:
        ds = plan.dataset_summary
        lines = [
            "# AutoML Execution Plan",
            f"**Generated:** {plan.generated_at}  ",
            f"**Dataset:** {ds.get('path','?')} "
            f"({ds.get('rows','?')} rows × {ds.get('cols','?')} cols, "
            f"{ds.get('size_mb','?')} MB)  ",
            f"**Task:** {plan.task_type} *({plan.inferred_from})*  ",
            f"**Budget:** {plan.hpo_plan and plan.hpo_plan.get('method','') or 'standard'}  ",
            "",
        ]
        if plan.warnings:
            for w in plan.warnings:
                lines.append(f"> ⚠️ **{w}**")
            lines.append("")

        step = 1
        if plan.eda_steps:
            lines += [f"## Step {step} — EDA Agent Analysis", ""]
            for s in plan.eda_steps:
                lines.append(f"- {s}")
            lines.append("")
            step += 1

        lines += [f"## Step {step} — Preprocessing", ""]
        for s in plan.preprocessing_steps:
            lines.append(f"- {s}")
        lines.append("")
        step += 1

        lines += [
            f"## Step {step} — Train {len(plan.models_to_train)} Models",
            "",
            "| # | Model | Category | Est. Time |",
            "|---|---|---|---|",
        ]
        for i, m in enumerate(plan.models_to_train, 1):
            lines.append(
                f"| {i} | {m['name']} | {m['category']} | {m['estimated_time']} |"
            )
        lines.append("")
        step += 1

        if plan.hpo_plan:
            hp = plan.hpo_plan
            lines += [
                f"## Step {step} — HPO ({hp['method'].upper()}, "
                f"{hp['n_trials']} trials)",
                f"**Scoring:** {hp['scoring']} | **Target model:** {hp['target_model']}",
                "",
            ]
            step += 1

        lines += [
            f"## Step {step} — Export",
            f"**Formats:** {', '.join(plan.export_formats)}",
            "",
        ]
        step += 1

        if plan.inspection_enabled:
            ref = f" *(ref: {plan.inspection_target})*" if plan.inspection_target else ""
            lines += [f"## Step {step} — Model Inspection{ref}", ""]

        lines += [
            f"---",
            f"*Estimated total: **{plan.estimated_total_time}***  ",
            "*Press ENTER to proceed or Ctrl+C to cancel.*",
        ]
        return "\n".join(lines)

    # ── Confirmation ──────────────────────────────────────────────────────

    def confirm(self, plan: ExecutionPlan, interactive: bool = True) -> bool:
        """
        If interactive: pause for user confirmation.
        If not: auto-proceed.
        Returns True to proceed, False to cancel.
        """
        if not interactive:
            logger.info("[PLANNER] Interactive=False — auto-proceeding")
            return True
        try:
            input(
                "\n[PLANNER] Press ENTER to start the pipeline, "
                "or Ctrl+C to cancel... "
            )
            return True
        except KeyboardInterrupt:
            logger.info("[PLANNER] User cancelled — pipeline aborted")
            return False

    # ── Helpers ───────────────────────────────────────────────────────────

    def _plan_eda_steps(self, profile: Any, mode: str) -> List[str]:
        steps = ["describe_dataframe", "check_missing_values"]
        if getattr(profile, "class_imbalance_ratio", None):
            steps.append("check_class_balance")
        steps += ["plot_distributions", "plot_correlation_heatmap"]
        if getattr(profile, "has_text_columns", False):
            steps.append("suggest_feature_engineering")
        if mode == "full":
            steps += [
                "detect_outliers",
                "plot_target_relationships",
                "run_pairplot",
                "detect_multicollinearity",
                "feature_importance_quick",
                "data_quality_report",
            ]
        if getattr(profile, "has_datetime_columns", False):
            steps.append("time_series_decompose")
        return steps

    def _plan_preprocessing(self, profile: Any) -> List[str]:
        steps = []
        mp = getattr(profile, "missing_percentage", 0)
        if mp and mp > 0:
            steps.append(
                f"Impute missing values ({mp:.1f}% missing — "
                f"{'median/mode' if mp < 30 else 'iterative imputer'})"
            )
        nc = getattr(profile, "n_categorical_cols", 0)
        if nc:
            steps.append(f"Encode {nc} categorical column(s) (OneHot / Ordinal)")
        nt = getattr(profile, "n_numeric_cols", 0)
        if nt:
            steps.append(f"Scale {nt} numeric column(s) (StandardScaler / RobustScaler)")
        ir = getattr(profile, "class_imbalance_ratio", None)
        if ir and ir > 5:
            steps.append(f"Class imbalance detected ({ir:.1f}:1) — apply class_weight or SMOTE")
        steps.append("Train/val/test split (80/10/10 stratified)")
        return steps or ["Standard preprocessing (impute → encode → scale → split)"]

    def _primary_metric(self, task: Any) -> str:
        task_str = str(task).lower()
        if "regression" in task_str:
            return "r2"
        if "classification" in task_str or "classify" in task_str or "churn" in task_str:
            return "roc_auc"
        if "cluster" in task_str:
            return "silhouette"
        if "forecast" in task_str or "time" in task_str:
            return "neg_mean_absolute_percentage_error"
        if "nlp" in task_str or "text" in task_str:
            return "accuracy"
        return "accuracy"

    def _estimate_time(
        self,
        eda_steps: List[str],
        models: List[Dict],
        hpo_plan: Optional[Dict],
        budget: str,
    ) -> str:
        mins = 0
        if eda_steps:
            mins += 2 if len(eda_steps) > 5 else 0.5
        for m in models:
            et = m.get("estimated_time", "< 1s")
            if "min" in et:
                try:
                    parts = et.split("-")
                    avg = (float(parts[0]) + float(parts[1].split()[0])) / 2
                    mins += avg
                except Exception:
                    mins += 5
            else:
                mins += 0.1
        if hpo_plan:
            trials = hpo_plan.get("n_trials", 20)
            mins += trials * 0.2
        mins += 1.0  # export + inspection overhead

        if mins < 1:
            return "< 1 min"
        if mins < 60:
            return f"~{int(mins)} min"
        return f"~{mins / 60:.1f} hr"

    def _collect_warnings(self, profile: Any) -> List[str]:
        warnings = []
        ir = getattr(profile, "class_imbalance_ratio", None)
        if ir and ir > 5:
            warnings.append(f"Class imbalance detected ({ir:.1f}:1) — minority metrics may be low")
        mp = getattr(profile, "missing_percentage", 0)
        if mp and mp > 20:
            warnings.append(f"High missing data ({mp:.1f}%) — imputation quality may affect results")
        ns = getattr(profile, "n_samples", 0)
        if ns and ns < 1000:
            warnings.append(
                f"Small dataset ({ns:,} rows) — DL models may underperform vs tree ensembles"
            )
        if ns and ns > 500_000:
            warnings.append(
                f"Large dataset ({ns:,} rows) — consider PySpark or budget='fast' first"
            )
        return warnings
