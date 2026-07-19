# System Architecture

This document describes how the AutoML system is actually built and how data
moves through it, traced from the source (not aspirational claims). Everything
below maps to real code under `src/automl/`.

---

## 1. High-Level Overview

The system is a **Python AutoML library** with two entry surfaces (a CLI and a
FastAPI serving API) wrapped around a layered core. Given a tabular dataset and
a target column, it profiles the data, selects candidate models, preprocesses,
trains and benchmarks them, evaluates the winner, versions it in a registry, and
serves predictions over HTTP.

```
                          ┌──────────────────────────────┐
        CSV / DataFrame → │   ENTRY: CLI  or  Python API │
                          └───────────────┬──────────────┘
                                          │
                          ┌───────────────▼──────────────┐
                          │  AutoMLPipeline (facade)      │  orchestration/pipeline.py
                          │  detect task → dispatch       │
                          └───────────────┬──────────────┘
                    ┌─────────────────────┼───────────────────────┐
                    │                     │                       │
          ┌─────────▼─────────┐  ┌────────▼────────┐   ┌──────────▼─────────┐
          │  ML path          │  │  DL / TS path   │   │  NLP path          │
          │  LangGraph graph  │  │  linear runner  │   │  manual (TF-IDF)   │
          └─────────┬─────────┘  └────────┬────────┘   └──────────┬─────────┘
                    └─────────────────────┼───────────────────────┘
                                          │  trained model + metrics
                          ┌───────────────▼──────────────┐
                          │  Model Registry (versioned)   │  serving/registry.py
                          │  + Evaluation + Dashboard      │
                          └───────────────┬──────────────┘
                                          │  production model
                          ┌───────────────▼──────────────┐
                          │  FastAPI  /predict            │  serving/api.py
                          └──────────────────────────────┘
```

---

## 2. Layered Architecture

The package is organized bottom-up so no layer depends on a layer above it.

```
Layer 6  cli.py                      entry point / console command
Layer 5  serving/     registry, api  persistence + HTTP inference
Layer 4  orchestration/ router,       model selection + workflow control
                        orchestrator,
                        pipeline
Layer 3  evaluation/  evaluation,     metrics + report artifacts
                       dashboard
         training/    monitor,        HPO, experiment tracking, live metrics
                       tracker,
                       hyperparameter
Layer 2  models/      ml, dl, cv,     model factories (sklearn / torch / etc.)
                       nlp, timeseries
Layer 1  core.py                      shared types, AutoMLState, metrics, utils
```

`core.py` is the foundation every module imports. It defines:
- **Enums**: `TaskType`, `DataType`, `DatasetComplexity`, `ModelCategory`
- **`AutoMLState`** (TypedDict) - the object that flows through the whole pipeline
- **Dataclasses**: `DatasetProfile`, `ModelConfig`, `TrainingMetrics`, `ExperimentRecord`
- **Utilities**: `profile_dataset()`, `validate_data()`, `auto_preprocess()`, `save/load_model`, and the `compute_*_metrics()` family

---

## 3. The Shared State Object

The core design pattern is a single mutable state dict passed node-to-node.
`AutoMLState` (`core.py`) carries everything:

| Field | Written by | Consumed by | Meaning |
|-------|-----------|-------------|---------|
| `df` | load_data | profile, preprocess | raw DataFrame |
| `task_type`, `data_type` | init / profile | all | task + data modality |
| `dataset_profile` | profile_data | recommend, report | rows, cols, missing %, complexity, imbalance |
| `recommendations` | recommend_models | train, hpo, benchmark | ranked `ModelRecommendation` list |
| `X_train / X_test / y_train / y_test` | preprocess | train, hpo, benchmark | split + encoded arrays |
| `feature_cols` | preprocess | registry | post-encoding feature names |
| `model`, `model_name`, `model_path` | train nodes | registry, report | fitted model + where it landed |
| `metrics` | train / benchmark | report, registry | accuracy / rmse / f1 / etc. |
| `results` | most nodes | report | accumulator: leaderboard, hpo, timeseries |
| `analysis_steps`, `warnings_log`, `errors_log` | all nodes (append) | report | audit trail |
| `report`, `report_path` | generate_report | summary | final JSON report |

The three log lists use an `operator.add` annotation, so nodes **append** to them
rather than overwrite. Everything else is overwritten in place.

---

## 4. End-to-End Training Flow (ML path)

This is the primary path (binary/multiclass/regression/clustering). The CLI
`train` command and `AutoMLPipeline.run_dataframe()` both funnel here.

```
CLI train  ──►  AutoMLPipeline.run_dataframe(df, target)
                       │  detect task type from target column
                       ▼
                AutoMLPipeline.run_binary / run_regression / ...
                       │
                       ▼
                AutoMLOrchestrator.run(state, include_hpo, include_benchmark)
                       │  build_graph() → StateGraph.compile() → graph.invoke(state)
                       ▼
   ┌──────────────────────────── LangGraph StateGraph ────────────────────────────┐
   │ load_data → profile_data → recommend_models → preprocess → train_ml_model     │
   │      → [benchmark_all_models] → [run_hpo] → generate_report → END             │
   └──────────────────────────────────────────────────────────────────────────────┘
                       │  returns final state
                       ▼
                _save_and_launch(state)
                       │  registry.register_model(...) + set_production_model(...)
                       │  AutoEvaluator plots + UnifiedDashboard HTML
                       ▼
                automl_outputs/  (model, report.json, eval PNGs, dashboard.html)
```

### What each node does

| Node | Reads from state | Writes to state | Responsibility |
|------|------------------|-----------------|----------------|
| `load_data` | `df` (path or DataFrame) | `df`, init logs/results | load + `validate_data()`, init accumulators |
| `profile_data` | `df`, `target_col` | `dataset_profile`, `data_type` | `profile_dataset()`: shape, missing %, dtype counts, complexity, class imbalance |
| `recommend_models` | `dataset_profile`, `task_type`, `budget` | `recommendations` | delegate to `IntelligentRouter.recommend()` |
| `preprocess` | `df`, `target_col` | `X_train/X_test/y_train/y_test`, `feature_cols` | impute (median/mode), encode (one-hot ≤10 card else label), scale (StandardScaler), stratified 80/20 split |
| `train_ml_model` | `recommendations`, `X_*`, `y_*` | `model`, `metrics`, `model_path`, `training_time` | fit top non-DL model, evaluate on test, log to tracker |
| `benchmark_all_models` | `recommendations`, `X_*`, `y_*` | `results['leaderboard']` | 5-fold CV over all candidates, rank by CV mean |
| `run_hpo` | top model, `X_train`, `y_train`, `hpo_method` | `results['hpo']` | grid / random / optuna search (cv=5), best params + score |
| `generate_report` | everything | `report`, `report_path` | aggregate into timestamped JSON in `automl_outputs/` |

---

## 5. The Orchestration Layer (honest notes)

### 5.1 The graph is linear, not branching

`build_graph()` (`orchestration/orchestrator.py`) wires nodes with **direct
edges only**. `include_hpo` and `include_benchmark` change which nodes are
*included* at build time; there are **no `add_conditional_edges`**, so the graph
never routes based on runtime state. It is a compiled straight-line chain:

```
include_benchmark + include_hpo:  train_ml → benchmark → hpo → report → END
include_benchmark only:           train_ml → benchmark → report → END
include_hpo only:                 train_ml → hpo → report → END
neither:                          train_ml → report → END
```

This uses LangGraph's *structure* (typed state + node functions) but none of the
features that justify the dependency (cycles, conditional routing, checkpointing,
human-in-the-loop). There is no LLM anywhere in the graph; nodes run ML code.

### 5.2 Specialized tasks bypass LangGraph entirely

Only the tabular ML path uses the graph. The others call the same node functions
in a plain Python loop:

- **Deep learning**: `run_dl_pipeline()` - `for step in [load_data, profile_data, recommend_models, preprocess, train_dl_model, generate_report]`
- **Time-series**: `run_timeseries_pipeline()` - same loop shape with `train_timeseries_model`
- **NLP**: `run_nlp()` - manual TF-IDF + optional PyTorch LSTM, no graph at all

### 5.3 LangGraph is optional and currently absent

Import is guarded (`HAS_LANGGRAPH`). If `langgraph` is not installed,
`build_graph()` raises `ImportError`; the DL/TS/NLP loops still work. In the
current environment `langgraph` is listed as a dependency but not installed.

---

## 6. Model Selection (Router)

`IntelligentRouter.recommend()` (`orchestration/router.py`) is the brain of
"auto". Inputs: `DatasetProfile` (n_samples, n_features, complexity, missing %,
class imbalance, n_classes), `task_type`, and `budget`. It dispatches to a
task-specific recommender and returns a priority-sorted list of
`ModelRecommendation` (name, category, priority, rationale, hyperparameters,
library, requires_gpu, is_available).

Representative logic:
- **Classification**: LogisticRegression baseline (p1), RandomForest always (p2); imbalance ratio > 5 sets `class_weight='balanced'`; small data adds NB/KNN/SVM; deep MLP / FT-Transformer added when `n_classes > 2` and `n_features > 20`.
- **Regression**: linear family for simple data, ensembles (RF/GB/XGB/LGBM/CatBoost) for complex.
- **Time-series**: ARIMA/SARIMA/ExpSmoothing → Prophet → ML lag-feature forecasters → LSTM/GRU/Transformer when `n_samples >= 200`.
- **NLP**: TF-IDF+LogReg baseline → PyTorch LSTM/BiLSTM/Transformer → HuggingFace DistilBERT/BERT/RoBERTa.
- **CV**: SimpleCNN → ResNet18/DenseNet121 → EfficientNet/ViT (GPU).

Unavailable libraries are filtered via `AVAILABLE_LIBRARIES`; `budget` caps the
candidate pool (fast→3, medium→6, else unlimited).

---

## 7. Model Factories

| Factory | File | Framework | Coverage |
|---------|------|-----------|----------|
| Classification / Regression / Clustering / DimReduction / FeatureSelection | `models/ml.py` | sklearn (+ optional xgboost, lightgbm, catboost, umap, hdbscan) | 50+ estimators incl. voting/stacking ensembles (cv=5) |
| Deep learning | `models/dl.py` | PyTorch | 30+ arch: MLP variants, TabNet, FT/Tab-Transformer, CNNs (ResNet/DenseNet/EfficientNet/ViT), RNN/LSTM/GRU, Transformers, autoencoders. `DEVICE` auto cuda/cpu |
| Computer vision | `models/cv.py` | PyTorch + torchvision | image DataLoaders w/ augmentation + ImageNet normalization |
| NLP | `models/nlp.py` | PyTorch + HuggingFace | LSTM/BiLSTM/Transformer + BERT-family; TF-IDF baseline |
| Time-series | `models/timeseries.py` | statsmodels + sklearn + PyTorch | ARIMA/SARIMA/ExpSmoothing/Prophet + ML lag forecasters + LSTM/GRU/Transformer |

Optional third-party libs are all guarded with module-level try/except, so the
package imports and runs on a minimal install and lights up more models as extras
are installed.

---

## 8. Training Support: HPO, Tracking, Monitoring

- **HPO** (`training/hyperparameter.py`): Grid (`GridSearchCV`), Random (`RandomizedSearchCV`, n_iter=50), Optuna (TPE sampler, n_trials=100 default), and optional scikit-optimize Bayesian. All use cv=5. Predefined search spaces per model. Returns `HPOResult` (best_params, best_score, trial history, method, time).
- **Experiment tracking** (`training/tracker.py`): `LocalFileTracker` always writes `experiments.csv`, `run_{id}.json`, and `run_{id}_metrics.csv`. Optional MLflow / Weights&Biases / TensorBoard backends behind availability guards.
- **Training monitor** (`training/monitor.py`): thread-safe buffers for train/val loss, metric, LR, GPU/VRAM, gradient norm, throughput. Live matplotlib animation + Plotly HTML. Task-specific plots (confusion matrix, ROC, actual-vs-predicted, centroid movement, forecast). Includes an EarlyStopping callback.

---

## 9. Evaluation and Reporting

- **`AutoEvaluator`** (`evaluation/evaluation.py`) dispatches by task type and produces a single composite PNG per run (e.g. `{model}_binary_eval.png`) plus a metrics dict. Regression: R²/RMSE/MAE + residual plots. Binary: accuracy/F1/precision/recall/AUC + confusion matrix, ROC, PR curve. Multiclass/multilabel/clustering/timeseries each have tailored metrics and plots. Matplotlib Agg backend, dark theme.
- **`UnifiedDashboard`** (`evaluation/dashboard.py`) renders a standalone interactive HTML dashboard with embedded Plotly (system gauges, training curves, model leaderboard, HPO convergence, metrics, full leaderboard table, issues). Output: `automl_outputs/dashboard/dashboard_{timestamp}.html`. `launch_dashboard()` can auto-open it in a browser.

---

## 10. Persistence: Model Registry

`ModelRegistry` (`serving/registry.py`) is a filesystem-backed versioned store.

```
automl_outputs/registry/
├── registry_metadata.json          index of all ModelMetadata records
└── {model_id}/                      one UUID dir per registered model
    ├── model.pkl  (joblib)  |  model.pth  (torch state_dict)
    ├── encoder.pkl          (optional label encoder)
    └── scaler.pkl           (optional StandardScaler)
```

- **`ModelMetadata`** (pydantic): model_id, model_name, task_type, framework, integer `version` (auto-incremented per model name), `tags`, metrics, features, target, created_at, artifact paths.
- **`register_model()`**: mints a UUID, computes next version, saves artifacts, tags `latest`, persists the index.
- **`set_production_model()`**: enforces a single `production`-tagged model per task_type (removes the tag from siblings, adds it to the target).
- **`get_production_model(task_type)`**: resolves the current production model for inference.

---

## 11. Serving and Inference Flow

`serving/api.py` is a FastAPI app exposing the registry over HTTP.

| Method | Path | Auth | Purpose |
|--------|------|------|---------|
| GET | `/health` | none | status + registered model count |
| GET | `/models` | none | list registry (optional `tag` filter) |
| GET | `/model/{id}` | none | one model's metadata |
| POST | `/predict` | `X-API-Key` | batch inference |

Inference path for `/predict`:

```
request {model_id? , task_type? , data:[{...}]}
   │  resolve model: model_id  OR  registry.get_production_model(task_type)
   ▼
_MODEL_CACHE hit?  ── no ──►  registry.load_model_artifacts()  (torch → .eval())
   │  yes
   ▼
DataFrame(data) → align to feature list → apply scaler (if any)
   │  torch: no_grad forward + sigmoid/softmax     sklearn: predict / predict_proba
   ▼
decode labels via encoder (classification) → PredictionOutput {predictions, probabilities?, execution_time_ms}
```

An in-memory `_MODEL_CACHE` avoids reloading artifacts per request.

---

## 12. Known Gaps and Risks

Surfaced from the code, worth tracking:

1. **Hardcoded API key** in `serving/api.py` (`API_KEY = "enterprise-secret-key-2026"`) and mirrored in `docker-compose.yml`. Move to an environment variable.
2. **Auth only on `/predict`** - `/models` and `/model/{id}` expose registry contents unauthenticated.
3. **Pickle artifacts** are loaded unencrypted (arbitrary-code-execution risk if the registry dir is tampered with).
4. **No rate limiting / HTTPS** on the serving layer; `/predict` accepts up to 10,000 rows per call.
5. **Python 3.12+ required** in practice - `dashboard.py` uses a PEP 701 nested-quote f-string, despite older docs implying 3.10/3.11.
6. **LangGraph is decorative** on the ML path (linear graph, no LLM, specialized paths bypass it). Not wrong, just not what "orchestrated with LangGraph" implies.

---

*Trace source: `src/automl/` as of this revision. If you change node wiring,
router logic, or the registry layout, update this file in the same change.*
