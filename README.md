# Enterprise AutoML Ecosystem

An advanced, production-grade Automated Machine Learning platform orchestrated with **LangGraph**, containerized via **Docker**, and exposed through a highly scalable **FastAPI** backend. 

The system provides fully automated capabilities spanning classical tabular Machine Learning, Computer Vision (PyTorch), NLP processing, and Time-Series forecasting, bridging the gap between raw data and production-ready deployed inference endpoints.

---

## 🏗️ Architecture Overview

The system is built on a highly modular node-based architecture.

1. **Stateful Orchestrator (`src/automl/orchestration/orchestrator.py`)**: Utilizes `langgraph.graph.StateGraph` to manage the transition logic between Data Loading -> Profiling -> Routing -> Preprocessing -> Training -> Evaluation -> Reporting.
2. **Intelligent Routing (`src/automl/orchestration/router.py`)**: Automatically detects dataset complexity and routes the pipeline to the optimal subset of models (Classical ML vs. Deep Learning vs. GPU-accelerated algorithms).
3. **Model Factories (`src/automl/models/`)**: Encapsulates 20+ distinct algorithms across Scikit-Learn, XGBoost, LightGBM, and PyTorch (`ml.py`, `dl.py`, `cv.py`, `nlp.py`, `timeseries.py`). Supports hyperparameter optimization natively.
4. **Experiment Tracking (`src/automl/training/tracker.py`)**: Records hyperparameter metrics and loss curves into JSON payloads mapping to specific model runs.
5. **Model Registry (`src/automl/serving/registry.py`)**: A Model Registry that versions trained artifacts, tracks their tags (e.g., `latest`, `production`), and manages physical pickle/pth weights.

> For the full data-flow trace (how the state object moves node-to-node, how the
> router decides, how inference resolves a model), see **[ARCHITECTURE.md](./ARCHITECTURE.md)**.

---

## 📁 Project Structure

Installable `src`-layout package. Everything importable lives under the single
`automl` package; tests, scripts and configs sit outside it.

```
.
├── pyproject.toml              # package metadata, deps, extras, `automl` CLI entry point
├── Dockerfile                  # 3.12-slim image, installs the package, runs gunicorn
├── docker-compose.yml          # serving stack (maps automl_outputs, exposes :8000)
├── requirements.txt            # legacy dep list (pyproject is the source of truth)
├── configs/
│   └── default_config.yaml     # default run configuration
│
├── src/automl/                 # ── the importable package ──
│   ├── core.py                 # shared types: AutoMLState, enums, DatasetProfile,
│   │                           #   metrics (compute_*), profiling, preprocessing, io
│   ├── cli.py                  # argparse CLI: `train`, `serve`, `evaluate` (stub)
│   │
│   ├── models/                 # model factories (instantiate estimators)
│   │   ├── ml.py               #   sklearn / xgboost / lightgbm / catboost + ensembles
│   │   ├── dl.py               #   30+ PyTorch architectures, DEVICE, loss/activation
│   │   ├── cv.py               #   image DataLoaders + augmentation (torchvision)
│   │   ├── nlp.py              #   TF-IDF baseline + LSTM/Transformer + HuggingFace
│   │   └── timeseries.py       #   ARIMA/SARIMA/Prophet + ML + LSTM/GRU forecasters
│   │
│   ├── training/               # training-time concerns
│   │   ├── hyperparameter.py   #   HPO: grid / random / optuna / bayesian (cv=5)
│   │   ├── tracker.py          #   experiment tracking (local CSV/JSON, MLflow, W&B, TB)
│   │   └── monitor.py          #   live metrics buffers, curves, task-specific plots
│   │
│   ├── evaluation/             # scoring + reporting
│   │   ├── evaluation.py       #   AutoEvaluator: metrics + composite eval PNGs
│   │   └── dashboard.py        #   UnifiedDashboard: standalone Plotly HTML report
│   │
│   ├── orchestration/          # model selection + workflow control
│   │   ├── router.py           #   IntelligentRouter: profile → ranked recommendations
│   │   ├── orchestrator.py     #   AutoMLOrchestrator: LangGraph StateGraph + nodes
│   │   └── pipeline.py         #   AutoMLPipeline: facade, detects task, dispatches
│   │
│   └── serving/                # persistence + inference
│       ├── registry.py         #   ModelRegistry: versioned artifact store + tags
│       └── api.py              #   FastAPI app: /health /models /model/{id} /predict
│
├── scripts/                    # standalone runnable examples (not part of the package)
│   ├── run_cifar100.py         #   CV demo on CIFAR-100
│   ├── run_comprehensive_demo.py
│   ├── verify.py               #   smoke-check of a pipeline run
│   └── verify_cv.py
│
├── tests/                      # pytest suite
│   ├── test_core.py            #   profiling / preprocessing edge cases
│   ├── test_models.py          #   factory instantiation
│   ├── test_orchestrator.py    #   graph node transitions
│   └── test_registry.py        #   artifact serialization + state
│
├── ARCHITECTURE.md             # full system architecture + data-flow trace
└── automl_outputs/             # (gitignored) runtime artifacts: models, reports,
                                #   registry, evaluation PNGs, dashboards, logs
```

**Runtime layering** (no layer depends on one above it):
`core` → `models` → `training` / `evaluation` → `orchestration` → `serving` → `cli`.

---

## 🚀 Quick Start (Command Line Interface)

The CLI provides direct terminal access to training and serving commands without writing Python wrapper scripts.

### 0. Installation
Install the package in editable mode. This registers the `automl` console command. Add extras as needed (`.[all]`, `.[deep]`, `.[boost]`, `.[serving]`, ...).

```bash
pip install -e ".[all]"
```

### 1. Training a Model
Train an end-to-end model on a local CSV dataset. The orchestrator will automatically clean, impute, encode, train, and register the winning model into production.

```bash
automl train --data path/to/dataset.csv --target "target_column" --budget fast
```
**Arguments:**
- `--data`: Path to the CSV dataset.
- `--target`: The target column name to predict.
- `--budget`: Time budget (`fast`, `normal`, `exhaustive`).
- `--trials`: Number of HPO trials (default 5).

### 2. Serving the Model Locally
Launch the built-in FastAPI web server to expose your production model.

```bash
automl serve
```

---

## 🐳 Docker Containerization

For true enterprise deployment, the platform is shipped with a `Dockerfile` and `docker-compose.yml` to package the FastAPI backend securely behind a Gunicorn/Uvicorn cluster.

### Launching the Ecosystem
```bash
docker-compose up --build -d
```
This will:
- Build the `automl-enterprise-api` image.
- Map the `./automl_outputs` directory so the Model Registry persists on your host machine.
- Expose the REST API on `http://localhost:8000`.

---

## 🔌 API Endpoint Usage

The FastAPI backend is secured with an API Key (`X-API-Key`). 

### Health Check
```bash
curl -X GET "http://localhost:8000/health"
```

### Get Production Models
```bash
curl -X GET "http://localhost:8000/models" \
     -H "X-API-Key: enterprise-secret-key-2026"
```

### Predict Batch Data
Inference payloads require the `X-API-Key` and will automatically resolve the best production model if `model_id` is omitted.

```bash
curl -X POST "http://localhost:8000/predict" \
     -H "Content-Type: application/json" \
     -H "X-API-Key: enterprise-secret-key-2026" \
     -d '{
           "task_type": "binary_classification",
           "data": [
               {"age": 25, "salary": 50000, "job": "engineer"},
               {"age": 45, "salary": 120000, "job": "doctor"}
           ]
         }'
```

---

## 🧪 Testing Infrastructure

The platform implements a highly comprehensive PyTest suite, ensuring that any modifications to the Orchestrator graph or Model Registry do not introduce breaking logic.

**Run the tests locally:**
```bash
pytest --cov=automl
```
Tests evaluate:
- Data profiling edge-cases (missing values, datatype imputation).
- LangGraph node transition fidelity.
- Factory instantiation schemas.
- Registry artifact serialization and state validation.

---

## 🔄 CI/CD Pipeline

The project utilizes **GitHub Actions** (`.github/workflows/automl_pipeline.yml`). Upon every push or Pull Request to `main` or `develop`, the pipeline will:
1. Spin up a matrix of Ubuntu workers (Python 3.10 and 3.11).
2. Lint the codebase using `flake8` to enforce syntax conformity.
3. Execute the full `pytest` suite.
4. Upload coverage metrics to Codecov.
5. *(On Main)* Build the production `automl-enterprise-api:latest` Docker Image.

---
*Built for scale, automation, and resilience.*
