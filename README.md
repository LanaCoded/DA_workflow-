# Enterprise AutoML Ecosystem

An advanced, production-grade Automated Machine Learning platform orchestrated with **LangGraph**, containerized via **Docker**, and exposed through a highly scalable **FastAPI** backend. 

The system provides fully automated capabilities spanning classical tabular Machine Learning, Computer Vision (PyTorch), NLP processing, and Time-Series forecasting, bridging the gap between raw data and production-ready deployed inference endpoints.

---

## 🏗️ Architecture Overview

The system is built on a highly modular node-based architecture.

1. **Stateful Orchestrator (`automl_orchestrator.py`)**: Utilizes `langgraph.graph.StateGraph` to manage the transition logic between Data Loading -> Profiling -> Routing -> Preprocessing -> Training -> Evaluation -> Reporting.
2. **Intelligent Routing (`automl_intelligent_router.py`)**: Automatically detects dataset complexity and routes the pipeline to the optimal subset of models (Classical ML vs. Deep Learning vs. GPU-accelerated algorithms).
3. **Model Factories (`automl_models_ml.py`, `automl_cv.py`)**: Encapsulates over 20+ distinct algorithms across Scikit-Learn, XGBoost, LightGBM, and PyTorch. Supports hyperparameter optimization natively.
4. **Resilience & Fallbacks**: Employs an active Circuit Breaker (`automl_resilience.py`) to prevent cascading failures during grid search or intensive Deep Learning epochs.
5. **Experiment Tracking**: Records hyperparameter metrics and loss curves into JSON payloads mapping to specific model runs.
6. **Model Registry (`automl_registry.py`)**: An enterprise Model Registry that versions trained artifacts, tracks their tags (e.g., `latest`, `production`), and manages physical pickle/pth weights.

---

## 🚀 Quick Start (Command Line Interface)

The Enterprise CLI provides direct terminal access to training and serving commands without writing Python wrapper scripts.

### 1. Training a Model
Train an end-to-end model on a local CSV dataset. The orchestrator will automatically clean, impute, encode, train, and register the winning model into production.

```bash
python automl_cli.py train --data path/to/dataset.csv --target "target_column" --budget fast
```
**Arguments:**
- `--data`: Path to the CSV dataset.
- `--target`: The target column name to predict.
- `--budget`: Time budget (`fast`, `normal`, `exhaustive`).
- `--trials`: Number of HPO trials (default 5).

### 2. Serving the Model Locally
Launch the built-in FastAPI web server to expose your production model.

```bash
python automl_cli.py serve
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
pytest tests/ --cov=./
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
