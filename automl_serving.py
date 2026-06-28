import logging
import pandas as pd
import numpy as np
import torch
from fastapi import FastAPI, HTTPException, Request, Security, Depends
from fastapi.responses import JSONResponse
from fastapi.security.api_key import APIKeyHeader, APIKey
from pydantic import BaseModel, Field, field_validator
from typing import List, Dict, Any, Optional
import uvicorn
import time

from automl_registry import registry, ModelMetadata

# Initialize FastAPI
app = FastAPI(
    title="AutoML Serving API",
    description="Enterprise REST API for serving trained machine learning models.",
    version="1.0.0",
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

API_KEY = "enterprise-secret-key-2026"
API_KEY_NAME = "X-API-Key"
api_key_header = APIKeyHeader(name=API_KEY_NAME, auto_error=False)

async def get_api_key(api_key_header: str = Security(api_key_header)):
    if api_key_header == API_KEY:
        return api_key_header
    raise HTTPException(status_code=403, detail="Could not validate API Key")

# In-memory cache for loaded model artifacts to prevent disk I/O on every request
_MODEL_CACHE = {}

class PredictionInput(BaseModel):
    model_id: Optional[str] = Field(None, description="Specific model ID to use. If omitted, uses production model for the task.")
    task_type: Optional[str] = Field(None, description="Task type (e.g. 'binary_classification'). Required if model_id is omitted.")
    data: List[Dict[str, Any]] = Field(..., description="List of feature dictionaries.", max_length=10000)

    @field_validator('data')
    def check_data_size(cls, v):
        if not v:
            raise ValueError('Data cannot be empty')
        return v

class PredictionOutput(BaseModel):
    model_id: str
    predictions: List[Any]
    probabilities: Optional[List[Any]] = None
    execution_time_ms: float

@app.middleware("http")
async def log_requests(request: Request, call_next):
    start_time = time.time()
    response = await call_next(request)
    process_time = (time.time() - start_time) * 1000
    logger.info(f"{request.method} {request.url.path} completed in {process_time:.2f} ms with status {response.status_code}")
    return response

@app.get("/health")
def health_check():
    """Service health check."""
    return {"status": "healthy", "registered_models": len(registry.registry)}

@app.get("/models", response_model=List[ModelMetadata])
def list_models(tag: Optional[str] = None):
    """List all models in the registry. Optionally filter by tag."""
    if tag:
        return registry.get_models_by_tag(tag)
    return list(registry.registry.values())

@app.get("/model/{model_id}", response_model=ModelMetadata)
def get_model(model_id: str):
    """Get metadata for a specific model."""
    meta = registry.get_model_metadata(model_id)
    if not meta:
        raise HTTPException(status_code=404, detail="Model not found")
    return meta

def _load_model_to_cache(model_id: str):
    """Loads a model into the global memory cache."""
    if model_id not in _MODEL_CACHE:
        try:
            logger.info(f"Loading model {model_id} into memory cache.")
            artifacts = registry.load_model_artifacts(model_id)
            
            # For PyTorch models, we ensure evaluation mode
            if registry.get_model_metadata(model_id).framework == "torch":
                 if hasattr(artifacts['model'], 'eval'):
                     artifacts['model'].eval()
                     
            _MODEL_CACHE[model_id] = artifacts
        except Exception as e:
            logger.error(f"Failed to load model {model_id}: {str(e)}")
            raise HTTPException(status_code=500, detail=f"Failed to load model artifacts: {str(e)}")

@app.post("/predict", response_model=PredictionOutput)
def predict(payload: PredictionInput, api_key: APIKey = Depends(get_api_key)):
    """Perform inference on batch data. Requires X-API-Key header."""
    start_time = time.time()
    
    # Resolve Model ID
    model_id = payload.model_id
    if not model_id:
        if not payload.task_type:
            raise HTTPException(status_code=400, detail="Must provide either model_id or task_type.")
        prod_model = registry.get_production_model(payload.task_type)
        if not prod_model:
            raise HTTPException(status_code=404, detail=f"No production model found for task '{payload.task_type}'.")
        model_id = prod_model.model_id
        
    meta = registry.get_model_metadata(model_id)
    if not meta:
        raise HTTPException(status_code=404, detail="Model not found.")
        
    _load_model_to_cache(model_id)
    artifacts = _MODEL_CACHE[model_id]
    model = artifacts["model"]
    
    # Prepare Data
    df = pd.DataFrame(payload.data)
    
    # Try using DataPreprocessor if it's stored in encoder
    has_preprocessor = False
    if "encoder" in artifacts:
        encoder = artifacts["encoder"]
        # Check if it's our DataPreprocessor class (via duck typing)
        if hasattr(encoder, "transform") and hasattr(encoder, "numeric_cols"):
            has_preprocessor = True
            try:
                X = encoder.transform(df)
            except Exception as e:
                logger.error(f"DataPreprocessor transform failed: {str(e)}")
                raise HTTPException(status_code=400, detail=f"Failed to preprocess inference payload: {str(e)}")
                
    if not has_preprocessor:
        # Align features if they exist (old/fallback behavior)
        if meta.features:
            missing = [f for f in meta.features if f not in df.columns]
            if missing:
                raise HTTPException(status_code=400, detail=f"Missing required features: {missing}")
            df = df[meta.features]
            
        X = df.values
        
        # Apply standard preprocessing if scaler exists
        if "scaler" in artifacts:
            X = artifacts["scaler"].transform(X)
        
    # Perform Inference
    predictions = []
    probabilities = None
    
    try:
        if meta.framework == "torch":
            X_tensor = torch.tensor(X, dtype=torch.float32)
            with torch.no_grad():
                out = model(X_tensor)
                
                if meta.task_type in ['binary_classification', 'multilabel_classification']:
                    probs = torch.sigmoid(out).numpy()
                    preds = (probs > 0.5).astype(int)
                    probabilities = probs.tolist()
                elif meta.task_type == 'multiclass_classification':
                    probs = torch.softmax(out, dim=1).numpy()
                    preds = torch.argmax(out, dim=1).numpy()
                    probabilities = probs.tolist()
                else: # regression
                    preds = out.numpy()
                    
                predictions = preds.tolist()
        else:
            # Sklearn/XGBoost/LightGBM style
            predictions = model.predict(X).tolist()
            if hasattr(model, "predict_proba"):
                try:
                    probabilities = model.predict_proba(X).tolist()
                except Exception:
                    pass
    except Exception as e:
        logger.error(f"Inference failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Inference error: {str(e)}")

    # Inverse transform predictions if encoder exists and it's classification
    if "encoder" in artifacts and meta.task_type in ["binary_classification", "multiclass_classification"]:
        # Flat list mapping
        if isinstance(predictions, list) and len(predictions) > 0 and not isinstance(predictions[0], list):
             predictions = artifacts["encoder"].inverse_transform(predictions).tolist()
        
    exec_time = (time.time() - start_time) * 1000
    
    return PredictionOutput(
        model_id=model_id,
        predictions=predictions,
        probabilities=probabilities,
        execution_time_ms=exec_time
    )

if __name__ == "__main__":
    uvicorn.run("automl_serving:app", host="0.0.0.0", port=8000, reload=False)
