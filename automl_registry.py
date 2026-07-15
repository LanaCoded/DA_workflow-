import os
import json
import uuid
import datetime
import joblib
import torch
import shutil
from typing import Dict, Any, List, Optional, Union
from pydantic import BaseModel, Field

class ModelMetadata(BaseModel):
    """Schema for model registry metadata."""
    model_id: str
    model_name: str
    task_type: str
    framework: str  # e.g., 'sklearn', 'torch', 'xgboost'
    version: int
    tags: List[str] = Field(default_factory=list)
    metrics: Dict[str, float] = Field(default_factory=dict)
    features: List[str] = Field(default_factory=list)
    target: Optional[str] = None
    created_at: str = Field(default_factory=lambda: datetime.datetime.now().isoformat())
    model_path: str = ""
    encoder_path: Optional[str] = None
    scaler_path: Optional[str] = None
    
class ModelRegistry:
    """
    Enterprise Model Registry.
    Handles artifact storage, versioning, metadata tracking, and model tagging.
    """
    
    def __init__(self, registry_dir: str = "automl_outputs/registry"):
        self.registry_dir = registry_dir
        self.metadata_file = os.path.join(self.registry_dir, "registry_metadata.json")
        os.makedirs(self.registry_dir, exist_ok=True)
        
        # Load existing registry map (model_id -> ModelMetadata)
        self.registry: Dict[str, ModelMetadata] = self._load_registry()
        
    def _load_registry(self) -> Dict[str, ModelMetadata]:
        if os.path.exists(self.metadata_file):
            with open(self.metadata_file, 'r') as f:
                data = json.load(f)
                return {k: ModelMetadata(**v) for k, v in data.items()}
        return {}
        
    def _save_registry(self):
        with open(self.metadata_file, 'w') as f:
            json.dump({k: v.model_dump() for k, v in self.registry.items()}, f, indent=4)
            
    def _get_next_version(self, model_name: str) -> int:
        """Get the next version number for a specific model family."""
        versions = [m.version for m in self.registry.values() if m.model_name == model_name]
        return max(versions) + 1 if versions else 1

    def register_model(
        self,
        model_obj: Any,
        model_name: str,
        task_type: str,
        framework: str,
        metrics: Dict[str, float],
        features: List[str],
        target: str = "",
        tags: List[str] = None,
        encoder_obj: Optional[Any] = None,
        scaler_obj: Optional[Any] = None
    ) -> str:
        """Save a model and its artifacts to the registry."""
        model_id = str(uuid.uuid4())
        version = self._get_next_version(model_name)
        tags = tags or ["latest"]
        
        # Create artifact directory
        artifact_dir = os.path.join(self.registry_dir, model_id)
        os.makedirs(artifact_dir, exist_ok=True)
        
        # Save model
        model_path = os.path.join(artifact_dir, "model.pkl")
        if framework == "torch" or hasattr(model_obj, "state_dict"):
            model_path = os.path.join(artifact_dir, "model.pth")
            torch.save(model_obj.state_dict() if hasattr(model_obj, "state_dict") else model_obj, model_path)
        else:
            joblib.dump(model_obj, model_path)
            
        # Save transformers
        encoder_path = None
        if encoder_obj is not None:
            encoder_path = os.path.join(artifact_dir, "encoder.pkl")
            joblib.dump(encoder_obj, encoder_path)
            
        scaler_path = None
        if scaler_obj is not None:
            scaler_path = os.path.join(artifact_dir, "scaler.pkl")
            joblib.dump(scaler_obj, scaler_path)
            
        # Create metadata
        metadata = ModelMetadata(
            model_id=model_id,
            model_name=model_name,
            task_type=task_type,
            framework=framework,
            version=version,
            tags=tags,
            metrics=metrics,
            features=features,
            target=target,
            model_path=model_path,
            encoder_path=encoder_path,
            scaler_path=scaler_path
        )
        
        # Save individual metadata json file to make the artifact folder self-contained
        indiv_metadata_path = os.path.join(artifact_dir, "metadata.json")
        with open(indiv_metadata_path, 'w') as f:
            json.dump(metadata.model_dump(), f, indent=4)
        
        self.registry[model_id] = metadata
        self._save_registry()
        
        return model_id
        
    def get_model_metadata(self, model_id: str) -> Optional[ModelMetadata]:
        return self.registry.get(model_id)
        
    def get_models_by_tag(self, tag: str) -> List[ModelMetadata]:
        return [m for m in self.registry.values() if tag in m.tags]
        
    def add_tag(self, model_id: str, tag: str):
        if model_id in self.registry:
            if tag not in self.registry[model_id].tags:
                self.registry[model_id].tags.append(tag)
                self._save_registry()
                
    def remove_tag(self, model_id: str, tag: str):
        if model_id in self.registry:
            if tag in self.registry[model_id].tags:
                self.registry[model_id].tags.remove(tag)
                self._save_registry()
                
    def set_production_model(self, model_id: str):
        """Ensure only one model for a given task/name has the 'production' tag."""
        if model_id not in self.registry:
            raise ValueError(f"Model ID {model_id} not found.")
            
        target_model = self.registry[model_id]
        
        # Remove 'production' tag from others of the same task
        for m_id, meta in self.registry.items():
            if meta.task_type == target_model.task_type and "production" in meta.tags:
                meta.tags.remove("production")
                
        # Add to target
        if "production" not in target_model.tags:
            target_model.tags.append("production")
            
        self._save_registry()
        
    def get_production_model(self, task_type: str) -> Optional[ModelMetadata]:
        """Fetch the current production model metadata for a given task."""
        prod_models = [m for m in self.registry.values() if m.task_type == task_type and "production" in m.tags]
        return prod_models[0] if prod_models else None

    def load_model_artifacts(self, model_id: str) -> Dict[str, Any]:
        """Load the physical artifacts (model, encoder, scaler) into memory."""
        meta = self.get_model_metadata(model_id)
        if not meta:
            raise ValueError(f"Model {model_id} not found.")
            
        artifacts = {}
        
        # Load Model
        if meta.framework == "torch":
            # Note: For torch, the caller often needs the architecture instantiated first.
            # We return the state_dict here, or the full model if saved entirely.
            artifacts["model"] = torch.load(meta.model_path, weights_only=False)
        else:
            artifacts["model"] = joblib.load(meta.model_path)
            
        # Load preprocessing
        if meta.encoder_path and os.path.exists(meta.encoder_path):
            artifacts["encoder"] = joblib.load(meta.encoder_path)
        if meta.scaler_path and os.path.exists(meta.scaler_path):
            artifacts["scaler"] = joblib.load(meta.scaler_path)
            
        return artifacts

    def delete_model(self, model_id: str):
        """Hard delete a model and its artifacts."""
        if model_id in self.registry:
            artifact_dir = os.path.join(self.registry_dir, model_id)
            if os.path.exists(artifact_dir):
                shutil.rmtree(artifact_dir)
            del self.registry[model_id]
            self._save_registry()

# Global singleton
registry = ModelRegistry()
