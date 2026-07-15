import os
import json
from automl_pytorch_datasets import get_dataset_registry
from automl_orchestrator import AutoMLOrchestrator
from automl_core import TaskType, ModelConfig

def get_model_info(state):
    model_name = state.get("model_name", "Unknown Model")
    params = "Default"
    
    # Try to grab hyperparameters from model_config
    if "config" in state and hasattr(state["config"], "hyperparameters"):
        hp = state["config"].hyperparameters
        if hp:
            params = json.dumps(hp)
            
    # Or from results if HPO was run
    if "results" in state and isinstance(state["results"], dict):
        if "hpo" in state["results"] and "best_params" in state["results"]["hpo"]:
            params = json.dumps(state["results"]["hpo"]["best_params"])
            
    return model_name, params


def main():
    registry = get_dataset_registry()
    results = {}
    
    cases = [
        ("MNIST (Torch Vision)", "mnist", TaskType.MULTICLASS_CLASSIFICATION, False, 1500),
        ("Fashion MNIST (Torch Vision)", "fashion_mnist", TaskType.MULTICLASS_CLASSIFICATION, False, 1500),
        ("Kuzushiji-MNIST (Torch Vision)", "kmnist", TaskType.MULTICLASS_CLASSIFICATION, False, 1500)
    ]
    
    for display_name, ds_id, task_type, do_hpo, max_size in cases:
        print(f"Evaluating {display_name}...")
        try:
            data = registry.load(ds_id, subset_size=max_size)
            orch = AutoMLOrchestrator(budget="fast", hpo_method="random", hpo_trials=2)
            state = orch.run({"df": data.df, "target_col": "target", "task_type": task_type}, include_hpo=do_hpo, include_benchmark=True)
            
            model_name, params = get_model_info(state)
            
            results[display_name] = {
                "metrics": state.get("metrics", {}),
                "model_name": model_name,
                "params": params
            }
        except Exception as e:
            results[display_name] = {"Error": str(e)}

    # Write output to markdown
    md_content = "# PyTorch Vision Model Evaluations\n\n"
    md_content += "This document contains automated end-to-end model training and validation results for larger PyTorch vision datasets inside the Enterprise AutoML ecosystem.\n\n"
    
    for dataset_name, info in results.items():
        md_content += f"## {dataset_name}\n"
        if "Error" in info:
            md_content += f"> Error during evaluation: {info['Error']}\n\n"
            continue
            
        md_content += f"**Model Selected:** {info['model_name']}  \n"
        md_content += f"**Hyperparameters:** `{info['params']}`  \n\n"
        
        metrics = info.get("metrics", {})
        md_content += "| Metric | Value |\n|---|---|\n"
        for k, v in metrics.items():
            if isinstance(v, float):
                md_content += f"| **{k.replace('_', ' ').capitalize()}** | {v:.4f} |\n"
            else:
                md_content += f"| **{k.replace('_', ' ').capitalize()}** | {v} |\n"
        md_content += "\n"
        
    out_path = r"C:\Users\Lenovo\DA_workflow-\torch_vision_evaluations.txt"
    with open(out_path, "w", encoding='utf-8') as f:
        f.write(md_content)
    
    print(f"Results successfully saved to {out_path}")
        
if __name__ == "__main__":
    main()
