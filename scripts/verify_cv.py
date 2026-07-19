import sys
import torch
import numpy as np
import pandas as pd
from PIL import Image
import os
import shutil

from automl.core import TaskType, DatasetProfile, DataType
from automl.orchestration.orchestrator import AutoMLOrchestrator

def main():
    print("Setting up synthetic image data...")
    img_dir = "synthetic_images"
    os.makedirs(img_dir, exist_ok=True)
    
    paths = []
    labels = []
    
    # Generate 20 synthetic 32x32 images
    for i in range(20):
        img_array = np.random.randint(0, 255, (32, 32, 3), dtype=np.uint8)
        img = Image.fromarray(img_array)
        path = os.path.join(img_dir, f"img_{i}.jpg")
        img.save(path)
        paths.append(path)
        labels.append(i % 2) # Binary classification
        
    df = pd.DataFrame({'image_path': paths, 'target': labels})
    
    print("Testing AutoMLOrchestrator for CV...")
    orchestrator = AutoMLOrchestrator(budget='fast')
    
    # By passing TaskType.COMPUTER_VISION, the pipeline skips standard tabular preprocessing
    # Wait, we need to bypass `preprocess` node's standard tabular scaling. 
    # Let's mock the state after preprocess so it goes directly to model training.
    
    from automl.core import AutoMLState
    state: AutoMLState = {
        'df': df,
        'target_col': 'target',
        'task_type': TaskType.COMPUTER_VISION,
        'dataset_profile': DatasetProfile(
            n_samples=20, n_features=1, n_missing=0, missing_percentage=0.0,
            n_numeric=0, n_categorical=0, n_datetime=0, n_text=0,
            detected_data_type=DataType.IMAGE
        ),
        'X_train': df['image_path'].tolist(),
        'y_train': df['target'].tolist(),
        'X_test': df['image_path'].tolist(),
        'y_test': df['target'].tolist(),
        'config': None,
        'recommendations': [],
        'results': {},
        'errors_log': [],
        'analysis_steps': []
    }
    
    from automl.core import ModelCategory
    from automl.orchestration.router import ModelRecommendation
    state['recommendations'] = [
        ModelRecommendation(
            name='simple_cnn',
            category=ModelCategory.COMPUTER_VISION,
            priority=1,
            rationale='Test',
            hyperparameters={'epochs': 2},
            estimated_training_time='1m',
            requires_gpu=False,
            library='torch'
        )
    ]
    
    print("Running train_dl_model node...")
    try:
        new_state = orchestrator.train_dl_model(state)
        if new_state.get('model'):
            print("CV model successfully trained!")
            print(f"Metrics: {new_state.get('metrics')}")
        else:
            print("Model training failed.")
            if new_state.get('errors_log'):
                print("Errors:", new_state['errors_log'])
    except Exception as e:
        print("Exception occurred:", e)
        
    finally:
        shutil.rmtree(img_dir)

if __name__ == "__main__":
    main()
