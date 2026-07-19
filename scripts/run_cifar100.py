import os
import shutil
import numpy as np
import pandas as pd
from PIL import Image

import torch
from torchvision.datasets import CIFAR100
from automl.core import TaskType, DatasetProfile, DataType
from automl.orchestration.orchestrator import AutoMLOrchestrator
from automl.core import ModelCategory
from automl.orchestration.router import ModelRecommendation

def main():
    print("="*72)
    print("  [DATA] Downloading CIFAR-100 Dataset via torchvision...")
    print("="*72)
    
    # Download dataset
    train_dataset = CIFAR100(root='./data', train=True, download=True)
    test_dataset = CIFAR100(root='./data', train=False, download=True)
    
    img_dir = "cifar100_subset"
    if os.path.exists(img_dir):
        shutil.rmtree(img_dir, ignore_errors=True)
    os.makedirs(img_dir, exist_ok=True)
    
    # Take subset: 200 train, 50 test (to finish quickly)
    print(f"  [EXTRACT] Extracting a subset (200 train, 50 test) to {img_dir}/...")
    
    train_paths, train_labels = [], []
    for i in range(200):
        img, label = train_dataset[i]
        path = os.path.join(img_dir, f"train_{i}.jpg")
        img.save(path)
        train_paths.append(path)
        train_labels.append(label)
        
    test_paths, test_labels = [], []
    for i in range(50):
        img, label = test_dataset[i]
        path = os.path.join(img_dir, f"test_{i}.jpg")
        img.save(path)
        test_paths.append(path)
        test_labels.append(label)
        
    print(f"  [OK] Extraction complete.")
    
    print("\n" + "="*72)
    print("  [AUTOML] Routing CIFAR-100 to Computer Vision Pipeline")
    print("="*72)
    
    orchestrator = AutoMLOrchestrator(budget='fast')
    
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    train_labels_encoded = le.fit_transform(train_labels)
    test_labels_encoded = le.transform([l for l in test_labels if l in le.classes_])
    
    # We only keep test samples that have classes seen in train
    valid_test_idx = [i for i, l in enumerate(test_labels) if l in le.classes_]
    test_paths_filtered = [test_paths[i] for i in valid_test_idx]
    
    # Build the state bypassing standard tabular preprocessing
    state = {
        'df': pd.DataFrame({'image_path': train_paths, 'target': train_labels_encoded}),
        'target_col': 'target',
        'task_type': TaskType.COMPUTER_VISION,
        'dataset_profile': DatasetProfile(
            n_samples=250, n_features=1, n_missing=0, missing_percentage=0.0,
            n_numeric=0, n_categorical=0, n_datetime=0, n_text=0,
            detected_data_type=DataType.IMAGE
        ),
        'X_train': train_paths,
        'y_train': np.array(train_labels_encoded),
        'X_test': test_paths_filtered,
        'y_test': np.array(test_labels_encoded),
        'config': None,
        'results': {},
        'errors_log': [],
        'analysis_steps': []
    }
    
    # Inject DL Model Recommendation
    state['recommendations'] = [
        ModelRecommendation(
            name='simple_cnn',
            category=ModelCategory.COMPUTER_VISION,
            priority=1,
            rationale='Fast baseline CNN for image classification',
            hyperparameters={'epochs': 5, 'batch_size': 32, 'lr': 0.001},
            estimated_training_time='1m',
            requires_gpu=True,
            library='torch'
        )
    ]
    
    print("  [NODE] Running train_dl_model (Deep Learning factory)...")
    try:
        new_state = orchestrator.train_dl_model(state)
        
        if new_state.get('model'):
            print("\n" + "="*72)
            print("  [SUCCESS] Computer Vision Model Trained Successfully!")
            print("="*72)
            
            metrics = new_state.get('metrics', {})
            orchestrator._print_metrics_table('simple_cnn (CIFAR100)', metrics)
            
            # Register the model
            from automl.serving.registry import registry
            model_id = registry.register_model(
                model_obj=new_state['model'],
                model_name="cifar100_simple_cnn",
                task_type=TaskType.COMPUTER_VISION.value,
                framework="torch",
                metrics=metrics,
                features=["image_rgb_32x32"],
                target="class_100",
                tags=["cv", "cifar100", "demo"]
            )
            print(f"  [REGISTRY] CV model registered with ID: {model_id}")
            
        else:
            print("  [ERROR] Model training failed.")
            if new_state.get('errors_log'):
                print("  Logs:", new_state['errors_log'])
                
    except Exception as e:
        print("  [FATAL] Exception occurred:", e)

if __name__ == "__main__":
    main()
