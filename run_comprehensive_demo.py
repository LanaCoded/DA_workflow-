import pandas as pd
import numpy as np
from sklearn.datasets import make_regression, make_classification, make_blobs
from automl_pipeline import AutoMLPipeline
from automl_core import TaskType

def run_all_tasks():
    print("="*80)
    print(" ENTERPRISE AUTOML: COMPREHENSIVE DATA SCIENCE CAPABILITY DEMO")
    print("="*80)
    
    pipeline = AutoMLPipeline(budget="fast", hpo_method="random", hpo_trials=2, open_dashboard=False)

    # ---------------------------------------------------------
    # 1. REGRESSION TASK
    # ---------------------------------------------------------
    print("\n\n" + "="*80)
    print(" TASK 1: TABULAR REGRESSION")
    print("="*80)
    X, y = make_regression(n_samples=200, n_features=10, noise=0.1, random_state=42)  # type: ignore
    df_reg = pd.DataFrame(X, columns=[f"feature_{i}" for i in range(10)])
    df_reg['target'] = y
    pipeline.orchestrator.run({'df': df_reg, 'target_col': 'target', 'task_type': TaskType.REGRESSION})
    
    # ---------------------------------------------------------
    # 2. MULTICLASS CLASSIFICATION TASK
    # ---------------------------------------------------------
    print("\n\n" + "="*80)
    print(" TASK 2: MULTICLASS CLASSIFICATION")
    print("="*80)
    X, y = make_classification(n_samples=200, n_features=10, n_classes=3, n_informative=5, random_state=42)
    df_clf = pd.DataFrame(X, columns=[f"feature_{i}" for i in range(10)])
    df_clf['target'] = y
    pipeline.orchestrator.run({'df': df_clf, 'target_col': 'target', 'task_type': TaskType.MULTICLASS_CLASSIFICATION})

    # ---------------------------------------------------------
    # 3. UNSUPERVISED CLUSTERING TASK
    # ---------------------------------------------------------
    print("\n\n" + "="*80)
    print(" TASK 3: UNSUPERVISED CLUSTERING")
    print("="*80)
    X, _ = make_blobs(n_samples=200, centers=3, n_features=5, random_state=42)
    df_cluster = pd.DataFrame(X, columns=[f"feat_{i}" for i in range(5)])
    # Clustering does not require a target column, we pass target_col=None
    pipeline.orchestrator.run({'df': df_cluster, 'target_col': None, 'task_type': TaskType.CLUSTERING})

    # ---------------------------------------------------------
    # 4. NATURAL LANGUAGE PROCESSING (NLP)
    # ---------------------------------------------------------
    print("\n\n" + "="*80)
    print(" TASK 4: NLP TEXT CLASSIFICATION")
    print("="*80)
    texts = [
        "I absolutely loved this product, it works perfectly!",
        "Terrible experience, broke after one use.",
        "Highly recommended, excellent build quality.",
        "Do not buy this, it is a scam.",
        "It's okay, does the job but nothing special.",
        "Best purchase I've made all year!",
        "Waste of money, completely useless.",
        "The customer service was great and the item is good."
    ] * 10  # Multiply to get some volume
    labels = [1, 0, 1, 0, 1, 1, 0, 1] * 10
    df_nlp = pd.DataFrame({'review': texts, 'sentiment': labels})
    
    # Run Orchestrator explicitly for NLP
    pipeline.orchestrator.run({'df': df_nlp, 'target_col': 'sentiment', 'task_type': TaskType.NLP})

    # ---------------------------------------------------------
    # 5. TIME-SERIES FORECASTING
    # ---------------------------------------------------------
    print("\n\n" + "="*80)
    print(" TASK 5: TIME-SERIES FORECASTING")
    print("="*80)
    dates = pd.date_range(start='2020-01-01', periods=100, freq='D')
    values = np.sin(np.arange(100) * 0.1) * 10 + np.random.normal(0, 1, 100) + np.arange(100) * 0.5
    df_ts = pd.DataFrame({'date': dates, 'sales': values})
    
    # Run Orchestrator explicitly for Time-Series
    pipeline.orchestrator.run({'df': df_ts, 'target_col': 'sales', 'task_type': TaskType.TIMESERIES_FORECASTING, 'time_col': 'date'})
    
    print("\n\n" + "="*80)
    print(" ALL DATA SCIENCE DOMAINS EXECUTED SUCCESSFULLY")
    print("="*80)
    
if __name__ == "__main__":
    run_all_tasks()
