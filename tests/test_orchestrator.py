import pytest
import pandas as pd
from automl_core import TaskType
from automl_orchestrator import AutoMLOrchestrator

def test_orchestrator_initialization():
    orchestrator = AutoMLOrchestrator(budget='fast')
    assert orchestrator.budget == 'fast'
    assert orchestrator.test_size == 0.2
    
    assert orchestrator.test_size == 0.2

def test_orchestrator_graph_execution():
    orchestrator = AutoMLOrchestrator(budget='fast', hpo_method='random', hpo_trials=2)
    
    # Create simple synthetic dataset
    from sklearn.datasets import make_classification
    X, y = make_classification(n_samples=100, n_features=4, random_state=42)
    df = pd.DataFrame(X, columns=['f1', 'f2', 'f3', 'f4'])
    df['target'] = y
    
    # Run pipeline
    state = orchestrator.run({'df': df, 'target_col': 'target', 'task_type': TaskType.BINARY_CLASSIFICATION}, include_hpo=True, include_benchmark=True)
    
    # Check output state
    assert state['model'] is not None
    
    # Ensure all nodes executed (check analysis_steps)
    steps = "\n".join(state['analysis_steps'])
    assert "Profile complete" in steps
    assert "Routed" in steps
    assert "Preprocessing complete" in steps
    assert "Benchmark complete" in steps
    assert "HPO complete" in steps
