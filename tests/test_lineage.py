"""
tests/test_lineage.py — Lineage Tracker Unit Tests
"""

import sys
import os
import shutil
import pytest
from pathlib import Path
from automl_lineage import LineageTracker, track_node, NodeStatus, LineageEvent


@pytest.fixture
def tmp_output_dir():
    dir_path = Path("./automl_outputs/test_lineage_run")
    if dir_path.exists():
        shutil.rmtree(dir_path)
    yield str(dir_path)
    if dir_path.exists():
        shutil.rmtree(dir_path)


def test_lineage_happy_path(tmp_output_dir):
    tracker = LineageTracker(output_dir=tmp_output_dir)
    assert tracker.run_id is not None
    assert tracker.graph.status == "running"

    state_in = {"X_train": None, "y_train": None, "task_type": "binary_classification"}
    tracker.begin_node("load_data", "Load & Validate Data", state_in)
    
    # Simulate processing and modifying state
    state_out = dict(state_in)
    state_out["task_type"] = "regression"
    
    # Log events
    events = [
        LineageEvent(
            seq=0,
            timestamp="2026-07-06T12:00:00",
            node_name="load_data",
            field="task_type",
            before_repr="'binary_classification'",
            after_repr="'regression'",
            delta_summary="changed task",
        )
    ]
    tracker.record_events("load_data", events)
    tracker.end_node("load_data", state_out)

    paths = tracker.finalise()
    
    # Assertions
    assert tracker.graph.status == "completed"
    assert "json" in paths
    assert "mermaid" in paths
    assert "plotly" in paths
    assert "report" in paths

    assert Path(paths["json"]).exists()
    assert Path(paths["mermaid"]).exists()
    assert Path(paths["report"]).exists()


def test_lineage_decorator(tmp_output_dir):
    tracker = LineageTracker(output_dir=tmp_output_dir)
    try:
        @track_node(tracker, "Custom Node Title")
        def my_dummy_node(state):
            state["score"] = 0.95
            return state

        initial_state = {"score": 0.0}
        final_state = my_dummy_node(initial_state)

        assert final_state["score"] == 0.95
        assert len(tracker.graph.nodes) == 1
        node = tracker.graph.nodes[0]
        assert node.name == "my_dummy_node"
        assert node.display_label == "Custom Node Title"
        assert node.status == NodeStatus.COMPLETED
        assert len(node.events) == 1
        assert node.events[0].field == "score"
    finally:
        tracker.close()


def test_lineage_crash_handling(tmp_output_dir):
    tracker = LineageTracker(output_dir=tmp_output_dir)
    try:
        @track_node(tracker, "Faulty Node")
        def faulty_node(state):
            raise ValueError("Injected runtime failure")

        with pytest.raises(ValueError, match="Injected runtime failure"):
            faulty_node({})

        assert len(tracker.graph.nodes) == 1
        node = tracker.graph.nodes[0]
        assert node.status == NodeStatus.FAILED
        assert node.error_type == "ValueError"
        assert "Injected runtime failure" in node.error_message
        assert tracker.graph.crash_node == "faulty_node"
    finally:
        tracker.close()
