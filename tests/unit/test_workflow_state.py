from typing import get_type_hints

from app.rag.workflow.state import RagWorkflowState


def test_workflow_state_has_expected_fields():
    hints = get_type_hints(RagWorkflowState)

    expected_fields = {
        "question",
        "top_k",
        "retrieved_chunks",
        "context",
        "answer",
        "llm_usage",
        "llm_model",
        "validation_passed",
        "validation_error",
    }

    assert expected_fields == set(hints)


def test_workflow_state_accepts_initial_input():
    state: RagWorkflowState = {
        "question": "What is photogrammetry?",
        "top_k": 5,
    }

    assert state["question"] == "What is photogrammetry?"
    assert state["top_k"] == 5
