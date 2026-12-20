"""LangGraph orchestration wiring the five agents into one pipeline.

Node order: Detector -> Classifier -> Similarity -> Root Cause -> Explainer.
Each node calls one agent function and writes its output into the shared
state dict under its own key (docs/interfaces.md "Orchestration" section).
"""
from typing import TypedDict

from langgraph.graph import END, StateGraph

from agents.classifier.main import run_classifier
from agents.detector.mock import run_detector as run_detector_mock
from agents.explainer.main import run_explainer
from agents.root_cause.main import run_root_cause
from agents.similarity.main import run_similarity


class PipelineState(TypedDict, total=False):
    image_path: str
    metadata: dict
    detector: dict
    classifier: dict
    similarity: dict
    root_cause: dict
    explainer: dict


def _detector_node(state: PipelineState) -> dict:
    result = run_detector_mock(state["image_path"], state.get("metadata"))
    return {"detector": result}


def _classifier_node(state: PipelineState) -> dict:
    return {"classifier": run_classifier(state["detector"])}


def _similarity_node(state: PipelineState) -> dict:
    return {"similarity": run_similarity(state["detector"], state["classifier"])}


def _root_cause_node(state: PipelineState) -> dict:
    result = run_root_cause(state["detector"], state["classifier"], state["similarity"])
    return {"root_cause": result}


def _explainer_node(state: PipelineState) -> dict:
    result = run_explainer(state["detector"], state["classifier"], state["similarity"], state["root_cause"])
    return {"explainer": result}


def build_graph():
    graph = StateGraph(PipelineState)
    graph.add_node("detector", _detector_node)
    graph.add_node("classifier", _classifier_node)
    graph.add_node("similarity", _similarity_node)
    graph.add_node("root_cause", _root_cause_node)
    graph.add_node("explainer", _explainer_node)

    graph.set_entry_point("detector")
    graph.add_edge("detector", "classifier")
    graph.add_edge("classifier", "similarity")
    graph.add_edge("similarity", "root_cause")
    graph.add_edge("root_cause", "explainer")
    graph.add_edge("explainer", END)

    return graph.compile()


def run_pipeline(image_path: str, metadata: dict | None = None) -> PipelineState:
    app = build_graph()
    return app.invoke({"image_path": image_path, "metadata": metadata or {}})


if __name__ == "__main__":
    import json
    import sys

    path = sys.argv[1] if len(sys.argv) > 1 else "sample.jpg"
    result = run_pipeline(path, {"machine_id": "M-01", "component": "gear"})
    print(json.dumps(result, indent=2))
