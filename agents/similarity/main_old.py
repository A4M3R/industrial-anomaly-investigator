"""Similarity / Retrieval Agent — Owner: Member 4.

Backed by a FAISS index over a small seeded case DB (data/case_db.json,
synthetic for demo). Real deployments would embed the actual defect crop
(e.g. a CNN feature vector); here each case is embedded as a one-hot over a
canonical defect category plus deterministic per-case noise, which is enough
to demonstrate meaningful nearest-neighbor ranking without a trained
embedding model. Swap `_embed_case` / `_embed_query` for real image
embeddings without touching the input/output contract.
"""
import json
import os

import faiss
import numpy as np

CANONICAL_LABELS = ["crack", "scratch", "contamination", "deformation", "discoloration"]
DIM = len(CANONICAL_LABELS) + 1  # +1 for "other"

CASE_DB_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "data", "case_db.json")


def _canonicalize(label: str) -> str:
    label_lower = label.lower()
    for canon in CANONICAL_LABELS:
        if canon in label_lower:
            return canon
    return "other"


def _embed(label: str, noise_seed: int | None = None) -> np.ndarray:
    canon = _canonicalize(label)
    idx = CANONICAL_LABELS.index(canon) if canon in CANONICAL_LABELS else DIM - 1
    vec = np.zeros(DIM, dtype="float32")
    vec[idx] = 1.0
    if noise_seed is not None:
        rng = np.random.RandomState(noise_seed % (2**32))
        vec += rng.normal(0, 0.05, size=DIM).astype("float32")
    return vec


def _load_case_db() -> list[dict]:
    with open(CASE_DB_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def _build_index(cases: list[dict]) -> "faiss.IndexFlatL2":
    index = faiss.IndexFlatL2(DIM)
    vectors = np.stack([_embed(c["defect_type"], noise_seed=hash(c["case_id"])) for c in cases])
    index.add(vectors)
    return index


_CASES = _load_case_db()
_INDEX = _build_index(_CASES)


def run_similarity(detector_output: dict, classifier_output: dict, top_k: int = 3) -> dict:
    """Matches the Similarity Agent output contract in docs/interfaces.md."""
    if classifier_output.get("defect_type") in (None, "No Defect"):
        return {"similar_cases": []}

    query_vec = _embed(classifier_output["defect_type"]).reshape(1, -1)
    k = min(top_k, len(_CASES))
    distances, indices = _INDEX.search(query_vec, k)

    similar_cases = []
    for dist, idx in zip(distances[0], indices[0]):
        if idx < 0:
            continue
        case = _CASES[idx]
        similarity_score = round(float(1.0 / (1.0 + dist)), 3)
        similar_cases.append(
            {
                "case_id": case["case_id"],
                "similarity_score": similarity_score,
                "defect_type": case["defect_type"],
                "image_path": case["image_path"],
                "known_root_cause": case["known_root_cause"],
            }
        )
    return {"similar_cases": similar_cases}


if __name__ == "__main__":
    fake_detector_output = {"anomaly_detected": True, "anomaly_score": 0.89}
    fake_classifier_output = {"defect_type": "Crack", "defect_confidence": 0.9}
    print(json.dumps(run_similarity(fake_detector_output, fake_classifier_output), indent=2))
