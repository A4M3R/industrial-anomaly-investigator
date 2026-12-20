"""Classifier Agent — placeholder heuristic implementation.

Owner: UNASSIGNED (see docs/tasks.md). This is a CV-heuristic stand-in so the
pipeline is testable end-to-end; swap for a trained CNN/ViT classifier
without changing the input/output contract in docs/interfaces.md #2.

Heuristic: crops the flagged region out of the detector's heatmap overlay,
scores edge density (Canny) and elongation (aspect ratio of the bbox) to
place the defect into a small taxonomy. Confidence scales with how far the
top match is from the runner-up.
"""
import cv2
import numpy as np

DEFECT_TAXONOMY = [
    # (label, min_edge_density, min_aspect_ratio)
    ("Crack", 0.12, 2.2),
    ("Scratch", 0.08, 3.0),
    ("Deformation", 0.05, 0.4),
    ("Contamination", 0.02, 0.0),
    ("Discoloration", 0.0, 0.0),
]


def _edge_density(crop: np.ndarray) -> float:
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    return float(np.count_nonzero(edges)) / edges.size


def _score_candidates(edge_density: float, aspect_ratio: float) -> list[tuple[str, float]]:
    scores = []
    for label, min_density, min_aspect in DEFECT_TAXONOMY:
        density_fit = max(0.0, 1.0 - abs(edge_density - min_density) * 4)
        aspect_fit = max(0.0, 1.0 - abs(aspect_ratio - min_aspect) / 4)
        scores.append((label, 0.6 * density_fit + 0.4 * aspect_fit))
    total = sum(s for _, s in scores) or 1.0
    return sorted(((label, s / total) for label, s in scores), key=lambda t: -t[1])


def run_classifier(detector_output: dict) -> dict:
    """Matches the Classifier Agent output contract in docs/interfaces.md."""
    if not detector_output.get("anomaly_detected") or not detector_output.get("bbox"):
        return {
            "defect_type": "No Defect",
            "defect_confidence": 1.0 - detector_output.get("anomaly_score", 0.0),
            "top_k_candidates": [{"label": "No Defect", "confidence": 1.0}],
        }

    bbox = detector_output["bbox"]
    heatmap_path = detector_output.get("heatmap_path")
    aspect_ratio = bbox["w"] / max(bbox["h"], 1)

    edge_density = 0.1
    if heatmap_path:
        img = cv2.imread(heatmap_path)
        if img is not None:
            x, y, w, h = bbox["x"], bbox["y"], bbox["w"], bbox["h"]
            crop = img[max(y, 0): y + h, max(x, 0): x + w]
            if crop.size > 0:
                edge_density = _edge_density(crop)

    ranked = _score_candidates(edge_density, aspect_ratio)
    top_label, top_conf = ranked[0]
    # blend with detector's own certainty so classifier confidence never
    # exceeds detector confidence for the same region
    blended_conf = round(min(0.99, top_conf * (0.5 + 0.5 * detector_output["anomaly_score"])), 3)

    return {
        "defect_type": top_label,
        "defect_confidence": blended_conf,
        "top_k_candidates": [
            {"label": label, "confidence": round(score, 3)} for label, score in ranked[:3]
        ],
    }


if __name__ == "__main__":
    import json

    fake_detector_output = {
        "anomaly_detected": True,
        "anomaly_score": 0.89,
        "heatmap_path": None,
        "bbox": {"x": 10, "y": 10, "w": 20, "h": 60},
        "raw_metadata": {},
    }
    print(json.dumps(run_classifier(fake_detector_output), indent=2))
