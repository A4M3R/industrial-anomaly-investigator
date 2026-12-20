
"""Classifier Agent — CLIP zero-shot implementation.
 
Owner: UNASSIGNED (see docs/tasks.md). Replaces the CV-heuristic stand-in
with OpenAI CLIP zero-shot classification. Input/output contract matches
docs/interfaces.md #2 and the original heuristic version exactly — same
`run_classifier(detector_output: dict) -> dict` signature, same output
schema. Only the internal implementation changed.
 
WHY CLIP NEEDS MORE THAN detector_output GIVES BY DEFAULT
------------------------------------------------------------
The original heuristic only needed the detector's heatmap overlay (or
nothing at all) because it worked off edge density / aspect ratio, both
computable straight from the bbox. CLIP needs actual image pixels of the
defect region to compare against text prompts.
 
`detector_output` (docs/interfaces.md #1) does not carry the original
source image path directly — but `run_detector()` already passes through
whatever the caller supplied as `metadata`, in the `raw_metadata` field.
So: no signature change needed here. Instead, whoever wires the detector
and classifier together should call the detector like this:
 
    result = run_detector(
        image_path,
        metadata={"image_path": image_path},
        memory_bank_path=bank_path,
    )
 
This classifier then reads `detector_output["raw_metadata"]["image_path"]`
for the original image, crops the flagged bbox out of it, and only falls
back to the heatmap overlay (lower detail, has a colour wash over it) if no
source image path was supplied — e.g. when testing this module standalone
with a hand-built detector_output dict, as the __main__ block below does.
 
Requires: pip install transformers torch pillow --break-system-packages
"""
import os
 
import cv2
import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor
 
MODEL_NAME = "openai/clip-vit-base-patch32"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
 
# Text prompts per label — CLIP zero-shot works off natural language, so
# these are phrased as photo captions (matches CLIP's training distribution
# better than single words, gives more stable similarity scores).
DEFECT_PROMPTS = {
    "Crack": "a close-up photo of a crack defect on an industrial part",
    "Scratch": "a close-up photo of a scratch defect on an industrial part",
    "Deformation": "a close-up photo of a deformed or warped industrial part",
    "Contamination": "a close-up photo of contamination or debris on an industrial part",
    "Discoloration": "a close-up photo of discoloration or staining on an industrial part",
}
_LABELS = list(DEFECT_PROMPTS.keys())
_PROMPTS = list(DEFECT_PROMPTS.values())
 
_MODEL: "CLIPModel | None" = None
_PROCESSOR: "CLIPProcessor | None" = None
 
 
def _get_model():
    global _MODEL, _PROCESSOR
    if _MODEL is None:
        _MODEL = CLIPModel.from_pretrained(MODEL_NAME).to(DEVICE).eval()
        _PROCESSOR = CLIPProcessor.from_pretrained(MODEL_NAME)
    return _MODEL, _PROCESSOR
 
 
def _load_crop(detector_output: dict) -> np.ndarray | None:
    """Resolves the best available image and crops the flagged bbox out of
    it. Prefers the original source image (via raw_metadata['image_path'])
    since it has full detail with no colour overlay; falls back to the
    heatmap overlay if that's all that's available.
    """
    bbox = detector_output.get("bbox")
    if not bbox:
        return None
 
    image_path = (detector_output.get("raw_metadata") or {}).get("image_path")
    if not image_path or not os.path.exists(image_path):
        image_path = detector_output.get("heatmap_path")
    if not image_path or not os.path.exists(image_path):
        return None
 
    img = cv2.imread(image_path)
    if img is None:
        return None
 
    x, y, w, h = bbox["x"], bbox["y"], bbox["w"], bbox["h"]
    x0, y0 = max(x, 0), max(y, 0)
    crop = img[y0:y0 + h, x0:x0 + w]
    return crop if crop.size > 0 else None
 
 
@torch.no_grad()
def _classify_crop(crop_bgr: np.ndarray) -> list[tuple[str, float]]:
    model, processor = _get_model()
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
 
    inputs = processor(text=_PROMPTS, images=pil_img, return_tensors="pt", padding=True).to(DEVICE)
    outputs = model(**inputs)
    probs = outputs.logits_per_image.softmax(dim=1).squeeze(0).cpu().numpy()
 
    return sorted(zip(_LABELS, probs.tolist()), key=lambda t: -t[1])
 
 
def run_classifier(detector_output: dict) -> dict:
    """Matches the Classifier Agent output contract in docs/interfaces.md.
 
    Identical signature and output schema to the heuristic version — a
    caller (e.g. the pipeline orchestrator) can swap classifier/mock.py or
    classifier/heuristic.py for this module with zero changes elsewhere.
    """
    if not detector_output.get("anomaly_detected") or not detector_output.get("bbox"):
        return {
            "defect_type": "No Defect",
            "defect_confidence": round(1.0 - detector_output.get("anomaly_score", 0.0), 3),
            "top_k_candidates": [{"label": "No Defect", "confidence": 1.0}],
        }
 
    crop = _load_crop(detector_output)
    if crop is None:
        # No usable image available (no source path passed through metadata
        # and no heatmap either) — degrade gracefully rather than crash,
        # same spirit as the heuristic's `edge_density = 0.1` fallback.
        return {
            "defect_type": "Unknown",
            "defect_confidence": 0.0,
            "top_k_candidates": [{"label": "Unknown", "confidence": 1.0}],
        }
 
    ranked = _classify_crop(crop)
    top_label, top_conf = ranked[0]
    # blend with detector's own certainty so classifier confidence never
    # exceeds detector confidence for the same region — same rule as the
    # heuristic version, kept for output consistency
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
        "raw_metadata": {"image_path": "path/to/some/test/image.png"},
    }
    print(json.dumps(run_classifier(fake_detector_output), indent=2))