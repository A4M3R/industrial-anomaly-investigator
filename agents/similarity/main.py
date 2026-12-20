"""Similarity / Retrieval Agent — Owner: Member 4.

CLIP-embedding implementation. Replaces the one-hot-plus-noise placeholder
with real image embeddings: each case in the case DB (data/case_db.json) is
embedded from its actual image using CLIP's vision encoder, and queries are
embedded from the actual flagged defect crop the same way. Retrieval is
cosine similarity (inner product on L2-normalized vectors) via a FAISS
IndexFlatIP. Input/output contract matches docs/interfaces.md #3 and the
placeholder version exactly — same `run_similarity(detector_output,
classifier_output, top_k=3)` signature, same output schema.

WHY THIS NEEDS A REAL IMAGE (same issue as the CLIP classifier)
------------------------------------------------------------------
`detector_output` doesn't carry the source image path by default. Whoever
calls the detector needs to pass it through as metadata:

    run_detector(image_path, metadata={"image_path": image_path}, ...)

This agent then reads `detector_output["raw_metadata"]["image_path"]`,
crops the flagged bbox out of it, and embeds that crop with CLIP.

FALLBACK WHEN NO IMAGE IS AVAILABLE
------------------------------------------------------------------
CLIP's text encoder shares the same embedding space as its image encoder.
So if no source image/crop is available (e.g. this agent is run in
isolation, or metadata wasn't wired through yet), we embed the defect
type's text description instead and compare that against the case DB's
image embeddings. Same model, same space — less precise than a real crop,
but still a meaningful similarity signal rather than a hard failure.

CASE DB IMAGES
------------------------------------------------------------------
Each entry in case_db.json needs a real `image_path` pointing to an actual
defect image (crop or full photo — a representative image of that case).
This is a real requirement now, unlike the placeholder version which never
touched pixels.

Requires: pip install transformers torch pillow faiss-cpu --break-system-packages
"""
import hashlib
import json
import os

import cv2
import faiss
import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

MODEL_NAME = "openai/clip-vit-base-patch32"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

CASE_DB_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "data", "case_db.json")
EMBEDDING_CACHE_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "data", "case_db_embeddings.npz")

_MODEL: "CLIPModel | None" = None
_PROCESSOR: "CLIPProcessor | None" = None


def _get_model():
    global _MODEL, _PROCESSOR
    if _MODEL is None:
        _MODEL = CLIPModel.from_pretrained(MODEL_NAME).to(DEVICE).eval()
        _PROCESSOR = CLIPProcessor.from_pretrained(MODEL_NAME)
    return _MODEL, _PROCESSOR


def _normalize(vec: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 0 else vec


@torch.no_grad()
def _embed_image(image_bgr: np.ndarray) -> np.ndarray:
    model, processor = _get_model()
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    inputs = processor(images=pil_img, return_tensors="pt").to(DEVICE)
    features = model.get_image_features(**inputs)
    return _normalize(features.squeeze(0).cpu().numpy().astype("float32"))


@torch.no_grad()
def _embed_text(text: str) -> np.ndarray:
    model, processor = _get_model()
    inputs = processor(
        text=[text],
        return_tensors="pt",
        padding=True
    ).to(DEVICE)

    features = model.get_text_features(**inputs)

    return _normalize(
        features.squeeze(0).cpu().numpy().astype("float32")
    )


def _load_query_crop(detector_output: dict) -> np.ndarray | None:
    """Same crop-resolution pattern as the CLIP classifier: prefer the real
    source image via raw_metadata, fall back to the heatmap overlay."""
    bbox = detector_output.get("bbox")
    image_path = (detector_output.get("raw_metadata") or {}).get("image_path")
    if not image_path or not os.path.exists(image_path):
        image_path = detector_output.get("heatmap_path")
    if not image_path or not os.path.exists(image_path):
        return None

    img = cv2.imread(image_path)
    if img is None:
        return None
    if not bbox:
        return img

    x, y, w, h = bbox["x"], bbox["y"], bbox["w"], bbox["h"]
    x0, y0 = max(x, 0), max(y, 0)
    crop = img[y0:y0 + h, x0:x0 + w]
    return crop if crop.size > 0 else img


def _load_case_db() -> list[dict]:
    with open(CASE_DB_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def _case_db_fingerprint(cases: list[dict]) -> str:
    """Cheap content hash so the embedding cache invalidates itself if
    case_db.json changes (new/removed/edited cases)."""
    blob = json.dumps(cases, sort_keys=True).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _build_case_embeddings(cases: list[dict]) -> np.ndarray:
    """Embeds every case's real image with CLIP, using a disk cache keyed
    off a content hash of case_db.json so repeated runs don't re-embed
    unchanged cases every time.
    """
    fingerprint = _case_db_fingerprint(cases)

    if os.path.exists(EMBEDDING_CACHE_PATH):
        cached = np.load(EMBEDDING_CACHE_PATH, allow_pickle=True)
        if str(cached["fingerprint"]) == fingerprint:
            return cached["embeddings"]

    vectors = []
    for case in cases:
        case_image_path = case.get("image_path")
        img = cv2.imread(case_image_path) if case_image_path and os.path.exists(case_image_path) else None
        if img is not None:
            vectors.append(_embed_image(img))
        else:
            # Case has no readable image on disk — fall back to embedding
            # its defect_type text so it still participates in retrieval,
            # rather than silently dropping it from the case DB.
            vectors.append(_embed_text(f"a photo of a {case.get('defect_type', 'defect')} defect"))

    embeddings = np.stack(vectors).astype("float32")
    os.makedirs(os.path.dirname(EMBEDDING_CACHE_PATH), exist_ok=True)
    np.savez(EMBEDDING_CACHE_PATH, embeddings=embeddings, fingerprint=fingerprint)
    return embeddings


def _build_index(embeddings: np.ndarray) -> "faiss.IndexFlatIP":
    # Vectors are already L2-normalized, so inner product == cosine similarity.
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    return index


_CASES = _load_case_db()
_CASE_EMBEDDINGS = _build_case_embeddings(_CASES)
_INDEX = _build_index(_CASE_EMBEDDINGS)


def run_similarity(detector_output: dict, classifier_output: dict, top_k: int = 3) -> dict:
    """Matches the Similarity Agent output contract in docs/interfaces.md.

    Same signature and output schema as the placeholder version.
    """
    if classifier_output.get("defect_type") in (None, "No Defect", "Unknown"):
        return {"similar_cases": []}

    crop = _load_query_crop(detector_output)
    if crop is not None:
        query_vec = _embed_image(crop)
    else:
        # No image available at all — fall back to a text embedding of the
        # defect type, in the same CLIP space as the case DB's image
        # embeddings, rather than failing outright.
        query_vec = _embed_text(f"a photo of a {classifier_output['defect_type']} defect")

    query_vec = query_vec.reshape(1, -1)
    k = min(top_k, len(_CASES))
    similarities, indices = _INDEX.search(query_vec, k)

    similar_cases = []
    for sim, idx in zip(similarities[0], indices[0]):
        if idx < 0:
            continue
        case = _CASES[idx]
        similar_cases.append(
            {
                "case_id": case["case_id"],
                "similarity_score": round(float(sim), 3),  # cosine similarity, range [-1, 1]
                "defect_type": case["defect_type"],
                "image_path": case["image_path"],
                "known_root_cause": case["known_root_cause"],
            }
        )
    return {"similar_cases": similar_cases}


if __name__ == "__main__":
    fake_detector_output = {
        "anomaly_detected": True,
        "anomaly_score": 0.89,
        "heatmap_path": None,
        "bbox": {"x": 10, "y": 10, "w": 20, "h": 60},
        "raw_metadata": {"image_path": "path/to/some/test/image.png"},
    }
    fake_classifier_output = {"defect_type": "Crack", "defect_confidence": 0.9}
    print(json.dumps(run_similarity(fake_detector_output, fake_classifier_output), indent=2))