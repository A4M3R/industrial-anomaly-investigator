"""Detector Agent — Owner: Lekha.

THREE INTERCHANGEABLE DETECTION STRATEGIES
------------------------------------------------------------------
All match the same output contract in docs/interfaces.md #1, so they're
drop-in replacements for each other and directly comparable via the same
evaluate()/compare() harness:

  1. few_shot / resnet18  — PatchCore-lite (original). ResNet18 patch
     features + a per-category memory bank built from known-good reference
     images. No training, but needs reference images per object.

  2. few_shot / dinov2    — same memory-bank approach, swapped to DINOv2
     (a self-supervised ViT foundation model) patch features instead of
     ImageNet-ResNet18. Generally more discriminative on objects/materials
     that look unlike typical ImageNet photos, at the cost of a heavier
     model. Still needs reference images per object.

  3. zero_shot            — WinCLIP-lite. No reference images or memory
     bank at all. Uses CLIP's shared image-text embedding space with
     normal/anomaly prompt pairs, scored per sliding window for coarse
     localization. Works on any object type immediately — including ones
     never seen before — at some accuracy cost vs. the few-shot modes.

  4. hybrid                — uses few_shot (dinov2 by default) when a
     memory bank exists for that image's category, otherwise falls back to
     zero_shot automatically. This is the practical "generalizes to any
     object" mode: best available accuracy when reference images exist,
     graceful degradation to zero-shot when they don't.

Use the `compare` CLI command to build/evaluate few_shot (both backbones)
and zero_shot on one category and see real precision/recall/F1/accuracy
side by side before picking a default for the pipeline.

DATASET INPUT
------------------------------------------------------------------
This module does NOT ship, download, or assume any dataset. Every function
that needs images takes an explicit path from the caller (MVTec AD-style
<dataset_root>/<category>/{train/good, test/<label>} or an arbitrary
--good-dir). See resolve_train_good_dir / resolve_test_dirs.

Requires: pip install torch torchvision transformers opencv-python --break-system-packages
"""
import argparse
import json
import os

import cv2
import numpy as np
import torch
import torchvision.transforms as T
from torchvision.models import ResNet18_Weights, resnet18
from transformers import AutoImageProcessor, AutoModel, CLIPModel, CLIPProcessor
from PIL import Image

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")

_RESNET_TRANSFORM = T.Compose([
    T.ToPILImage(),
    T.Resize((256, 256)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

CLIP_MODEL_NAME = "openai/clip-vit-base-patch32"
DINOV2_MODEL_NAME = "facebook/dinov2-base"


# --------------------------------------------------------------------------
# Dataset resolution helpers — turn a user-supplied path/category into a
# concrete list of image files. No dataset is bundled; everything below
# operates on whatever the caller points it at.
# --------------------------------------------------------------------------

def _list_images(directory: str) -> list[str]:
    if not os.path.isdir(directory):
        raise FileNotFoundError(f"Directory does not exist: {directory}")
    files = [
        os.path.join(directory, f)
        for f in sorted(os.listdir(directory))
        if f.lower().endswith(IMAGE_EXTS)
    ]
    if not files:
        raise ValueError(f"No images with extensions {IMAGE_EXTS} found in {directory}")
    return files


def resolve_train_good_dir(dataset_root: str | None, category: str | None,
                            good_dir: str | None) -> str:
    """Resolves the folder of known-good training images from CLI-style input."""
    if good_dir:
        if dataset_root or category:
            raise ValueError("Pass either --good-dir OR --dataset-root/--category, not both.")
        return good_dir
    if not dataset_root or not category:
        raise ValueError("Must supply --good-dir, or both --dataset-root and --category.")
    path = os.path.join(dataset_root, category, "train", "good")
    if not os.path.isdir(path):
        raise FileNotFoundError(
            f"Expected MVTec AD-style layout but found no folder at {path}. "
            "Check --dataset-root and --category, or use --good-dir directly."
        )
    return path


def resolve_test_dirs(dataset_root: str, category: str) -> dict[str, str]:
    """Returns {label: dir} for every subfolder under <dataset_root>/<category>/test/.
    'good' = negative class, every other subfolder name = positive/anomalous.
    """
    test_root = os.path.join(dataset_root, category, "test")
    if not os.path.isdir(test_root):
        raise FileNotFoundError(f"No test folder found at {test_root}")
    subdirs = {
        name: os.path.join(test_root, name)
        for name in sorted(os.listdir(test_root))
        if os.path.isdir(os.path.join(test_root, name))
    }
    if not subdirs:
        raise ValueError(f"No labeled subfolders found under {test_root}")
    return subdirs


# --------------------------------------------------------------------------
# Few-shot feature extractors (pluggable backbones, same patch-grid output
# shape contract: extract(image_bgr) -> (H', W', C) ndarray)
# --------------------------------------------------------------------------

class _ResNet18Extractor:
    name = "resnet18"

    def __init__(self):
        backbone = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1).to(DEVICE).eval()
        self._features = {}
        backbone.layer2.register_forward_hook(self._hook("layer2"))
        backbone.layer3.register_forward_hook(self._hook("layer3"))
        self.backbone = backbone

    def _hook(self, name):
        def fn(_module, _input, output):
            self._features[name] = output
        return fn

    @torch.no_grad()
    def extract(self, image_bgr: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        tensor = _RESNET_TRANSFORM(rgb).unsqueeze(0).to(DEVICE)
        self.backbone(tensor)
        f2, f3 = self._features["layer2"], self._features["layer3"]
        f3_up = torch.nn.functional.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        merged = torch.cat([f2, f3_up], dim=1)
        return merged.squeeze(0).permute(1, 2, 0).cpu().numpy()


class _DINOv2Extractor:
    name = "dinov2"

    def __init__(self):
        self.processor = AutoImageProcessor.from_pretrained(DINOV2_MODEL_NAME)
        self.model = AutoModel.from_pretrained(DINOV2_MODEL_NAME).to(DEVICE).eval()

    @torch.no_grad()
    def extract(self, image_bgr: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        inputs = self.processor(images=pil_img, return_tensors="pt").to(DEVICE)
        outputs = self.model(**inputs)
        tokens = outputs.last_hidden_state[0, 1:, :]  # drop the CLS token
        side = int(tokens.shape[0] ** 0.5)
        grid = tokens[: side * side].reshape(side, side, -1)
        return grid.cpu().numpy()


_EXTRACTORS: dict[str, object] = {}


def _get_extractor(backbone: str):
    if backbone not in _EXTRACTORS:
        if backbone == "resnet18":
            _EXTRACTORS[backbone] = _ResNet18Extractor()
        elif backbone == "dinov2":
            _EXTRACTORS[backbone] = _DINOv2Extractor()
        else:
            raise ValueError(f"Unknown backbone: {backbone!r}. Use 'resnet18' or 'dinov2'.")
    return _EXTRACTORS[backbone]


# --------------------------------------------------------------------------
# Memory bank (shared by both few-shot backbones — bank content differs,
# structure/usage doesn't)
# --------------------------------------------------------------------------

def build_memory_bank(reference_dir: str, backbone: str = "resnet18",
                       max_patches: int = 20000, seed: int = 0) -> np.ndarray:
    extractor = _get_extractor(backbone)
    all_patches = []
    for path in _list_images(reference_dir):
        img = cv2.imread(path)
        if img is None:
            continue
        emb = extractor.extract(img)
        all_patches.append(emb.reshape(-1, emb.shape[-1]))

    if not all_patches:
        raise ValueError(f"No readable images found in reference_dir={reference_dir}")

    bank = np.concatenate(all_patches, axis=0)
    if bank.shape[0] > max_patches:
        rng = np.random.RandomState(seed)
        idx = rng.choice(bank.shape[0], size=max_patches, replace=False)
        bank = bank[idx]
    return bank.astype("float32")


def save_memory_bank(bank: np.ndarray, path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    np.save(path, bank)


def load_memory_bank(path: str) -> np.ndarray:
    if not os.path.exists(path):
        raise FileNotFoundError(f"No memory bank at {path}. Build one first with build-bank.")
    return np.load(path)


def _meta_path(memory_bank_path: str) -> str:
    return os.path.splitext(memory_bank_path)[0] + "_meta.json"


def calibrate_threshold(reference_dir: str, bank: np.ndarray, backbone: str = "resnet18",
                         percentile: float = 99.5) -> float:
    """Computes a detection threshold from known-good images only, using the
    SAME backbone the bank was built with. Grounds the threshold in what
    'normal' actually looks like for this category, instead of a fixed guess.
    """
    extractor = _get_extractor(backbone)
    normal_scores = []
    for path in _list_images(reference_dir):
        img = cv2.imread(path)
        if img is None:
            continue
        emb = extractor.extract(img)
        raw_map = _anomaly_map(emb, bank)
        normal_scores.append(float(np.percentile(raw_map, 99)))
    if not normal_scores:
        raise ValueError(f"No readable images found in reference_dir={reference_dir}")
    return float(np.percentile(normal_scores, percentile))


def save_bank_meta(memory_bank_path: str, threshold: float, category: str, backbone: str) -> None:
    with open(_meta_path(memory_bank_path), "w") as f:
        json.dump({"score_threshold": threshold, "category": category, "backbone": backbone}, f, indent=2)


def load_bank_meta(memory_bank_path: str, default_threshold: float = 0.5,
                    default_backbone: str = "resnet18") -> dict:
    path = _meta_path(memory_bank_path)
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {"score_threshold": default_threshold, "backbone": default_backbone}


# --------------------------------------------------------------------------
# Shared scoring/localization utilities (backbone-agnostic — operate on any
# (H', W') distance/anomaly map, used by both few-shot and zero-shot modes)
# --------------------------------------------------------------------------

def _anomaly_map(patch_emb: np.ndarray, bank: np.ndarray) -> np.ndarray:
    """(H', W', C) patch embeddings -> (H', W') nearest-neighbor distance map."""
    h, w, c = patch_emb.shape
    flat = patch_emb.reshape(-1, c)
    dists = np.empty(flat.shape[0], dtype="float32")
    batch = 2048
    bank_sq = np.sum(bank**2, axis=1)
    for start in range(0, flat.shape[0], batch):
        chunk = flat[start:start + batch]
        chunk_sq = np.sum(chunk**2, axis=1, keepdims=True)
        d = chunk_sq + bank_sq[None, :] - 2 * chunk @ bank.T
        dists[start:start + batch] = np.min(d, axis=1)
    return np.clip(dists, 0, None).reshape(h, w)


def _bbox_from_map(anomaly_map_full: np.ndarray, threshold: float) -> dict | None:
    mask = (anomaly_map_full >= threshold).astype("uint8") * 255
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(largest)
    return {"x": int(x), "y": int(y), "w": int(w), "h": int(h)}


def _save_heatmap(image_bgr: np.ndarray, anomaly_map_full: np.ndarray, out_path: str) -> None:
    normed = anomaly_map_full / (anomaly_map_full.max() + 1e-8)
    heat = cv2.applyColorMap((normed * 255).astype("uint8"), cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(image_bgr, 0.6, heat, 0.4, 0)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    cv2.imwrite(out_path, overlay)


def _finalize_detection(image_bgr: np.ndarray, image_path: str, full_map: np.ndarray,
                         score_threshold: float, metadata: dict, tag: str) -> dict:
    """Shared tail end of both few-shot and zero-shot detection: score, bbox,
    heatmap, output contract. Keeps the two modes byte-for-byte consistent
    in how they turn a raw anomaly map into the final result dict.
    """
    anomaly_score = float(np.percentile(full_map, 99))
    anomaly_detected = anomaly_score >= score_threshold

    bbox, heatmap_path = None, None
    if anomaly_detected:
        contour_threshold = np.percentile(full_map, 90)
        bbox = _bbox_from_map(full_map, contour_threshold)
        stem = os.path.splitext(os.path.basename(image_path))[0]
        heatmap_path = os.path.abspath(os.path.join(
            os.path.dirname(__file__), "..", "..", "data", "heatmaps", f"{stem}_{tag}_heatmap.png"
        ))
        _save_heatmap(image_bgr, full_map, heatmap_path)

    return {
        "anomaly_detected": anomaly_detected,
        "anomaly_score": round(anomaly_score, 3),
        "heatmap_path": heatmap_path,
        "bbox": bbox,
        "raw_metadata": metadata,
    }


# --------------------------------------------------------------------------
# Mode 1 & 2: few-shot (resnet18 or dinov2), memory-bank based
# --------------------------------------------------------------------------

def run_detector_few_shot(image_path: str, metadata: dict | None = None,
                           memory_bank_path: str | None = None, backbone: str = "resnet18",
                           score_threshold: float = 0.5) -> dict:
    """Matches the Detector Agent output contract in docs/interfaces.md.
    Requires a pre-built memory bank built with the SAME backbone.
    """
    metadata = metadata or {}
    if not memory_bank_path:
        raise ValueError("memory_bank_path is required for few_shot mode — build one with build-bank first.")
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")

    image_bgr = cv2.imread(image_path)
    if image_bgr is None:
        raise ValueError(f"Could not read image at {image_path}")

    bank = load_memory_bank(memory_bank_path)
    extractor = _get_extractor(backbone)
    patch_emb = extractor.extract(image_bgr)
    raw_map = _anomaly_map(patch_emb, bank)
    full_map = cv2.resize(raw_map, (image_bgr.shape[1], image_bgr.shape[0]), interpolation=cv2.INTER_CUBIC)

    return _finalize_detection(image_bgr, image_path, full_map, score_threshold, metadata, tag=f"fewshot_{backbone}")


# --------------------------------------------------------------------------
# Mode 3: zero-shot (WinCLIP-lite) — no memory bank, no reference images
# --------------------------------------------------------------------------

_CLIP_MODEL: "CLIPModel | None" = None
_CLIP_PROCESSOR: "CLIPProcessor | None" = None

NORMAL_PROMPT_TEMPLATES = [
    "a photo of a flawless {obj}",
    "a photo of a perfect {obj}",
    "a photo of a normal {obj} with no defects",
]
ANOMALY_PROMPT_TEMPLATES = [
    "a photo of a damaged {obj}",
    "a photo of a defective {obj}",
    "a photo of a {obj} with a flaw or anomaly",
]


def _get_clip():
    global _CLIP_MODEL, _CLIP_PROCESSOR
    if _CLIP_MODEL is None:
        _CLIP_MODEL = CLIPModel.from_pretrained(CLIP_MODEL_NAME).to(DEVICE).eval()
        _CLIP_PROCESSOR = CLIPProcessor.from_pretrained(CLIP_MODEL_NAME)
    return _CLIP_MODEL, _CLIP_PROCESSOR


@torch.no_grad()
def _clip_prompt_embeddings(object_name: str | None) -> tuple[np.ndarray, np.ndarray]:
    model, processor = _get_clip()
    obj = object_name or "object"
    normal_prompts = [t.format(obj=obj) for t in NORMAL_PROMPT_TEMPLATES]
    anomaly_prompts = [t.format(obj=obj) for t in ANOMALY_PROMPT_TEMPLATES]
    inputs = processor(text=normal_prompts + anomaly_prompts, return_tensors="pt", padding=True).to(DEVICE)
    features = model.get_text_features(**inputs)

    features = features / features.norm(dim=-1, keepdim=True)

      

    
    n_normal = len(normal_prompts)
    normal_emb = features[:n_normal].mean(dim=0)
    anomaly_emb = features[n_normal:].mean(dim=0)
    normal_emb = (normal_emb / normal_emb.norm()).cpu().numpy()
    anomaly_emb = (anomaly_emb / anomaly_emb.norm()).cpu().numpy()
    return normal_emb, anomaly_emb


@torch.no_grad()
def _clip_window_anomaly_prob(window_bgr: np.ndarray, normal_emb: np.ndarray, anomaly_emb: np.ndarray) -> float:
    model, processor = _get_clip()
    rgb = cv2.cvtColor(window_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    inputs = processor(images=pil_img, return_tensors="pt").to(DEVICE)
    img_feat = model.get_image_features(**inputs)
    img_feat = (img_feat / img_feat.norm(dim=-1, keepdim=True)).squeeze(0).cpu().numpy()

    normal_sim = float(img_feat @ normal_emb)
    anomaly_sim = float(img_feat @ anomaly_emb)
    logits = np.array([normal_sim, anomaly_sim]) * 100.0  # CLIP-style temperature scaling
    probs = np.exp(logits - logits.max())
    probs /= probs.sum()
    return float(probs[1])  # P(anomaly)


def _zeroshot_anomaly_map(image_bgr: np.ndarray, object_name: str | None,
                           window_frac: float = 0.5, stride_frac: float = 0.25) -> np.ndarray:
    """Sliding-window CLIP scoring (single scale, WinCLIP-lite) for coarse
    localization. Larger window_frac = coarser but faster; smaller = finer
    localization but more CLIP calls per image.
    """
    normal_emb, anomaly_emb = _clip_prompt_embeddings(object_name)
    h, w = image_bgr.shape[:2]
    win_h, win_w = max(int(h * window_frac), 1), max(int(w * window_frac), 1)
    stride_h, stride_w = max(int(h * stride_frac), 1), max(int(w * stride_frac), 1)

    score_map = np.zeros((h, w), dtype="float32")
    count_map = np.zeros((h, w), dtype="float32")
    y_positions = list(range(0, max(h - win_h, 0) + 1, stride_h)) or [0]
    x_positions = list(range(0, max(w - win_w, 0) + 1, stride_w)) or [0]
    for y in y_positions:
        for x in x_positions:
            window = image_bgr[y:y + win_h, x:x + win_w]
            score = _clip_window_anomaly_prob(window, normal_emb, anomaly_emb)
            score_map[y:y + win_h, x:x + win_w] += score
            count_map[y:y + win_h, x:x + win_w] += 1
    count_map[count_map == 0] = 1
    return score_map / count_map


def calibrate_zeroshot_threshold(reference_dir: str, object_name: str | None = None,
                                  percentile: float = 99.5) -> float:
    """Same idea as calibrate_threshold, but for zero-shot: still uses good
    images to pick a sensible threshold offline — this is a one-time
    calibration step, not a reference bank used at inference time. At
    inference, zero_shot mode still needs no reference images for a NEW
    object; this just tunes the cutoff using whichever good images are
    available for evaluation.
    """
    scores = []
    for path in _list_images(reference_dir):
        img = cv2.imread(path)
        if img is None:
            continue
        full_map = _zeroshot_anomaly_map(img, object_name)
        scores.append(float(np.percentile(full_map, 99)))
    if not scores:
        raise ValueError(f"No readable images found in reference_dir={reference_dir}")
    return float(np.percentile(scores, percentile))


def run_detector_zeroshot(image_path: str, metadata: dict | None = None,
                           object_name: str | None = None, score_threshold: float = 0.5) -> dict:
    """Matches the Detector Agent output contract. No memory bank needed —
    works on any object immediately, at some accuracy cost vs. few_shot.
    """
    metadata = metadata or {}
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")
    image_bgr = cv2.imread(image_path)
    if image_bgr is None:
        raise ValueError(f"Could not read image at {image_path}")

    full_map = _zeroshot_anomaly_map(image_bgr, object_name)
    return _finalize_detection(image_bgr, image_path, full_map, score_threshold, metadata, tag="zeroshot")


# --------------------------------------------------------------------------
# Object identification — lets hybrid mode route WITHOUT the caller telling
# it what category the image belongs to. Uses CLIP zero-shot classification
# (same model, same weights already loaded for zero_shot scoring) against
# whichever categories you actually have banks for. This is one CLIP call,
# not a loop over every bank — looping every bank against an unrelated
# object would just produce N meaningless "anomalous" verdicts, since e.g.
# a tile scored against a bottle bank has no principled interpretation.
# --------------------------------------------------------------------------

def _discover_known_categories(banks_dir: str) -> list[str]:
    """Reads every <category>_<backbone>_meta.json in banks_dir and returns
    the distinct category names available — i.e. what few_shot CAN route to.
    """
    if not banks_dir or not os.path.isdir(banks_dir):
        return []
    categories = set()
    for fname in os.listdir(banks_dir):
        if fname.endswith("_meta.json"):
            try:
                with open(os.path.join(banks_dir, fname)) as f:
                    categories.add(json.load(f)["category"])
            except (json.JSONDecodeError, KeyError):
                continue
    return sorted(categories)


@torch.no_grad()
def identify_object(image_bgr: np.ndarray, candidate_names: list[str]) -> tuple[str | None, float]:
    """Zero-shot CLIP image classification: which of candidate_names does
    this image most resemble? Returns (best_match, confidence) — confidence
    is a softmax probability, so it's directly comparable across calls.
    Returns (None, 0.0) if no candidates are given (nothing to route to).
    """
    if not candidate_names:
        return None, 0.0
    model, processor = _get_clip()
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    prompts = [f"a photo of a {name}" for name in candidate_names]
    inputs = processor(text=prompts, images=pil_img, return_tensors="pt", padding=True).to(DEVICE)
    outputs = model(**inputs)
    probs = outputs.logits_per_image.softmax(dim=1).squeeze(0).cpu().numpy()
    idx = int(np.argmax(probs))
    return candidate_names[idx], float(probs[idx])


# --------------------------------------------------------------------------
# Mode 4: hybrid — few_shot when a bank exists, zero_shot fallback otherwise.
# Two ways to use it: pass memory_bank_path directly if you already know the
# category (fast path, no identification needed), or pass banks_dir to let
# CLIP figure out the object and auto-route — this is the "truly don't know
# what this image is" case.
# --------------------------------------------------------------------------

def run_detector_hybrid(image_path: str, metadata: dict | None = None,
                         memory_bank_path: str | None = None, banks_dir: str | None = None,
                         candidate_names: list[str] | None = None,
                         backbone: str = "dinov2", object_name: str | None = None,
                         identify_confidence_threshold: float = 0.4,
                         score_threshold: float | None = None) -> dict:
    """`candidate_names`, if given, overrides bank-derived discovery — use
    this to scope identification to your industry's known object vocabulary
    (e.g. ["gear housing", "bearing race", "weld seam"]) even before you've
    built a memory bank for every one of them. If a bank happens to exist
    for the identified name, it's still used automatically for accuracy;
    if not, the identified name is used to sharpen zero_shot prompts.
    """
    metadata = dict(metadata or {})

    # Fast path: caller already knows the category and gave us its bank directly.
    if memory_bank_path and os.path.exists(memory_bank_path):
        meta = load_bank_meta(memory_bank_path, default_backbone=backbone)
        threshold = score_threshold if score_threshold is not None else meta["score_threshold"]
        return run_detector_few_shot(image_path, metadata=metadata, memory_bank_path=memory_bank_path,
                                      backbone=meta.get("backbone", backbone), score_threshold=threshold)

    # Auto-route path: no bank given, no object_name given — identify among
    # an explicit vocabulary (preferred, since it's scoped to YOUR industry)
    # or whatever banks_dir happens to contain.
    resolved_object_name = object_name
    if object_name is None and (candidate_names or banks_dir):
        image_bgr = cv2.imread(image_path)
        if image_bgr is not None:
            candidates = candidate_names or _discover_known_categories(banks_dir)
            identified_name, confidence = identify_object(image_bgr, candidates)
            metadata["identified_object"] = identified_name
            metadata["identified_confidence"] = round(confidence, 3) if identified_name else None
            if identified_name and confidence >= identify_confidence_threshold:
                candidate_bank = os.path.join(banks_dir, f"{identified_name}_{backbone}_bank.npy") if banks_dir else None
                if candidate_bank and os.path.exists(candidate_bank):
                    meta = load_bank_meta(candidate_bank, default_backbone=backbone)
                    threshold = score_threshold if score_threshold is not None else meta["score_threshold"]
                    return run_detector_few_shot(image_path, metadata=metadata, memory_bank_path=candidate_bank,
                                                  backbone=meta.get("backbone", backbone), score_threshold=threshold)
                # Identified the object (from vocabulary or banks_dir) but no
                # bank exists for it yet — still worth using the identified
                # name for better zero_shot prompts than a generic "object".
                resolved_object_name = identified_name

    threshold = score_threshold if score_threshold is not None else 0.5
    return run_detector_zeroshot(image_path, metadata=metadata, object_name=resolved_object_name,
                                  score_threshold=threshold)


# --------------------------------------------------------------------------
# Evaluation against a labeled test set (real data only — no mocks)
# --------------------------------------------------------------------------

def evaluate(dataset_root: str, category: str, mode: str = "few_shot",
             memory_bank_path: str | None = None, backbone: str = "resnet18",
             object_name: str | None = None, score_threshold: float | None = None) -> dict:
    """Runs the chosen detection mode over every image in
    <dataset_root>/<category>/test/* and reports precision/recall/f1/
    accuracy against the folder-name labels.
    """
    test_dirs = resolve_test_dirs(dataset_root, category)
    obj = object_name or category.replace("_", " ")
    tp = fp = tn = fn = 0
    per_image = []

    for label, folder in test_dirs.items():
        is_anomalous_gt = label != "good"
        for path in _list_images(folder):
            if mode == "few_shot":
                threshold = score_threshold if score_threshold is not None else load_bank_meta(memory_bank_path)["score_threshold"]
                result = run_detector_few_shot(path, memory_bank_path=memory_bank_path,
                                                backbone=backbone, score_threshold=threshold)
            elif mode == "zero_shot":
                threshold = score_threshold if score_threshold is not None else 0.5
                result = run_detector_zeroshot(path, object_name=obj, score_threshold=threshold)
            elif mode == "hybrid":
                result = run_detector_hybrid(path, memory_bank_path=memory_bank_path,
                                              backbone=backbone, object_name=obj,
                                              score_threshold=score_threshold)
            else:
                raise ValueError(f"Unknown mode: {mode!r}. Use 'few_shot', 'zero_shot', or 'hybrid'.")

            pred = result["anomaly_detected"]
            per_image.append({"path": path, "label": label, "predicted": pred, "score": result["anomaly_score"]})
            if is_anomalous_gt and pred:
                tp += 1
            elif is_anomalous_gt and not pred:
                fn += 1
            elif not is_anomalous_gt and pred:
                fp += 1
            else:
                tn += 1

    total = tp + fp + tn + fn
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    accuracy = (tp + tn) / total if total else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    return {
        "category": category, "mode": mode, "n_images": total,
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "precision": round(precision, 3), "recall": round(recall, 3),
        "f1": round(f1, 3), "accuracy": round(accuracy, 3),
        "per_image": per_image,
    }


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Multi-strategy anomaly detector")
    sub = parser.add_subparsers(dest="cmd", required=True)

    build_p = sub.add_parser("build-bank", help="Build a memory bank from real good images")
    build_group = build_p.add_mutually_exclusive_group(required=True)
    build_group.add_argument("--good-dir", help="Folder containing only known-good images")
    build_group.add_argument("--dataset-root", help="Root of an MVTec AD-style dataset")
    build_p.add_argument("--category", help="Category name (required with --dataset-root)")
    build_p.add_argument("--backbone", choices=["resnet18", "dinov2"], default="resnet18")
    build_p.add_argument("output_path")

    build_all_p = sub.add_parser("build-all", help="Build banks for every category in a dataset root")
    build_all_p.add_argument("--dataset-root", required=True)
    build_all_p.add_argument("--output-dir", required=True)
    build_all_p.add_argument("--backbone", choices=["resnet18", "dinov2"], default="resnet18")

    infer_p = sub.add_parser("infer", help="Run detection on a single real image")
    infer_p.add_argument("image_path")
    infer_p.add_argument("memory_bank_path", nargs="?", default=None, help="Not needed for zero_shot/auto-routed hybrid mode")
    infer_p.add_argument("--mode", choices=["few_shot", "zero_shot", "hybrid"], default="few_shot")
    infer_p.add_argument("--backbone", choices=["resnet18", "dinov2"], default="resnet18")
    infer_p.add_argument("--object-name", default=None, help="e.g. 'bottle' — improves zero_shot prompts")
    infer_p.add_argument("--banks-dir", default=None,
                          help="hybrid mode only: folder of banks to auto-identify the object against, "
                               "when you don't know its category")
    infer_p.add_argument("--candidate-names", default=None,
                          help="hybrid mode only: comma-separated industry object vocabulary to identify "
                               "against, e.g. 'gear housing,bearing race,weld seam' — overrides --banks-dir "
                               "discovery, useful before you've built a bank for every object type")
    infer_p.add_argument("--score-threshold", type=float, default=None)

    identify_p = sub.add_parser("identify", help="CLIP zero-shot: which known category does this image match?")
    identify_p.add_argument("image_path")
    identify_p.add_argument("--banks-dir", default=None, help="Folder of banks whose categories to check against")
    identify_p.add_argument("--candidate-names", default=None,
                             help="Comma-separated vocabulary to check against instead of banks-dir, "
                                  "e.g. 'gear housing,bearing race,weld seam'")

    eval_p = sub.add_parser("evaluate", help="Evaluate against a labeled MVTec AD-style test set")
    eval_p.add_argument("--dataset-root", required=True)
    eval_p.add_argument("--category", required=True)
    eval_p.add_argument("memory_bank_path", nargs="?", default=None, help="Not needed for zero_shot mode")
    eval_p.add_argument("--mode", choices=["few_shot", "zero_shot", "hybrid"], default="few_shot")
    eval_p.add_argument("--backbone", choices=["resnet18", "dinov2"], default="resnet18")
    eval_p.add_argument("--object-name", default=None)
    eval_p.add_argument("--score-threshold", type=float, default=None)

    compare_p = sub.add_parser("compare", help="Build/evaluate few_shot (both backbones) + zero_shot on one category")
    compare_p.add_argument("--dataset-root", required=True)
    compare_p.add_argument("--category", required=True)
    compare_p.add_argument("--output-dir", required=True)
    compare_p.add_argument("--object-name", default=None)

    args = parser.parse_args()

    if args.cmd == "build-bank":
        good_dir = resolve_train_good_dir(dataset_root=args.dataset_root, category=args.category, good_dir=args.good_dir)
        bank = build_memory_bank(good_dir, backbone=args.backbone)
        save_memory_bank(bank, args.output_path)
        threshold = calibrate_threshold(good_dir, bank, backbone=args.backbone)
        save_bank_meta(args.output_path, threshold, args.category or "unknown", args.backbone)
        print(f"[{args.backbone}] Saved memory bank with {bank.shape[0]} patches (from {good_dir}) to {args.output_path}")
        print(f"Calibrated score_threshold={threshold:.3f}")

    elif args.cmd == "build-all":
        categories = sorted(
            name for name in os.listdir(args.dataset_root)
            if os.path.isdir(os.path.join(args.dataset_root, name, "train", "good"))
        )
        os.makedirs(args.output_dir, exist_ok=True)
        for category in categories:
            good_dir = resolve_train_good_dir(dataset_root=args.dataset_root, category=category, good_dir=None)
            bank = build_memory_bank(good_dir, backbone=args.backbone)
            output_path = os.path.join(args.output_dir, f"{category}_{args.backbone}_bank.npy")
            save_memory_bank(bank, output_path)
            threshold = calibrate_threshold(good_dir, bank, backbone=args.backbone)
            save_bank_meta(output_path, threshold, category, args.backbone)
            print(f"[{category}/{args.backbone}] {bank.shape[0]} patches, threshold={threshold:.3f} -> {output_path}")

    elif args.cmd == "infer":
        if args.mode == "few_shot":
            meta = load_bank_meta(args.memory_bank_path, default_backbone=args.backbone) if args.memory_bank_path else {}
            threshold = args.score_threshold if args.score_threshold is not None else meta.get("score_threshold", 0.5)
            result = run_detector_few_shot(args.image_path, memory_bank_path=args.memory_bank_path,
                                            backbone=meta.get("backbone", args.backbone), score_threshold=threshold)
        elif args.mode == "zero_shot":
            threshold = args.score_threshold if args.score_threshold is not None else 0.5
            result = run_detector_zeroshot(args.image_path, object_name=args.object_name, score_threshold=threshold)
        else:
            candidate_names = [n.strip() for n in args.candidate_names.split(",")] if args.candidate_names else None
            result = run_detector_hybrid(args.image_path, memory_bank_path=args.memory_bank_path,
                                          banks_dir=args.banks_dir, candidate_names=candidate_names,
                                          backbone=args.backbone, object_name=args.object_name,
                                          score_threshold=args.score_threshold)
        print(json.dumps(result, indent=2))

    elif args.cmd == "identify":
        image_bgr = cv2.imread(args.image_path)
        if image_bgr is None:
            raise ValueError(f"Could not read image at {args.image_path}")
        candidates = [n.strip() for n in args.candidate_names.split(",")] if args.candidate_names else _discover_known_categories(args.banks_dir)
        if not candidates:
            print("No candidates to check against — pass --candidate-names or --banks-dir with existing *_meta.json files.")
        else:
            name, confidence = identify_object(image_bgr, candidates)
            print(json.dumps({"candidates_checked": candidates, "best_match": name, "confidence": round(confidence, 3)}, indent=2))

    elif args.cmd == "evaluate":
        result = evaluate(args.dataset_root, args.category, mode=args.mode,
                           memory_bank_path=f"data/models/{args.category}_{args.backbone}_bank.npy", backbone=args.backbone,
                           object_name=args.object_name, score_threshold=args.score_threshold)
        summary = {k: v for k, v in result.items() if k != "per_image"}
        print(json.dumps(summary, indent=2))

    elif args.cmd == "compare":
        good_dir = resolve_train_good_dir(dataset_root=args.dataset_root, category=args.category, good_dir=None)
        obj = args.object_name or args.category.replace("_", " ")
        os.makedirs(args.output_dir, exist_ok=True)
        results = {}

        for backbone in ("resnet18", "dinov2"):
            bank_path = os.path.join(args.output_dir, f"{args.category}_{backbone}_bank.npy")
            if not os.path.exists(bank_path):
                bank = build_memory_bank(good_dir, backbone=backbone)
                save_memory_bank(bank, bank_path)
                threshold = calibrate_threshold(good_dir, bank, backbone=backbone)
                save_bank_meta(bank_path, threshold, args.category, backbone)
            results[f"few_shot_{backbone}"] = evaluate(
                args.dataset_root, args.category, mode="few_shot",
                memory_bank_path=bank_path, backbone=backbone,
            )

        zs_threshold = calibrate_zeroshot_threshold(good_dir, object_name=obj)
        results["zero_shot"] = evaluate(
            args.dataset_root, args.category, mode="zero_shot",
            object_name=obj, score_threshold=zs_threshold,
        )

        print(f"\nResults for category={args.category!r}\n")
        print(f"{'mode':<20}{'precision':<12}{'recall':<12}{'f1':<12}{'accuracy':<12}")
        for mode_name, r in results.items():
            print(f"{mode_name:<20}{r['precision']:<12}{r['recall']:<12}{r['f1']:<12}{r['accuracy']:<12}")