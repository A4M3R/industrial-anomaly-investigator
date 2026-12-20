"""Detector Agent — Owner: Lekha.

PatchCore-lite: a pretrained ResNet18 extracts mid-level patch features from
a set of known-good reference images to build a "memory bank". A test image
is anomalous wherever its patch features sit far (in feature space) from
every memory-bank patch. This needs no training, only a folder of good
images (e.g. MVTec AD's `<category>/train/good/`), so it's fast to stand up
for the demo. Output shape matches docs/interfaces.md #1 regardless of
model choice, so this is a drop-in replacement for detector/mock.py.
"""
import os

import cv2
import numpy as np
import torch
import torchvision.transforms as T
from torchvision.models import ResNet18_Weights, resnet18

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
_TRANSFORM = T.Compose([
    T.ToPILImage(),
    T.Resize((256, 256)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


class _FeatureExtractor:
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
        """Returns patch embeddings of shape (H', W', C)."""
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        tensor = _TRANSFORM(rgb).unsqueeze(0).to(DEVICE)
        self.backbone(tensor)
        f2, f3 = self._features["layer2"], self._features["layer3"]
        f3_up = torch.nn.functional.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        merged = torch.cat([f2, f3_up], dim=1)  # (1, C, H', W')
        return merged.squeeze(0).permute(1, 2, 0).cpu().numpy()


_EXTRACTOR: _FeatureExtractor | None = None


def _get_extractor() -> _FeatureExtractor:
    global _EXTRACTOR
    if _EXTRACTOR is None:
        _EXTRACTOR = _FeatureExtractor()
    return _EXTRACTOR


def build_memory_bank(reference_dir: str, max_patches: int = 20000, seed: int = 0) -> np.ndarray:
    """Extracts patch embeddings from every image in `reference_dir` (known-good
    images) and returns a (N, C) memory bank, randomly subsampled to `max_patches`.
    """
    extractor = _get_extractor()
    all_patches = []
    for fname in sorted(os.listdir(reference_dir)):
        path = os.path.join(reference_dir, fname)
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
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.save(path, bank)


def load_memory_bank(path: str) -> np.ndarray:
    return np.load(path)


def _anomaly_map(patch_emb: np.ndarray, bank: np.ndarray) -> np.ndarray:
    """(H', W', C) patch embeddings -> (H', W') nearest-neighbor distance map."""
    h, w, c = patch_emb.shape
    flat = patch_emb.reshape(-1, c)
    # squared L2 distance to nearest memory-bank patch, batched to bound memory use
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
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    cv2.imwrite(out_path, overlay)


def run_detector(image_path: str, metadata: dict | None = None,
                  memory_bank_path: str | None = None, score_threshold: float = 0.5) -> dict:
    """Matches the Detector Agent output contract in docs/interfaces.md.

    Requires a pre-built memory bank (see build_memory_bank / save_memory_bank)
    of known-good reference images for the same component. Without one, use
    detector/mock.py during development.
    """
    metadata = metadata or {}
    if not memory_bank_path or not os.path.exists(memory_bank_path):
        raise FileNotFoundError(
            "No memory bank found. Build one with build_memory_bank(reference_dir) "
            "over a folder of known-good images, then save_memory_bank(bank, path)."
        )

    image_bgr = cv2.imread(image_path)
    if image_bgr is None:
        raise ValueError(f"Could not read image at {image_path}")

    bank = load_memory_bank(memory_bank_path)
    extractor = _get_extractor()
    patch_emb = extractor.extract(image_bgr)
    raw_map = _anomaly_map(patch_emb, bank)

    full_map = cv2.resize(raw_map, (image_bgr.shape[1], image_bgr.shape[0]), interpolation=cv2.INTER_CUBIC)
    max_dist = float(full_map.max())
    # min-max normalize against the memory bank's own internal spread as a
    # rough proxy for "typical good-image distance", since we have no labeled
    # validation set to calibrate a proper threshold from.
    bank_self_dist = float(np.percentile(full_map, 50))
    anomaly_score = float(np.clip((max_dist - bank_self_dist) / (max_dist + 1e-8), 0, 1))
    anomaly_detected = anomaly_score >= score_threshold

    bbox, heatmap_path = None, None
    if anomaly_detected:
        contour_threshold = np.percentile(full_map, 90)
        bbox = _bbox_from_map(full_map, contour_threshold)
        stem = os.path.splitext(os.path.basename(image_path))[0]
        heatmap_path = os.path.abspath(os.path.join(
            os.path.dirname(__file__), "..", "..", "data", "heatmaps", f"{stem}_heatmap.png"
        ))
        _save_heatmap(image_bgr, full_map, heatmap_path)

    return {
        "anomaly_detected": anomaly_detected,
        "anomaly_score": round(anomaly_score, 3),
        "heatmap_path": heatmap_path,
        "bbox": bbox,
        "raw_metadata": metadata,
    }


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    build_p = sub.add_parser("build-bank", help="Build a memory bank from a folder of good images")
    build_p.add_argument("reference_dir")
    build_p.add_argument("output_path")

    infer_p = sub.add_parser("infer", help="Run detection on a single image")
    infer_p.add_argument("image_path")
    infer_p.add_argument("memory_bank_path")

    args = parser.parse_args()
    if args.cmd == "build-bank":
        bank = build_memory_bank(args.reference_dir)
        save_memory_bank(bank, args.output_path)
        print(f"Saved memory bank with {bank.shape[0]} patches to {args.output_path}")
    elif args.cmd == "infer":
        print(json.dumps(run_detector(args.image_path, memory_bank_path=args.memory_bank_path), indent=2))
