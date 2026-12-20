"""Detector Agent — Owner: Lekha.

PatchCore-lite: a pretrained ResNet18 extracts mid-level patch features from
a set of known-good reference images to build a "memory bank". A test image
is anomalous wherever its patch features sit far (in feature space) from
every memory-bank patch. This needs no training, only a folder of good
images, so it's fast to stand up for the demo. Output shape matches
docs/interfaces.md #1 regardless of model choice, so this is a drop-in
replacement for detector/mock.py.

DATASET INPUT
--------------
This module does NOT ship, download, or assume any dataset. Every function
that needs images takes an explicit path from the caller. Two ways to point
it at real data:

1. Arbitrary folder of good images:
     python detector.py build-bank --good-dir /path/to/good_images bank.npy

2. MVTec AD-style dataset layout (<dataset_root>/<category>/train/good,
   <dataset_root>/<category>/test/<good|defect_type>):
     python detector.py build-bank --dataset-root /path/to/mvtec_ad \
         --category bottle bank.npy

   python detector.py evaluate --dataset-root /path/to/mvtec_ad \
       --category bottle bank.npy

If a supplied path does not exist, is empty, or contains no readable
images, the code raises immediately rather than silently falling back to
any built-in/mock data.
"""
import argparse
import json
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

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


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
    """Resolves the folder of known-good training images from CLI-style input.

    Exactly one of (`good_dir`) or (`dataset_root` + `category`) must be given.
    For the dataset_root/category case, the MVTec AD-style layout is assumed:
    <dataset_root>/<category>/train/good
    """
    if good_dir:
        if dataset_root or category:
            raise ValueError("Pass either --good-dir OR --dataset-root/--category, not both.")
        return good_dir
    if not dataset_root or not category:
        raise ValueError(
            "Must supply --good-dir, or both --dataset-root and --category."
        )
    path = os.path.join(dataset_root, category, "train", "good")
    if not os.path.isdir(path):
        raise FileNotFoundError(
            f"Expected MVTec AD-style layout but found no folder at {path}. "
            "Check --dataset-root and --category, or use --good-dir directly."
        )
    return path


def resolve_test_dirs(dataset_root: str, category: str) -> dict[str, str]:
    """Returns {label: dir} for every subfolder under <dataset_root>/<category>/test/.

    In MVTec AD, 'good' holds normal test images and every other subfolder
    name is a defect type (e.g. 'crack', 'broken_large'). We treat 'good' as
    the negative class and everything else as positive (anomalous) for
    evaluation purposes.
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
# Feature extraction
# --------------------------------------------------------------------------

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


_EXTRACTOR: "_FeatureExtractor | None" = None


def _get_extractor() -> _FeatureExtractor:
    global _EXTRACTOR
    if _EXTRACTOR is None:
        _EXTRACTOR = _FeatureExtractor()
    return _EXTRACTOR


# --------------------------------------------------------------------------
# Memory bank
# --------------------------------------------------------------------------

def build_memory_bank(reference_dir: str, max_patches: int = 20000, seed: int = 0) -> np.ndarray:
    """Extracts patch embeddings from every image in `reference_dir` (known-good
    images, supplied by the caller — see resolve_train_good_dir) and returns a
    (N, C) memory bank, randomly subsampled to `max_patches`.
    """
    extractor = _get_extractor()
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
        raise FileNotFoundError(
            f"No memory bank at {path}. Build one first with the build-bank command."
        )
    return np.load(path)


def calibrate_threshold(reference_dir: str, bank: np.ndarray, percentile: float = 99.5) -> float:
    """Computes a detection threshold from known-good images only.

    Runs the same scoring the detector uses at inference (99th-percentile of
    the anomaly map) over every image in `reference_dir`, then returns a high
    percentile of THAT distribution. This grounds the threshold in what
    'normal' actually looks like for this specific category, instead of a
    fixed guess like 0.5 that doesn't generalize across categories.
    """
    extractor = _get_extractor()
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


def load_threshold(memory_bank_path: str, default: float = 0.5) -> float:
    """Loads the calibrated score_threshold saved alongside a memory bank by
    build-bank. Falls back to `default` only for banks built before
    calibration was added (shouldn't happen for anything built going forward).
    """
    threshold_path = os.path.splitext(memory_bank_path)[0] + "_threshold.json"
    if os.path.exists(threshold_path):
        with open(threshold_path) as f:
            data = json.load(f)
        return float(data["score_threshold"])
    return default


# --------------------------------------------------------------------------
# Inference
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


def run_detector(image_path: str, metadata: dict | None = None,
                  memory_bank_path: str | None = None, score_threshold: float = 0.5) -> dict:
    """Matches the Detector Agent output contract in docs/interfaces.md.

    Requires a pre-built memory bank (see build_memory_bank / save_memory_bank)
    built from real known-good reference images supplied by the caller.
    """
    metadata = metadata or {}
    if not memory_bank_path:
        raise ValueError("memory_bank_path is required — build one with build-bank first.")

    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")

    image_bgr = cv2.imread(image_path)
    if image_bgr is None:
        raise ValueError(f"Could not read image at {image_path}")

    bank = load_memory_bank(memory_bank_path)
    extractor = _get_extractor()
    patch_emb = extractor.extract(image_bgr)
    raw_map = _anomaly_map(patch_emb, bank)

    full_map = cv2.resize(raw_map, (image_bgr.shape[1], image_bgr.shape[0]), interpolation=cv2.INTER_CUBIC)
    # Use a high percentile instead of the single max pixel — more robust to
    # one-off noisy patches (glare, lighting) while still catching localized
    # defects. Raw distance, no ratio-normalization against the image's own
    # median (that ratio was inflating scores on any high-variance good image).
    anomaly_score = float(np.percentile(full_map, 99))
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


# --------------------------------------------------------------------------
# Evaluation against a labeled test set (real data only — no mocks)
# --------------------------------------------------------------------------

def evaluate(dataset_root: str, category: str, memory_bank_path: str,
             score_threshold: float = 0.5) -> dict:
    """Runs run_detector over every image in <dataset_root>/<category>/test/*
    and reports precision/recall/accuracy against the folder-name labels
    ('good' = negative, anything else = positive/anomalous).
    """
    test_dirs = resolve_test_dirs(dataset_root, category)
    tp = fp = tn = fn = 0
    per_image = []

    for label, folder in test_dirs.items():
        is_anomalous_gt = label != "good"
        for path in _list_images(folder):
            result = run_detector(path, memory_bank_path=memory_bank_path,
                                   score_threshold=score_threshold)
            pred = result["anomaly_detected"]
            per_image.append({"path": path, "label": label, "predicted": pred,
                               "score": result["anomaly_score"]})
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
        "category": category,
        "score_threshold": score_threshold,
        "n_images": total,
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "f1": round(f1, 3),
        "accuracy": round(accuracy, 3),
        "per_image": per_image,
    }


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PatchCore-lite anomaly detector")
    sub = parser.add_subparsers(dest="cmd", required=True)

    build_p = sub.add_parser("build-bank", help="Build a memory bank from real good images")
    build_group = build_p.add_mutually_exclusive_group(required=True)
    build_group.add_argument("--good-dir", help="Folder containing only known-good images")
    build_group.add_argument("--dataset-root", help="Root of an MVTec AD-style dataset")
    build_p.add_argument("--category", help="Category name (required with --dataset-root)")
    build_p.add_argument("output_path")

    infer_p = sub.add_parser("infer", help="Run detection on a single real image")
    infer_p.add_argument("image_path")
    infer_p.add_argument("memory_bank_path")
    infer_p.add_argument("--score-threshold", type=float, default=None)

    eval_p = sub.add_parser("evaluate", help="Evaluate against a labeled MVTec AD-style test set")
    eval_p.add_argument("--dataset-root", required=True)
    eval_p.add_argument("--category", required=True)
    eval_p.add_argument("memory_bank_path")
    eval_p.add_argument("--score-threshold", type=float, default=None)

    build_all_p = sub.add_parser("build-all", help="Build banks + calibrated thresholds for every category in a dataset root")
    build_all_p.add_argument("--dataset-root", required=True)
    build_all_p.add_argument("--output-dir", required=True)

    args = parser.parse_args()

    if args.cmd == "build-bank":
        good_dir = resolve_train_good_dir(
            dataset_root=args.dataset_root, category=args.category, good_dir=args.good_dir
        )
        bank = build_memory_bank(good_dir)
        save_memory_bank(bank, args.output_path)
        threshold = calibrate_threshold(good_dir, bank)
        threshold_path = os.path.splitext(args.output_path)[0] + "_threshold.json"
        with open(threshold_path, "w") as f:
            json.dump({"score_threshold": threshold, "category": args.category}, f, indent=2)
        print(f"Saved memory bank with {bank.shape[0]} patches (from {good_dir}) to {args.output_path}")
        print(f"Calibrated score_threshold={threshold:.3f}, saved to {threshold_path}")

    elif args.cmd == "infer":
        threshold = args.score_threshold if args.score_threshold is not None else load_threshold(args.memory_bank_path)
        print(json.dumps(
            run_detector(args.image_path, memory_bank_path=args.memory_bank_path,
                         score_threshold=threshold),
            indent=2,
        ))

    elif args.cmd == "evaluate":
        threshold = args.score_threshold if args.score_threshold is not None else load_threshold(args.memory_bank_path)
        result = evaluate(args.dataset_root, args.category, args.memory_bank_path,
                           score_threshold=threshold)
        summary = {k: v for k, v in result.items() if k != "per_image"}
        print(json.dumps(summary, indent=2))

    elif args.cmd == "build-all":
        categories = sorted(
            name for name in os.listdir(args.dataset_root)
            if os.path.isdir(os.path.join(args.dataset_root, name, "train", "good"))
        )
        os.makedirs(args.output_dir, exist_ok=True)
        for category in categories:
            good_dir = resolve_train_good_dir(dataset_root=args.dataset_root, category=category, good_dir=None)
            bank = build_memory_bank(good_dir)
            output_path = os.path.join(args.output_dir, f"{category}_bank.npy")
            save_memory_bank(bank, output_path)
            threshold = calibrate_threshold(good_dir, bank)
            with open(os.path.splitext(output_path)[0] + "_threshold.json", "w") as f:
                json.dump({"score_threshold": threshold, "category": category}, f, indent=2)
            print(f"[{category}] {bank.shape[0]} patches, threshold={threshold:.3f} -> {output_path}")