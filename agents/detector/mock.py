"""Mock Detector Agent — returns realistic fake output matching the Detector
contract (docs/interfaces.md #1) so downstream agents can be built and tested
before the real model (main.py) is ready.
"""
import hashlib
import os
import random

from PIL import Image, ImageDraw


def _seeded_random(image_path: str) -> random.Random:
    seed = int(hashlib.sha256(image_path.encode()).hexdigest(), 16) % (2**32)
    return random.Random(seed)


def _make_heatmap(image_path: str, bbox: dict, out_dir: str) -> str:
    try:
        img = Image.open(image_path).convert("RGB")
    except Exception:
        img = Image.new("RGB", (400, 300), (60, 60, 60))

    overlay = img.copy()
    draw = ImageDraw.Draw(overlay, "RGBA")
    x, y, w, h = bbox["x"], bbox["y"], bbox["w"], bbox["h"]
    draw.ellipse([x - 10, y - 10, x + w + 10, y + h + 10], fill=(255, 0, 0, 90))
    draw.rectangle([x, y, x + w, y + h], outline=(255, 0, 0, 255), width=2)

    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(image_path))[0]
    out_path = os.path.join(out_dir, f"{stem}_heatmap.png")
    overlay.save(out_path)
    return out_path


def run_detector(image_path: str, metadata: dict | None = None) -> dict:
    """Matches the Detector Agent output contract in docs/interfaces.md."""
    metadata = metadata or {}
    rng = _seeded_random(image_path)

    try:
        img_w, img_h = Image.open(image_path).size
    except Exception:
        img_w, img_h = 640, 480

    anomaly_detected = rng.random() > 0.15
    anomaly_score = round(rng.uniform(0.55, 0.97), 3) if anomaly_detected else round(rng.uniform(0.02, 0.2), 3)

    bbox = None
    heatmap_path = None
    if anomaly_detected:
        w = rng.randint(int(img_w * 0.08), int(img_w * 0.25))
        h = rng.randint(int(img_h * 0.08), int(img_h * 0.25))
        x = rng.randint(0, max(img_w - w, 1))
        y = rng.randint(0, max(img_h - h, 1))
        bbox = {"x": x, "y": y, "w": w, "h": h}
        out_dir = os.path.join(os.path.dirname(__file__), "..", "..", "data", "heatmaps")
        heatmap_path = _make_heatmap(image_path, bbox, os.path.abspath(out_dir))

    return {
        "anomaly_detected": anomaly_detected,
        "anomaly_score": anomaly_score,
        "heatmap_path": heatmap_path,
        "bbox": bbox,
        "raw_metadata": metadata,
    }


if __name__ == "__main__":
    import json
    import sys

    path = sys.argv[1] if len(sys.argv) > 1 else "sample.jpg"
    print(json.dumps(run_detector(path, {"machine_id": "M-01", "component": "gear"}), indent=2))
