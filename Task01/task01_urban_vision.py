import json
from collections import Counter
from pathlib import Path
import cv2
import numpy as np
from detector import detect

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUT_DIR = BASE_DIR / "outputs"
DATA_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)


def generate_fallback_urban_images(count: int = 5) -> list[Path]:
    paths = []
    rng = np.random.default_rng(42)
    for idx in range(count):
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        # Sky gradient
        for y in range(240):
            v = int(90 + (y / 240) * 70)
            img[y, :] = (v + 30, v + 15, v)
        # Road surface
        img[240:, :] = (55, 55, 58)
        cv2.line(img, (0, 360), (640, 360), (200, 200, 200), 2)
        # Buildings
        for b in range(4):
            x0 = b * 160 + 10
            h = 110 + ((idx * 25 + b * 30) % 90)
            cv2.rectangle(img, (x0, 240 - h), (x0 + 120, 240), (85 + b * 15, 75, 70), -1)
        # Vehicles (rectangles) + pedestrians (circles)
        vx = 60 + (idx * 95) % 420
        cv2.rectangle(img, (vx, 295), (vx + 95, 345), (30, 120, 210), -1)
        px = 140 + (idx * 70) % 380
        cv2.circle(img, (px, 385), 12, (220, 220, 240), -1)

        # Add low-contrast + Gaussian noise
        noise = rng.normal(0, 18, img.shape).astype(np.int16)
        noisy = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        dark = cv2.convertScaleAbs(noisy, alpha=0.65, beta=10)

        out_path = DATA_DIR / f"urban_{idx + 1:02d}.png"
        cv2.imwrite(str(out_path), dark)
        paths.append(out_path)
    return paths


def preprocess(bgr: np.ndarray) -> dict[str, np.ndarray]:
    resized = cv2.resize(bgr, (640, 480), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
    denoised = cv2.fastNlMeansDenoising(gray, None, h=10, templateWindowSize=7, searchWindowSize=21)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(denoised)
    return {"resized": resized, "gray": gray, "hsv": hsv, "denoised": denoised, "clahe": clahe}


def analyze_image(img_path: Path) -> dict:
    bgr = cv2.imread(str(img_path))
    if bgr is None:
        raise RuntimeError(f"Failed to read {img_path}")

    p = preprocess(bgr)

    # Low-level: sharpening + Canny edges
    kernel_sharp = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)
    sharpened = cv2.filter2D(p["clahe"], -1, kernel_sharp)
    edges = cv2.Canny(sharpened, 60, 160)

    # Mid-level: Otsu segmentation + ORB keypoints
    _, segmented = cv2.threshold(p["clahe"], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    orb = cv2.ORB_create(nfeatures=250)
    keypoints = orb.detect(p["clahe"], None)
    kp_vis = cv2.drawKeypoints(p["resized"], keypoints, None, color=(0, 255, 255))

    # High-level: named object detection + a simple scene description
    found = detect(bgr)
    detections = bgr.copy()
    t = max(2, bgr.shape[1] // 400)
    for name, score, (x, y, w, h) in found:
        cv2.rectangle(detections, (x, y), (x + w, y + h), (0, 255, 0), t)
        cv2.putText(detections, f"{name} {score:.2f}", (x, max(30, y - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, t * 0.35, (0, 255, 0), t)
    cv2.imwrite(str(OUT_DIR / f"{img_path.stem}_objects.jpg"), detections)
    detections = cv2.resize(detections, (640, 480))
    counts = dict(Counter(name for name, _, _ in found))
    vehicles = sum(counts.get(v, 0) for v in ("car", "bus", "truck", "motorcycle", "bicycle"))
    people = counts.get("person", 0)
    scene = "road traffic with pedestrians" if vehicles and people else \
        "road traffic" if vehicles else "pedestrian area" if people else "no vehicles or people found"

    # Build 2x3 visual panel
    edges_bgr = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
    seg_bgr = cv2.cvtColor(segmented, cv2.COLOR_GRAY2BGR)
    clahe_bgr = cv2.cvtColor(p["clahe"], cv2.COLOR_GRAY2BGR)

    top_row = np.hstack([p["resized"], clahe_bgr, edges_bgr])
    bot_row = np.hstack([seg_bgr, kp_vis, detections])
    panel = np.vstack([top_row, bot_row])
    panel = cv2.resize(panel, (1280, 720))

    panel_path = OUT_DIR / f"{img_path.stem}_pipeline.png"
    cv2.imwrite(str(panel_path), panel)

    return {
        "image": img_path.name,
        "output_panel": panel_path.name,
        "edge_pixels": int(np.count_nonzero(edges)),
        "orb_keypoints": len(keypoints),
        "objects": counts,
        "scene": scene,
    }


def main() -> None:
    images = sorted(
        [p for p in DATA_DIR.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}]
    )
    if len(images) < 5:
        images = generate_fallback_urban_images(5)

    results = [analyze_image(p) for p in images]

    comparison = {
        "image_processing": "Pixel-to-pixel transforms (denoising, CLAHE, Canny) to improve signal quality.",
        "computer_vision": "Semantic/geometric inference (segmentation, features, object detection, tracking).",
        "computer_graphics": "Synthesizing images/3D scenes from models, shaders, lighting, and rendering rules.",
    }
    summary = {"tasks_processed": len(results), "results": results, "paradigm_comparison": comparison}
    (OUT_DIR / "task01_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
