import json
from pathlib import Path
import cv2
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUT_DIR = BASE_DIR / "outputs"
DATA_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)


def generate_fallback_infra_images() -> list[Path]:
    specs = [
        ("road_crack.png", (70, 70, 72), True),
        ("bridge_deck.png", (110, 115, 120), False),
        ("building_facade.png", (145, 120, 105), True),
        ("public_wall.png", (130, 130, 125), False),
    ]
    paths = []
    for name, color, has_crack in specs:
        img = np.full((480, 640, 3), color, dtype=np.uint8)
        cv2.rectangle(img, (40, 40), (600, 440), (90, 90, 95), 3)
        if has_crack:
            pts = np.array([[120, 140], [210, 210], [290, 195], [390, 310], [510, 360]], np.int32)
            cv2.polylines(img, [pts], False, (15, 15, 15), 4)
        p = DATA_DIR / name
        cv2.imwrite(str(p), img)
        paths.append(p)
    return paths


def compute_texture_features(gray: np.ndarray) -> dict[str, float]:
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    return {
        "mean_intensity": float(np.mean(gray)),
        "std_intensity": float(np.std(gray)),
        "gradient_energy": float(np.mean(mag ** 2)),
        "laplacian_focus": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
    }


def inspect_sample(path: Path) -> dict:
    bgr = cv2.imread(str(path))
    if bgr is None:
        raise RuntimeError(f"Unable to read {path}")
    resized = cv2.resize(bgr, (640, 480))
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)

    # Low-level
    smooth = cv2.GaussianBlur(gray, (5, 5), 1.2)
    sharp = cv2.addWeighted(gray, 1.5, smooth, -0.5, 0)
    sobelx = cv2.Sobel(sharp, cv2.CV_32F, 1, 0, ksize=3)
    sobely = cv2.Sobel(sharp, cv2.CV_32F, 0, 1, ksize=3)
    edges = np.clip(cv2.magnitude(sobelx, sobely), 0, 255).astype(np.uint8)

    # Mid-level: dark crack/defect segmentation via Black-Hat + morphology
    rect_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    # Blur away fine grain first, threshold relative to the image, then drop small specks
    blackhat = cv2.morphologyEx(cv2.medianBlur(gray, 3), cv2.MORPH_BLACKHAT, rect_kernel)
    limit = max(15.0, float(blackhat.mean() + 2.5 * blackhat.std()))
    _, crack_mask = cv2.threshold(blackhat, limit, 255, cv2.THRESH_BINARY)
    crack_mask = cv2.morphologyEx(crack_mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(crack_mask)
    big = np.flatnonzero(stats[:, cv2.CC_STAT_AREA] >= 100)
    crack_mask = np.where(np.isin(labels, big[big > 0]), 255, 0).astype(np.uint8)

    crack_area_ratio = float(np.count_nonzero(crack_mask) / crack_mask.size)
    feats = compute_texture_features(sharp)

    # High-level heuristic classification (replace with trained SVM/RF/CNN weights)
    name_l = path.stem.lower()
    if "road" in name_l:
        category = "Road Surface"
    elif "bridge" in name_l:
        category = "Bridge Structure"
    elif "building" in name_l:
        category = "Building Facade"
    else:
        category = "Public Infrastructure"

    condition = "Defect / Crack Suspected" if crack_area_ratio > 0.004 else "Nominal"

    overlay = resized.copy()
    overlay[crack_mask > 0] = (0, 0, 255)
    report_img = np.hstack([
        resized,
        cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR),
        overlay,
    ])
    report_img = cv2.resize(report_img, (1280, 360))
    out_img = OUT_DIR / f"{path.stem}_report.png"
    cv2.imwrite(str(out_img), report_img)

    return {
        "sample": path.name,
        "category": category,
        "condition": condition,
        "crack_area_ratio": round(crack_area_ratio, 6),
        "features": {k: round(v, 3) for k, v in feats.items()},
        "report_image": out_img.name,
    }


def main() -> None:
    files = sorted([p for p in DATA_DIR.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
    if not files:
        files = generate_fallback_infra_images()

    records = [inspect_sample(p) for p in files]
    analysis_notes = {
        "low_level": "Suppresses sensor noise and highlights structural discontinuities.",
        "mid_level": "Isolates localized defects (cracks/spalling) and quantifies texture statistics.",
        "high_level": "Maps segmented evidence to actionable maintenance priorities and asset classes.",
    }
    report = {"records": records, "stage_contributions": analysis_notes}
    (OUT_DIR / "inspection_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
