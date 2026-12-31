"""Stereo distance estimation: Z = focal length x baseline / disparity.

For real photos, add data/left.png, data/right.png and data/calib.json:
{"focal_px": 700, "baseline_m": 0.54, "objects": [{"name": "car", "box": [x, y, w, h], "true_m": 8}]}
Real pairs must already be rectified.
"""
import json
from pathlib import Path
import cv2
import numpy as np

BASE = Path(__file__).resolve().parent
DATA, OUT = BASE / "data", BASE / "outputs"
W, H, F, B, CAM_HEIGHT = 960, 540, 700.0, 0.54, 1.6
K = np.array([[F, 0, W / 2], [0, F, H / 2], [0, 0, 1]])
TILT = cv2.Rodrigues(np.radians([0.4, 0.0, 0.8]))[0]  # small misalignment of the right camera


def texture(rng, shape, base) -> np.ndarray:
    noise = cv2.GaussianBlur(rng.normal(0, 60, shape).astype(np.float32), (0, 0), 1.0)
    return np.clip(np.array(base, np.float32) + noise[..., None] * 1.4, 0, 255)


def make_pair() -> None:
    """Draw a simple road scene with objects at known distances."""
    rng = np.random.default_rng(5)
    far = texture(rng, (H, W + 200), (170, 150, 130))
    ground = texture(rng, (H, W + 200), (80, 80, 80))
    scene = [("truck", 30.0, (500, 215, 120, 100), (60, 120, 60)),
             ("car", 15.0, (250, 250, 150, 110), (60, 60, 170)),
             ("motorcycle", 8.0, (650, 240, 120, 180), (170, 90, 50))]
    patches = [texture(rng, (h, w), c) for _, _, (_, _, w, h), c in scene]
    u, v = np.meshgrid(np.arange(W), np.arange(H))

    def render(right: bool) -> np.ndarray:
        img = far[v, u + int(round(F * B / 100)) * right].copy()  # backdrop at 100 m
        row = v - H / 2
        road = row > F * CAM_HEIGHT / 100
        shift = np.where(road, B * row / CAM_HEIGHT, 0) * right
        img[road] = ground[v[road], np.clip(u[road] + shift[road], 0, W + 199).astype(int)]
        for (name, z, (x, y, w, h), _), patch in zip(scene, patches):
            x_view = x - int(round(F * B / z)) * right
            img[y:y + h, x_view:x_view + w] = patch
        return img.astype(np.uint8)

    cv2.imwrite(str(DATA / "synthetic_left.png"), render(False))
    warp = K @ TILT @ np.linalg.inv(K)
    cv2.imwrite(str(DATA / "synthetic_right.png"), cv2.warpPerspective(render(True), warp, (W, H)))
    calib = {"focal_px": F, "baseline_m": B,
             "objects": [{"name": n, "box": b, "true_m": z} for n, z, b, _ in scene]}
    (DATA / "synthetic_calib.json").write_text(json.dumps(calib, indent=2))


def match_features(left, right):
    orb = cv2.ORB_create(2000)
    k1, d1 = orb.detectAndCompute(left, None)
    k2, d2 = orb.detectAndCompute(right, None)
    matches = sorted(cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(d1, d2), key=lambda m: m.distance)[:200]
    dy = np.median([abs(k1[m.queryIdx].pt[1] - k2[m.trainIdx].pt[1]) for m in matches])
    drawn = cv2.drawMatches(left, k1, right, k2, matches[:60], None, flags=2)
    return float(dy), drawn


def main() -> None:
    DATA.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    real = (DATA / "left.png").exists()
    if not real:
        make_pair()
    prefix = "" if real else "synthetic_"
    left = cv2.imread(str(DATA / f"{prefix}left.png"))
    right = cv2.imread(str(DATA / f"{prefix}right.png"))
    calib = json.loads((DATA / f"{prefix}calib.json").read_text())
    f, b = calib["focal_px"], calib["baseline_m"]
    dy_before, drawn = match_features(left, right)
    cv2.imwrite(str(OUT / "feature_matches.png"), drawn)

    boxes = [o["box"] for o in calib["objects"]]
    if not real:  # rectify using the known camera rotation and baseline
        size = (left.shape[1], left.shape[0])
        t = TILT @ np.array([-B, 0, 0])
        r1, r2, p1, p2 = cv2.stereoRectify(K, None, K, None, size, TILT, t, flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)[:4]
        m1 = cv2.initUndistortRectifyMap(K, None, r1, p1, size, cv2.CV_32FC1)
        m2 = cv2.initUndistortRectifyMap(K, None, r2, p2, size, cv2.CV_32FC1)
        left = cv2.remap(left, *m1, cv2.INTER_LINEAR)
        right = cv2.remap(right, *m2, cv2.INTER_LINEAR)
        f = float(p1[0, 0])
        moved = []
        for x, y, w, h in boxes:
            corners = np.float32([[x, y], [x + w, y + h]]).reshape(-1, 1, 2)
            (x0, y0), (x1, y1) = cv2.undistortPoints(corners, K, None, R=r1, P=p1).reshape(2, 2)
            moved.append([int(x0), int(y0), int(x1 - x0), int(y1 - y0)])
        boxes = moved
    dy_after, _ = match_features(left, right)
    pair = np.hstack([left, right])
    for y in range(20, pair.shape[0], 40):
        cv2.line(pair, (0, y), (pair.shape[1], y), (0, 255, 0), 1)
    cv2.imwrite(str(OUT / "rectified_pair.png"), pair)

    sgbm = cv2.StereoSGBM_create(minDisparity=0, numDisparities=128, blockSize=7, P1=8 * 49, P2=32 * 49,
                                 uniquenessRatio=10, speckleWindowSize=100, speckleRange=2, disp12MaxDiff=1)
    disp = sgbm.compute(cv2.cvtColor(left, cv2.COLOR_BGR2GRAY), cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)) / 16.0
    colour = cv2.applyColorMap(np.clip(disp * 255 / max(disp.max(), 1), 0, 255).astype(np.uint8), cv2.COLORMAP_JET)
    cv2.imwrite(str(OUT / "disparity_map.png"), colour)

    results, shown = [], left.copy()
    for obj, (x, y, w, h) in zip(calib["objects"], boxes):
        core = disp[y + h // 5:y + 4 * h // 5, x + w // 5:x + 4 * w // 5]
        d = float(np.median(core[core > 0]))
        z, true = f * b / d, obj["true_m"]
        results.append({"object": obj["name"], "disparity_px": round(d, 2), "estimated_m": round(z, 2),
                        "true_m": true, "error_percent": round(abs(z - true) / true * 100, 2)})
        cv2.rectangle(shown, (x, y), (x + w, y + h), (0, 255, 255), 2)
        cv2.putText(shown, f"{obj['name']} {z:.1f} m", (x, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    cv2.imwrite(str(OUT / "distances.png"), shown)
    report = {"generated_scene": not real, "baseline_m": b, "focal_px": round(f, 1),
              "median_vertical_offset_px": {"before": round(dy_before, 2), "after_rectification": round(dy_after, 2)},
              "objects": results}
    (OUT / "stereo_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
