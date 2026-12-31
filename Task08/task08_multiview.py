"""Multiple-view geometry: features, matching, fundamental and essential matrices, epipolar lines.
To use real photos, put at least three images named view1.jpg, view2.jpg, view3.jpg in data/.
"""
import json
from pathlib import Path
import cv2
import numpy as np
from scene import K, camera, render

BASE = Path(__file__).resolve().parent
DATA, OUT = BASE / "data", BASE / "outputs"
ANGLES = [18, 30, 42]


def load_views():
    real = sorted(DATA.glob("view*.jpg"))
    if len(real) >= 3:
        images = [cv2.imread(str(p)) for p in real[:3]]
        h, w = images[0].shape[:2]
        k = np.array([[max(w, h), 0, w / 2], [0, max(w, h), h / 2], [0, 0, 1.0]])  # approximate
        return images, k, False
    images = [render(a) for a in ANGLES]
    for i, img in enumerate(images):
        cv2.imwrite(str(DATA / f"synthetic_view{i + 1}.png"), img)
    return images, K, True


def match(a, b, method: str):
    detector = {"SIFT": lambda: cv2.SIFT_create(3000), "ORB": lambda: cv2.ORB_create(3000),
                "AKAZE": cv2.AKAZE_create}[method]()
    k1, d1 = detector.detectAndCompute(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), None)
    k2, d2 = detector.detectAndCompute(cv2.cvtColor(b, cv2.COLOR_BGR2GRAY), None)
    norm = cv2.NORM_L2 if method == "SIFT" else cv2.NORM_HAMMING
    pairs = cv2.BFMatcher(norm).knnMatch(d1, d2, k=2) if d1 is not None and d2 is not None else []
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
    pts1 = np.float32([k1[m.queryIdx].pt for m in good])
    pts2 = np.float32([k2[m.trainIdx].pt for m in good])
    return k1, k2, good, pts1, pts2


def geometry(a, b, method: str, k):
    """Estimate F, E and the relative pose from matched features."""
    cv2.setRNGSeed(0)
    k1, k2, good, p1, p2 = match(a, b, method)
    if len(good) < 8:
        return None
    f, mask = cv2.findFundamentalMat(p1, p2, cv2.FM_RANSAC, 1.0, 0.999)
    if f is None:
        return None
    keep = mask.ravel().astype(bool)
    i1, i2 = p1[keep], p2[keep]
    lines = cv2.computeCorrespondEpilines(i1.reshape(-1, 1, 2), 1, f).reshape(-1, 3)
    error = float(np.mean(np.abs(np.sum(lines[:, :2] * i2, 1) + lines[:, 2])))
    # The five-point method with known K stays stable when most matches lie on flat walls,
    # where an essential matrix derived from F (E = K^T F K) is unreliable
    e, emask = cv2.findEssentialMat(p1, p2, k, cv2.RANSAC, 0.999, 1.0)
    chosen = emask.ravel().astype(bool)
    _, r, t, _ = cv2.recoverPose(e[:3], p1[chosen], p2[chosen], k)
    e = e[:3]
    return {"F": f, "E": e, "R": r, "t": t.ravel(), "matches": len(good), "inliers": int(keep.sum()),
            "inlier_ratio": round(float(keep.mean()), 3), "epipolar_error_px": round(error, 3),
            "kp": (k1, k2, good, keep), "points": (i1, i2)}


def rotation_error(estimate, i: int, j: int) -> float:
    true = camera(ANGLES[j])[0] @ camera(ANGLES[i])[0].T
    return round(float(np.degrees(np.arccos(np.clip((np.trace(estimate @ true.T) - 1) / 2, -1, 1)))), 3)


def draw(a, b, g, tag: str) -> None:
    k1, k2, good, keep = g["kp"]
    inliers = [m for m, ok in zip(good, keep) if ok]
    cv2.imwrite(str(OUT / f"matches_{tag}.jpg"), cv2.drawMatches(a, k1, b, k2, inliers[::max(1, len(inliers) // 60)], None, flags=2))
    i1, i2 = g["points"]
    left, right = a.copy(), b.copy()
    rng = np.random.default_rng(0)
    for n in rng.choice(len(i1), min(12, len(i1)), replace=False):
        colour = [int(c) for c in rng.integers(0, 256, 3)]
        for src, dst, point, other, which in ((left, right, i1[n], i2[n], 1), (right, left, i2[n], i1[n], 2)):
            aa, bb, cc = cv2.computeCorrespondEpilines(point.reshape(1, 1, 2), which, g["F"]).ravel()
            w = dst.shape[1]
            cv2.line(dst, (0, int(-cc / bb)), (w, int(-(cc + aa * w) / bb)), colour, 1)
            cv2.circle(src, (int(point[0]), int(point[1])), 6, colour, -1)
    cv2.imwrite(str(OUT / f"epipolar_{tag}.jpg"), np.hstack([left, right]))


def summarise(g, extra=None) -> dict:
    if g is None:
        return {"failed": "not enough matches", **(extra or {})}
    return {k: g[k] for k in ("matches", "inliers", "inlier_ratio", "epipolar_error_px")} | (extra or {})


def main() -> None:
    DATA.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    images, k, generated = load_views()
    report = {"generated_views": generated, "viewpoints": [], "matrices": {}}
    for i, j in ((0, 1), (1, 2), (0, 2)):
        for method in ("SIFT", "ORB", "AKAZE"):
            g = geometry(images[i], images[j], method, k)
            extra = {"pair": f"{i + 1}-{j + 1}", "method": method}
            if g and generated:
                extra["rotation_error_deg"] = rotation_error(g["R"], i, j)
            report["viewpoints"].append(summarise(g, extra))
            if g and method == "SIFT":
                tag = f"{i + 1}_{j + 1}"
                draw(images[i], images[j], g, tag)
                report["matrices"][tag] = {"fundamental": g["F"].round(8).tolist(), "essential": g["E"].round(4).tolist(),
                                           "rotation": g["R"].round(4).tolist(), "translation_direction": g["t"].round(4).tolist()}

    a, b = images[0], images[1]
    blocked = b.copy()
    blocked[:, b.shape[1] // 3: 2 * b.shape[1] // 3] = 90
    conditions = {"original": (a, b), "dark_second_view": (a, cv2.convertScaleAbs(b, alpha=0.35)),
                  "occlusion": (a, blocked), "blurred_few_features": (a, cv2.GaussianBlur(b, (0, 0), 4))}
    if generated:
        conditions["repeated_windows"] = (render(ANGLES[0], True), render(ANGLES[1], True))
    report["conditions_sift"] = {name: summarise(geometry(x, y, "SIFT", k)) for name, (x, y) in conditions.items()}
    (OUT / "multiview_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({x: v for x, v in report.items() if x != "matrices"}, indent=1))


if __name__ == "__main__":
    main()
