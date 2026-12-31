"""3D coordinates of structural points from several images (triangulation).

For real photos, add data/view1.jpg, view2.jpg, view3.jpg and data/points.json:
{"focal_px": 1500, "points": {"A": [[x1, y1], [x2, y2], [x3, y3]], "B": [...], "C": [...]},
 "reference": ["A", "B", 12.0], "measure": [["A", "C"]]}
"""
import json
import sys
from pathlib import Path
import cv2
import numpy as np

BASE = Path(__file__).resolve().parent
DATA, OUT = BASE / "data", BASE / "outputs"
sys.path.insert(0, str(BASE.parent / "Task08"))
from scene import CORNERS, K, camera, project, render  # noqa: E402
from task08_multiview import ANGLES, geometry  # noqa: E402

TRUE_DIMENSIONS = {("front_top_left", "front_bottom_left"): 8.0, ("front_top_right", "back_top_right"): 6.0,
                   ("back_top_right", "back_bottom_right"): 8.0}


def load():
    if (DATA / "points.json").exists():
        info = json.loads((DATA / "points.json").read_text())
        images = [cv2.imread(str(DATA / f"view{i}.jpg")) for i in (1, 2, 3)]
        h, w = images[0].shape[:2]
        k = np.array([[info["focal_px"], 0, w / 2], [0, info["focal_px"], h / 2], [0, 0, 1.0]])
        pixels = {n: np.float64(p) for n, p in info["points"].items()}
        return images, k, pixels, info["reference"], [tuple(m) for m in info["measure"]], False
    images = [render(a) for a in ANGLES]
    rng = np.random.default_rng(4)  # 0.5 px noise stands in for hand-clicking the corners
    views = [project(list(CORNERS.values()), *camera(a)) + rng.normal(0, 0.5, (len(CORNERS), 2)) for a in ANGLES]
    pixels = {n: np.array([v[i] for v in views]) for i, n in enumerate(CORNERS)}
    return images, K, pixels, ["front_top_left", "front_top_right", 12.0], list(TRUE_DIMENSIONS), True


def triangulate(projections, observations) -> np.ndarray:
    """Linear (DLT) triangulation of one point seen in two or more views."""
    rows = []
    for p, (x, y) in zip(projections, observations):
        rows += [x * p[2] - p[0], y * p[2] - p[1]]
    point = np.linalg.svd(np.array(rows))[2][-1]
    return point[:3] / point[3]


def third_pose(images, k, p1, p2):
    """Locate the third camera from features already triangulated in views 1 and 2."""
    sift = cv2.SIFT_create(3000)
    (k1, d1), (k2, d2), (k3, d3) = [sift.detectAndCompute(cv2.cvtColor(i, cv2.COLOR_BGR2GRAY), None) for i in images]

    def good(a, b):
        return {m.queryIdx: m.trainIdx for m, n in cv2.BFMatcher().knnMatch(a, b, k=2) if m.distance < 0.75 * n.distance}

    m12, m13 = good(d1, d2), good(d1, d3)
    world, seen, cloud = [], [], []
    for i in set(m12) & set(m13):
        obs = [k1[i].pt, k2[m12[i]].pt]
        x = triangulate([p1, p2], obs)
        errors = [np.linalg.norm((p @ np.r_[x, 1])[:2] / (p @ np.r_[x, 1])[2] - o) for p, o in zip((p1, p2), obs)]
        if max(errors) < 1.5:
            world.append(x)
            seen.append(k3[m13[i]].pt)
            cloud.append(x)
    cv2.setRNGSeed(0)
    ok, rvec, tvec, inliers = cv2.solvePnPRansac(np.float64(world), np.float64(seen), k, None, reprojectionError=2.0)
    if not ok:
        raise SystemExit("Could not locate the third view")
    return k @ np.hstack([cv2.Rodrigues(rvec)[0], tvec]), np.array(cloud)


def plot_cloud(cloud, points) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(projection="3d")
    ax.scatter(cloud[:, 0], cloud[:, 2], -cloud[:, 1], s=2, c="grey")
    for name, x in points.items():
        ax.scatter(x[0], x[2], -x[1], s=50, c="red")
        ax.text(x[0], x[2], -x[1], name, fontsize=7)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("depth (m)")
    ax.set_zlabel("height (m)")
    ax.view_init(20, -60)
    ax.set_box_aspect([1, 1, 0.8])
    fig.savefig(OUT / "structure_3d.png", dpi=120)


def main() -> None:
    DATA.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    images, k, pixels, reference, measure, generated = load()
    pose = geometry(images[0], images[1], "SIFT", k)
    p1 = k @ np.hstack([np.eye(3), np.zeros((3, 1))])
    p2 = k @ np.hstack([pose["R"], pose["t"].reshape(3, 1)])
    p3, cloud = third_pose(images, k, p1, p2)

    report = {"generated_views": generated, "reference_dimension": reference, "methods": {}}
    for label, projections in (("two_views", [p1, p2]), ("three_views", [p1, p2, p3])):
        points = {n: triangulate(projections, o[:len(projections)]) for n, o in pixels.items()}
        a, b, metres = reference
        scale = metres / np.linalg.norm(points[a] - points[b])  # one known length fixes the scale
        points = {n: x * scale for n, x in points.items()}
        dimensions = []
        for m, n in measure:
            item = {"from": m, "to": n, "estimated_m": round(float(np.linalg.norm(points[m] - points[n])), 3)}
            if generated:
                true = TRUE_DIMENSIONS[(m, n)]
                item |= {"true_m": true, "error_percent": round(abs(item["estimated_m"] - true) / true * 100, 2)}
            dimensions.append(item)
        errors = [np.linalg.norm((p @ np.r_[points[n] / scale, 1])[:2] / (p @ np.r_[points[n] / scale, 1])[2] - o[i])
                  for n, o in pixels.items() for i, p in enumerate(projections)]
        report["methods"][label] = {"coordinates_m": {n: x.round(3).tolist() for n, x in points.items()},
                                    "dimensions": dimensions, "reprojection_error_px": round(float(np.mean(errors)), 3)}
    plot_cloud(cloud * scale, points)
    for i, img in enumerate(images):
        shown = img.copy()
        for name, o in pixels.items():
            xy = (int(o[i][0]), int(o[i][1]))
            cv2.circle(shown, xy, 6, (0, 255, 255), -1)
            cv2.putText(shown, name, (xy[0] - 60, xy[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
        cv2.imwrite(str(OUT / f"points_view{i + 1}.jpg"), shown)
    (OUT / "structure_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report["methods"]["two_views"]["dimensions"]), report["methods"]["two_views"]["reprojection_error_px"])
    print(json.dumps(report["methods"]["three_views"]["dimensions"]), report["methods"]["three_views"]["reprojection_error_px"])


if __name__ == "__main__":
    main()
