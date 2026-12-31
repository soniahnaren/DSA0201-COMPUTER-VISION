"""Pinhole camera calibration. Put chessboard photos (9x6 inner corners) in data/ to use a real camera."""
import json
from pathlib import Path
import cv2
import numpy as np

BASE = Path(__file__).resolve().parent
DATA, OUT = BASE / "data", BASE / "outputs"
COLS, ROWS, SQUARE = 9, 6, 25.0  # inner corners and square size in mm
SIZE = (640, 480)
TRUE_K = np.array([[600.0, 0, 320], [0, 600, 240], [0, 0, 1]])
TRUE_DIST = np.array([-0.28, 0.09, 0.0, 0.0, 0.0])


def make_views(count: int = 14) -> None:
    """Render a chessboard seen by a camera with known parameters, so estimates can be checked."""
    rng = np.random.default_rng(3)
    u, v = np.meshgrid(np.arange(SIZE[0]), np.arange(SIZE[1]))
    pixels = np.float32(np.dstack([u, v]).reshape(-1, 1, 2))
    rays = cv2.undistortPoints(pixels, TRUE_K, TRUE_DIST).reshape(-1, 2)
    rays = np.column_stack([rays, np.ones(len(rays))]).T
    centre = np.array([(COLS - 1) / 2, (ROWS - 1) / 2, 0]) * SQUARE
    for i in range(count):
        rot = cv2.Rodrigues(rng.uniform(-0.4, 0.4, 3) * [1, 1, 0.5])[0]
        pos = np.array([rng.uniform(-60, 60), rng.uniform(-40, 40), rng.uniform(380, 520)])
        t = pos - rot @ centre
        h = np.column_stack([rot[:, 0], rot[:, 1], t])
        x, y, w = np.linalg.solve(h, rays)
        x, y = x / w / SQUARE, y / w / SQUARE
        board = (x > -1) & (x < COLS) & (y > -1) & (y < ROWS)
        margin = (x > -1.5) & (x < COLS + .5) & (y > -1.5) & (y < ROWS + .5)
        img = np.full(len(x), 110.0)
        img[margin] = 235
        img[board] = np.where((np.floor(x[board]) + np.floor(y[board])) % 2 == 0, 25, 235)
        img = cv2.GaussianBlur(img.reshape(SIZE[1], SIZE[0]), (3, 3), 0.7)
        img = np.clip(img + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8)
        cv2.imwrite(str(DATA / f"synthetic_{i:02d}.png"), img)


def straightness(points: np.ndarray) -> float:
    """Mean distance of each row of corners from its best straight line, in pixels."""
    errors = []
    for row in points.reshape(ROWS, COLS, 2):
        centred = row - row.mean(0)
        normal = np.linalg.svd(centred)[2][1]
        errors.extend(np.abs(centred @ normal))
    return float(np.mean(errors))


def main() -> None:
    DATA.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    real = sorted(p for p in DATA.iterdir() if p.suffix.lower() in {".jpg", ".png"} and not p.stem.startswith("synthetic"))
    if not real:
        make_views()
    files = real or sorted(DATA.glob("synthetic_*.png"))
    board = np.zeros((ROWS * COLS, 3), np.float32)
    board[:, :2] = np.mgrid[0:COLS, 0:ROWS].T.reshape(-1, 2) * SQUARE
    world, image, used = [], [], []
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.001)
    for f in files:
        gray = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
        ok, corners = cv2.findChessboardCorners(gray, (COLS, ROWS))
        if ok:
            world.append(board)
            image.append(cv2.cornerSubPix(gray, corners, (5, 5), (-1, -1), criteria))
            used.append((f, gray))
    if len(used) < 3:
        raise SystemExit(f"Need at least 3 views with a {COLS}x{ROWS} chessboard; found {len(used)}")
    size = used[0][1].shape[::-1]
    rms, k, dist, rvecs, tvecs = cv2.calibrateCamera(world, image, size, None, None)

    f, gray = used[0]
    seen = cv2.drawChessboardCorners(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), (COLS, ROWS), image[0], True)
    fixed = cv2.cvtColor(cv2.undistort(gray, k, dist), cv2.COLOR_GRAY2BGR)
    cv2.imwrite(str(OUT / "original_vs_undistorted.png"), np.hstack([seen, fixed]))

    before = np.mean([straightness(p) for p in image])
    after = np.mean([straightness(cv2.undistortPoints(p, k, dist, P=k)) for p in image])
    projected = cv2.projectPoints(board, rvecs[0], tvecs[0], k, dist)[0].reshape(-1, 2)
    report = {
        "generated_views": not real, "views_used": len(used), "rms_reprojection_error_px": round(rms, 4),
        "intrinsic_matrix": k.round(2).tolist(), "distortion_k1_k2_p1_p2_k3": dist.ravel().round(4).tolist(),
        "extrinsics": [{"image": u[0].name, "rotation_vector": r.ravel().round(3).tolist(),
                        "translation_mm": t.ravel().round(1).tolist()} for u, r, t in zip(used, rvecs, tvecs)],
        "world_to_image_examples": [{"world_mm": board[i].tolist(), "projected_px": projected[i].round(1).tolist(),
                                     "detected_px": image[0][i].ravel().round(1).tolist()} for i in (0, 8, 45, 53)],
        "line_straightness_error_px": {"original": round(float(before), 3), "undistorted": round(float(after), 3)},
    }
    if not real:
        report["true_values"] = {"focal": 600, "principal_point": [320, 240], "k1": -0.28, "k2": 0.09}
    (OUT / "calibration_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k_: v for k_, v in report.items() if k_ != "extrinsics"}, indent=2))


if __name__ == "__main__":
    main()
