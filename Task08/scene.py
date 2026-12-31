"""Renders a simple textured building from known camera positions, so results can be checked."""
import cv2
import numpy as np

W, H = 960, 720
K = np.array([[800.0, 0, W / 2], [0, 800, H / 2], [0, 0, 1]])
# Structural corners in metres (x right, y down, z away). Front face 12 x 8, side face 6 deep.
CORNERS = {"front_top_left": (-6, -8, 0), "front_top_right": (6, -8, 0), "front_bottom_right": (6, 0, 0),
           "front_bottom_left": (-6, 0, 0), "back_top_right": (6, -8, 6), "back_bottom_right": (6, 0, 6)}


def camera(angle_deg: float):
    """Camera on an arc around the building. Returns rotation and translation."""
    a = np.radians(angle_deg)
    target = np.array([1.0, -4, 2])
    centre = target + np.array([20 * np.sin(a), 0.5, -20 * np.cos(a)])
    forward = (target - centre) / np.linalg.norm(target - centre)
    right = np.cross([0, 1, 0], forward)
    right /= np.linalg.norm(right)
    rot = np.vstack([right, np.cross(forward, right), forward])
    return rot, -rot @ centre


def project(points, rot, trans) -> np.ndarray:
    p = (np.asarray(points, float) @ rot.T + trans) @ K.T
    return p[:, :2] / p[:, 2:]


def texture(seed: int, base, repeated: bool = False) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.full((600, 900, 3), base, np.uint8)
    if repeated:  # identical windows, which confuse feature matching
        for y in range(40, 560, 110):
            for x in range(40, 860, 110):
                cv2.rectangle(img, (x, y), (x + 60, y + 70), (60, 40, 30), -1)
                cv2.rectangle(img, (x + 8, y + 8), (x + 52, y + 62), (200, 180, 150), 3)
        return img
    for _ in range(350):
        x, y = int(rng.integers(0, 880)), int(rng.integers(0, 580))
        w, h = (int(v) for v in rng.integers(8, 50, 2))
        cv2.rectangle(img, (x, y), (x + w, y + h), [int(c) for c in rng.integers(20, 235, 3)], -1)
    noise = rng.normal(0, 12, img.shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8)


def render(angle_deg: float, repeated: bool = False) -> np.ndarray:
    rot, trans = camera(angle_deg)
    img = np.full((H, W, 3), (210, 180, 150), np.uint8)
    faces = [  # corners in texture order: top-left, top-right, bottom-right, bottom-left
        (texture(1, (90, 90, 90)), [(-16, 0, 8), (20, 0, 8), (20, 0, -6), (-16, 0, -6)]),
        (texture(2, (120, 140, 170), repeated), [(6, -8, 0), (6, -8, 6), (6, 0, 6), (6, 0, 0)]),
        (texture(3, (150, 160, 180), repeated), [(-6, -8, 0), (6, -8, 0), (6, 0, 0), (-6, 0, 0)])]
    for tex, corners in faces:
        h, w = tex.shape[:2]
        src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        m = cv2.getPerspectiveTransform(src, np.float32(project(corners, rot, trans)))
        warped = cv2.warpPerspective(tex, m, (W, H))
        mask = cv2.warpPerspective(np.full((h, w), 255, np.uint8), m, (W, H))
        img[mask > 127] = warped[mask > 127]
    return img
