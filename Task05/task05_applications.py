"""Small working samples for the six application areas, used to support ANALYSIS.md."""
import json
import sys
from pathlib import Path
import cv2
import numpy as np

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
DATA, OUT = BASE / "data", BASE / "outputs"
sys.path.insert(0, str(ROOT / "Task01"))
from detector import detect  # noqa: E402


def medical() -> dict:
    """Flag regions much brighter than their surroundings. Use data/xray.jpg for a real image."""
    path = DATA / "xray.jpg"
    real = path.exists()
    if real:
        img = cv2.resize(cv2.imread(str(path), 0), (512, 512))
    else:  # generated chest-like phantom with one bright spot
        img = np.full((512, 512), 150, np.uint8)
        for x in (170, 342):
            cv2.ellipse(img, (x, 260), (80, 170), 0, 0, 360, 60, -1)
        cv2.circle(img, (340, 220), 18, 170, -1)
        noise = np.random.default_rng(2).normal(0, 6, img.shape)
        img = np.clip(cv2.GaussianBlur(img, (0, 0), 3) + noise, 0, 255).astype(np.uint8)
    smooth = cv2.medianBlur(img, 5)
    tophat = cv2.morphologyEx(smooth, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (61, 61)))
    mask = cv2.threshold(tophat, max(40, tophat.mean() + 3 * tophat.std()), 255, cv2.THRESH_BINARY)[1]
    contours = [c for c in cv2.findContours(mask, 0, 2)[0] if cv2.contourArea(c) > 200]
    shown = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    cv2.drawContours(shown, contours, -1, (0, 0, 255), 2)
    cv2.imwrite(str(OUT / "medical_regions.png"), np.hstack([cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), shown]))
    return {"generated_image": not real, "regions_flagged": len(contours)}


def features(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    colour = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256]).ravel()
    gray = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (256, 256))
    gx, gy = cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    mag, ang = cv2.cartToPolar(gx, gy)
    texture = np.histogram(ang, 16, (0, 2 * np.pi), weights=mag)[0]
    shape = cv2.HuMoments(cv2.moments(cv2.Canny(gray, 80, 160))).ravel()
    shape = -np.sign(shape) * np.log10(np.abs(shape) + 1e-30)
    return [v / (np.linalg.norm(v) + 1e-9) for v in (colour, texture, shape)]


def retrieval() -> dict:
    """Content-based image retrieval by colour, texture and shape."""
    files = sorted((ROOT / "Task01" / "data").glob("*.jpg")) + sorted((ROOT / "Task02" / "data").glob("*.jpg"))
    images = [cv2.imread(str(f)) for f in files]
    feats = [features(i) for i in images]
    query = 0
    scores = sorted((sum(np.linalg.norm(a - b) for a, b in zip(feats[query], feats[i])), i)
                    for i in range(len(files)) if i != query)[:3]
    tiles = [cv2.resize(images[i], (320, 220)) for i in [query] + [i for _, i in scores]]
    cv2.rectangle(tiles[0], (0, 0), (319, 219), (0, 255, 255), 6)
    cv2.imwrite(str(OUT / "retrieval_top3.jpg"), np.hstack(tiles))
    return {"query": files[query].name, "top3": [files[i].name for _, i in scores]}


def video_events() -> dict:
    """Motion events by frame differencing, and keyframes by histogram change."""
    videos = sorted((ROOT / "Task04" / "data").glob("*.mp4"), key=lambda p: p.name != "traffic.mp4")
    cap = cv2.VideoCapture(str(videos[0]))
    previous, last_hist, activity, keyframes, n = None, None, [], [], 0
    while n < 150:
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        if previous is not None:
            activity.append(float((cv2.absdiff(gray, previous) > 25).mean()))
        hist = cv2.normalize(cv2.calcHist([gray], [0], None, [32], [0, 256]), None)
        if last_hist is None or cv2.compareHist(hist, last_hist, cv2.HISTCMP_BHATTACHARYYA) > 0.08:
            keyframes.append((n, cv2.resize(frame, (320, 192))))
            last_hist = hist
        previous = gray
        n += 1
    cap.release()
    cv2.imwrite(str(OUT / "keyframes.jpg"), np.hstack([f for _, f in keyframes[:4]]))
    return {"video": videos[0].name, "frames": n, "frames_with_motion": int(sum(a > 0.01 for a in activity)),
            "keyframe_numbers": [i for i, _ in keyframes[:4]]}


def scene_and_ar() -> dict:
    """Scene understanding for VR, and an AR overlay on detected objects and on a printed marker."""
    img = cv2.imread(str(ROOT / "Task01" / "data" / "urban_03.jpg"))
    found = detect(img)
    shown = img.copy()
    for name, _, (x, y, w, h) in found:
        cv2.rectangle(shown, (x, y - 24), (x + 120, y), (0, 0, 0), -1)
        cv2.putText(shown, name.upper(), (x + 3, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    cv2.imwrite(str(OUT / "ar_labels.jpg"), shown)

    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    scene = np.full((480, 640), 180, np.uint8)
    scene[140:340, 220:420] = 255
    scene[160:320, 240:400] = cv2.aruco.generateImageMarker(dictionary, 7, 160)
    tilt = cv2.getPerspectiveTransform(np.float32([[0, 0], [640, 0], [640, 480], [0, 480]]),
                                       np.float32([[60, 30], [600, 0], [640, 480], [0, 440]]))
    scene = cv2.cvtColor(cv2.warpPerspective(scene, tilt, (640, 480), borderValue=180), cv2.COLOR_GRAY2BGR)
    corners, ids, _ = cv2.aruco.ArucoDetector(dictionary).detectMarkers(scene)
    out = scene.copy()
    if ids is not None:
        card = np.full((200, 200, 3), (60, 140, 0), np.uint8)
        cv2.putText(card, "BUS STOP", (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        cv2.putText(card, "Next: 5 min", (20, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        h = cv2.getPerspectiveTransform(np.float32([[0, 0], [200, 0], [200, 200], [0, 200]]), corners[0][0])
        warped = cv2.warpPerspective(card, h, (640, 480))
        mask = cv2.warpPerspective(np.full((200, 200), 255, np.uint8), h, (640, 480))
        out[mask > 0] = warped[mask > 0]
    cv2.imwrite(str(OUT / "ar_marker.png"), np.hstack([scene, out]))
    return {"objects_labelled": len(found), "marker_found": ids is not None}


def main() -> None:
    DATA.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    report = {"medical": medical(), "retrieval": retrieval(), "video": video_events(), "vr_ar": scene_and_ar()}
    (OUT / "task05_results.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
