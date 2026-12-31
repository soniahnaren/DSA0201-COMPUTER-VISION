"""Vehicle detection, tracking, direction and speed. Put a video at data/traffic.mp4 to use real footage."""
import json
import sys
from collections import Counter
from pathlib import Path
import cv2
import numpy as np

BASE = Path(__file__).resolve().parent
DATA, OUT = BASE / "data", BASE / "outputs"
sys.path.insert(0, str(BASE.parent / "Task01"))
from detector import detect  # noqa: E402

VEHICLES = {"car", "bus", "truck", "motorcycle", "bicycle"}
DEMO_METRES_PER_PIXEL = 0.03  # assumed calibration, used only for the generated demo video
FPS_DEMO = 15


def make_demo_video(path: Path) -> None:
    """Slide vehicles cut from the Task 1 photos across a plain road, at known speeds."""
    wanted, crops = ["car", "bus", "motorcycle"], {}
    for photo in sorted((BASE.parent / "Task01" / "data").glob("*.jpg")):
        img = cv2.imread(str(photo))
        for name, score, (x, y, w, h) in detect(img, 0.7):
            x, y = max(x, 0), max(y, 0)
            area = crops.get(name, (0, None))[0]
            if name in wanted and w * h > area:
                crops[name] = (w * h, img[y:y + h, x:x + w])
    lanes = {"car": (60, 0, 8, 130), "bus": (230, 960, -5, 190), "motorcycle": (430, 0, 6, 120)}
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS_DEMO, (960, 576))
    for t in range(100):
        frame = np.full((576, 960, 3), 110, np.uint8)
        cv2.line(frame, (0, 205), (960, 205), (220, 220, 220), 3)
        cv2.line(frame, (0, 405), (960, 405), (220, 220, 220), 3)
        for name, (_, crop) in crops.items():
            y, start, step, height = lanes[name]
            small = cv2.resize(crop, (int(crop.shape[1] * height / crop.shape[0]), height))
            x = start + step * t - (small.shape[1] if step > 0 else 0) + (100 if step > 0 else -100)
            x0, x1 = max(x, 0), min(x + small.shape[1], 960)
            if x1 > x0:
                frame[y:y + height, x0:x1] = small[:, x0 - x:x1 - x]
        writer.write(frame)
    writer.release()


def enhance(frame: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = cv2.createCLAHE(2.0, (8, 8)).apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def iou(a, b) -> float:
    x = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    y = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    return x * y / (a[2] * a[3] + b[2] * b[3] - x * y + 1e-9)


def track(video: Path, condition: str, save: bool, max_frames: int = 150):
    """IoU tracker with constant-velocity prediction. Returns the tracks found."""
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or FPS_DEMO
    tracks, next_id, writer, n = {}, 1, None, 0
    while n < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        if condition == "low_light":
            frame = cv2.convertScaleAbs(frame, alpha=0.35)
        if condition == "occlusion":
            w = frame.shape[1]
            frame[:, int(w * 0.45):int(w * 0.55)] = 40  # a pillar in front of the camera
        frame = enhance(frame)
        found = [(c, b) for c, _, b in detect(frame) if c in VEHICLES]
        pairs = sorted(((iou(np.add(t["box"], (*(t["v"] * t["missed"] + t["v"]), 0, 0)), b), i, j)
                        for i, t in tracks.items() if t["missed"] <= 15
                        for j, (_, b) in enumerate(found)), reverse=True)
        used_t, used_d = set(), set()
        for score, i, j in pairs:
            if score < 0.2 or i in used_t or j in used_d:
                continue
            t, (cls, box) = tracks[i], found[j]
            centre = np.array([box[0] + box[2] / 2, box[1] + box[3] / 2])
            t["v"] = 0.6 * t["v"] + 0.4 * (centre - t["path"][-1]) / (t["missed"] + 1)
            t["box"], t["missed"] = box, 0
            t["path"].append(centre)
            t["frames"].append(n)
            t["classes"][cls] += 1
            used_t.add(i)
            used_d.add(j)
        for i, t in tracks.items():
            if i not in used_t:
                t["missed"] += 1
        for j, (cls, box) in enumerate(found):
            if j not in used_d:
                centre = np.array([box[0] + box[2] / 2, box[1] + box[3] / 2])
                tracks[next_id] = {"box": box, "v": np.zeros(2), "missed": 0, "path": [centre],
                                   "frames": [n], "classes": Counter([cls])}
                next_id += 1
        if save:
            for i, t in tracks.items():
                if t["missed"]:
                    continue
                x, y, w, h = t["box"]
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(frame, f"ID{i} {t['classes'].most_common(1)[0][0]}", (x, max(20, y - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                cv2.polylines(frame, [np.int32(t["path"])], False, (0, 0, 255), 2)
            if writer is None:
                writer = cv2.VideoWriter(str(OUT / "tracked.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                         (frame.shape[1], frame.shape[0]))
            writer.write(frame)
            if n == 50:
                cv2.imwrite(str(OUT / "tracked_frame.jpg"), frame)
        n += 1
    cap.release()
    if writer:
        writer.release()
    return {i: t for i, t in tracks.items() if len(t["path"]) >= 5}, fps, n


def main() -> None:
    DATA.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    video = DATA / "traffic.mp4"
    demo = not video.exists()
    if demo:
        video = DATA / "demo_traffic.mp4"
        make_demo_video(video)
    scale = DEMO_METRES_PER_PIXEL if demo else None  # real footage needs its own calibration
    report = {"video": video.name, "generated_demo": demo, "conditions": {}}
    for condition in ("normal", "low_light", "occlusion"):
        tracks, fps, frames = track(video, condition, save=condition == "normal")
        report["conditions"][condition] = {"frames": frames, "unique_ids": len(tracks)}
        if condition == "normal":
            vehicles = []
            for i, t in tracks.items():
                move = t["path"][-1] - t["path"][0]
                axis = int(abs(move[1]) > abs(move[0]))
                direction = [("right", "left"), ("down", "up")][axis][int(move[axis] < 0)]
                seconds = (t["frames"][-1] - t["frames"][0]) / fps
                speed = round(float(np.linalg.norm(move)) * scale / seconds * 3.6, 1) if scale and seconds else None
                vehicles.append({"id": i, "class": t["classes"].most_common(1)[0][0],
                                 "direction": direction if np.linalg.norm(move) > 10 else "stationary",
                                 "speed_kmh": speed})
            report["vehicles"] = vehicles
            report["counts"] = dict(Counter(v["class"] for v in vehicles))
    (OUT / "tracking_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
