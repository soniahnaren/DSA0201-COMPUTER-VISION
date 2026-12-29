"""Named object detection with the YOLOX-S model (trained on COCO) from the OpenCV Zoo."""
from pathlib import Path
import cv2
import numpy as np

MODEL = Path(__file__).resolve().parent.parent / "models" / "object_detection_yolox_2022nov.onnx"
NAMES = """person,bicycle,car,motorcycle,airplane,bus,train,truck,boat,traffic light,fire hydrant,stop sign,
parking meter,bench,bird,cat,dog,horse,sheep,cow,elephant,bear,zebra,giraffe,backpack,umbrella,handbag,tie,
suitcase,frisbee,skis,snowboard,sports ball,kite,baseball bat,baseball glove,skateboard,surfboard,tennis racket,
bottle,wine glass,cup,fork,knife,spoon,bowl,banana,apple,sandwich,orange,broccoli,carrot,hot dog,pizza,donut,
cake,chair,couch,potted plant,bed,dining table,toilet,tv,laptop,mouse,remote,keyboard,cell phone,microwave,
oven,toaster,sink,refrigerator,book,clock,vase,scissors,teddy bear,hair drier,toothbrush""".replace("\n", "").split(",")

net = cv2.dnn.readNet(str(MODEL))


def detect(bgr: np.ndarray, min_score: float = 0.45) -> list[tuple[str, float, tuple[int, int, int, int]]]:
    """Return (name, score, (x, y, w, h)) for each object found."""
    scale = 640 / max(bgr.shape[:2])
    small = cv2.resize(bgr, None, fx=scale, fy=scale)
    canvas = np.full((640, 640, 3), 114, np.uint8)
    canvas[:small.shape[0], :small.shape[1]] = small
    net.setInput(cv2.dnn.blobFromImage(canvas, swapRB=True))
    out = net.forward()[0]

    # The model outputs offsets relative to a grid at strides 8, 16 and 32
    grids, strides = [], []
    for s in (8, 16, 32):
        n = 640 // s
        xv, yv = np.meshgrid(np.arange(n), np.arange(n))
        grids.append(np.stack((xv, yv), 2).reshape(-1, 2))
        strides.append(np.full((n * n, 1), s))
    grid, stride = np.concatenate(grids), np.concatenate(strides)
    centre = (out[:, :2] + grid) * stride
    size = np.exp(out[:, 2:4]) * stride
    boxes = np.hstack([centre - size / 2, size]) / scale
    scores = out[:, 4:5] * out[:, 5:]
    classes = scores.argmax(1)
    best = scores.max(1)

    keep = cv2.dnn.NMSBoxesBatched(boxes.tolist(), best.tolist(), classes.tolist(), min_score, 0.5)
    return [(NAMES[classes[i]], float(best[i]), tuple(int(v) for v in boxes[i])) for i in np.array(keep).flatten()]
