"""Document processing (boundary, deskew, regions, OCR) and face matching on the LFW dataset."""
import difflib
import json
from pathlib import Path
import cv2
import numpy as np
from rapidocr_onnxruntime import RapidOCR

BASE_DIR = Path(__file__).resolve().parent
ROOT = BASE_DIR.parent
DATA_DIR = BASE_DIR / "data"
OUT_DIR = BASE_DIR / "outputs"
LFW_DIR = ROOT / "lfw_cache" / "lfw_home"
DATA_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Synthetic specimen documents: title, field lines, rotation in degrees
DOCUMENTS = {
    "id_card": ("DEMO CITY IDENTITY CARD", ["Name: Asha Verma", "ID No: DC-2026-0042", "DOB: 14-03-2001"], -4.0),
    "application_form": ("SERVICE APPLICATION FORM", ["Applicant: Rahul Nair", "Ward: 17", "Request: Water Connection"], 6.0),
    "certificate": ("CERTIFICATE OF COMPLETION", ["Awarded to: Meena Iyer", "Course: Road Safety", "Date: 05-08-2026"], -2.5),
}


def make_documents() -> None:
    rng = np.random.default_rng(1)
    for name, (title, fields, angle) in DOCUMENTS.items():
        page = np.full((500, 800, 3), 245, np.uint8)
        cv2.putText(page, title, (50, 70), cv2.FONT_HERSHEY_DUPLEX, 1.1, (90, 40, 20), 2)
        cv2.rectangle(page, (50, 120), (210, 320), (200, 200, 200), -1)
        cv2.putText(page, "PHOTO", (85, 230), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (90, 90, 90), 2)
        for i, line in enumerate(fields):
            cv2.putText(page, line, (250, 170 + i * 60), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (30, 30, 30), 2)
        cv2.putText(page, "SPECIMEN - NOT A REAL DOCUMENT", (50, 450), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (40, 40, 200), 2)
        # Place on a dark desk, rotate and add noise, like a phone capture
        desk = np.full((750, 1000, 3), 40, np.uint8)
        desk[125:625, 100:900] = page
        m = cv2.getRotationMatrix2D((500, 375), angle, 1.0)
        photo = cv2.warpAffine(desk, m, (1000, 750), borderValue=(40, 40, 40))
        photo = np.clip(photo + rng.normal(0, 8, photo.shape), 0, 255).astype(np.uint8)
        cv2.imwrite(str(DATA_DIR / f"{name}.png"), photo)


def extract_document(bgr: np.ndarray) -> tuple[np.ndarray, float]:
    """Find the document boundary, then rotate and crop it upright."""
    gray = cv2.cvtColor(cv2.medianBlur(bgr, 3), cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    (cx, cy), (w, h), angle = cv2.minAreaRect(max(contours, key=cv2.contourArea))
    if angle > 45:
        angle, w, h = angle - 90, h, w
    elif angle < -45:
        angle, w, h = angle + 90, h, w
    m = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
    upright = cv2.warpAffine(bgr, m, (bgr.shape[1], bgr.shape[0]), flags=cv2.INTER_CUBIC)
    return cv2.getRectSubPix(upright, (int(w), int(h)), (cx, cy)), float(angle)


def segment_regions(doc: np.ndarray) -> tuple[np.ndarray, int]:
    doc = doc[8:-8, 8:-8]  # trim the desk edge, which would otherwise enclose every region
    edges = cv2.Canny(cv2.cvtColor(doc, cv2.COLOR_BGR2GRAY), 50, 150)
    blocks = cv2.dilate(edges, np.ones((5, 25), np.uint8))
    contours, _ = cv2.findContours(blocks, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out, count = doc.copy(), 0
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if 80 < w < doc.shape[1] * 0.95 and h > 20:
            count += 1
            cv2.rectangle(out, (x, y), (x + w, y + h), (255, 140, 0), 2)
    return out, count


def squash(text: str) -> str:
    return "".join(text.split()).lower()


def process_documents() -> list[dict]:
    make_documents()
    ocr = RapidOCR()
    records = []
    for name, (title, fields, angle) in DOCUMENTS.items():
        doc, found_angle = extract_document(cv2.imread(str(DATA_DIR / f"{name}.png")))
        regions, count = segment_regions(doc)
        cv2.imwrite(str(OUT_DIR / f"{name}_corrected.png"), doc)
        cv2.imwrite(str(OUT_DIR / f"{name}_regions.png"), regions)
        result, _ = ocr(doc)
        lines = [r[1] for r in (result or [])]
        expected = [title, *fields]
        scores = [max((difflib.SequenceMatcher(None, squash(e), squash(l)).ratio() for l in lines), default=0.0)
                  for e in expected]
        records.append({
            "document": name, "correction_angle_deg": round(found_angle, 2), "regions": count,
            "ocr_lines": lines,
            "exact_field_accuracy": round(sum(s == 1.0 for s in scores) / len(scores), 3),
            "mean_text_similarity": round(float(np.mean(scores)), 3),
        })
    return records


detector = cv2.FaceDetectorYN.create(str(ROOT / "models" / "face_detection_yunet_2023mar.onnx"), "", (250, 250))
recogniser = cv2.FaceRecognizerSF.create(str(ROOT / "models" / "face_recognition_sface_2021dec.onnx"), "")


def face_features(path: Path):
    """Detect the face nearest the image centre and return (image, box, feature vector)."""
    img = cv2.imread(str(path))
    detector.setInputSize((img.shape[1], img.shape[0]))
    _, faces = detector.detect(img)
    if faces is None:
        return img, None, None
    face = min(faces, key=lambda f: abs(f[0] + f[2] / 2 - 125) + abs(f[1] + f[3] / 2 - 125))
    return img, face[:4].astype(int), recogniser.feature(recogniser.alignCrop(img, face)).copy()


def evaluate_faces(limit: int = 100) -> dict:
    """Test on LFW pairs: `limit` same-person pairs and `limit` different-person pairs."""
    images = next(LFW_DIR.rglob("Aaron_Eckhart")).parent

    def path(person: str, number: str) -> Path:
        return images / person / f"{person}_{int(number):04d}.jpg"

    rows = [l.split() for l in (LFW_DIR / "pairsDevTest.txt").read_text().splitlines()[1:]]
    same = [(path(r[0], r[1]), path(r[0], r[2]), True) for r in rows if len(r) == 3][:limit]
    different = [(path(r[0], r[1]), path(r[2], r[3]), False) for r in rows if len(r) == 4][:limit]

    counts = {"true_accept": 0, "false_reject": 0, "false_accept": 0, "true_reject": 0, "no_face": 0}
    examples = []
    for a, b, truth in same + different:
        img_a, box_a, feat_a = face_features(a)
        img_b, box_b, feat_b = face_features(b)
        if feat_a is None or feat_b is None:
            counts["no_face"] += 1
            continue
        score = recogniser.match(feat_a, feat_b, cv2.FaceRecognizerSF_FR_COSINE)
        match = score >= 0.363  # threshold recommended for SFace with cosine similarity
        key = ("true_accept" if match else "false_reject") if truth else ("false_accept" if match else "true_reject")
        counts[key] += 1
        if sum(e[0] == truth for e in examples) < 2:
            for img, (x, y, w, h) in ((img_a, box_a), (img_b, box_b)):
                cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
            row = np.hstack([img_a, img_b])
            label = f"{'same' if truth else 'different'} person, score {score:.2f}: {'MATCH' if match else 'NO MATCH'}"
            cv2.putText(row, label, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
            examples.append((truth, row))
    cv2.imwrite(str(OUT_DIR / "face_matching_examples.png"), np.vstack([r for _, r in examples]))
    tested = sum(v for k, v in counts.items() if k != "no_face")
    return {"pairs_tested": tested, **counts,
            "accuracy": round((counts["true_accept"] + counts["true_reject"]) / tested, 3)}


def main() -> None:
    report = {"documents": process_documents(), "face_matching": evaluate_faces()}
    (OUT_DIR / "biometric_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
