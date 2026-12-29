# DSA02 Computer Vision with OpenCV: Assignment 1 (Tasks 1-3)

- Name: ______
- Register number: ______
- GitHub link: ______
- Python: 3.12
- Libraries: OpenCV 4.14, NumPy, RapidOCR, scikit-learn, Pillow

## Install

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

## Models and data

Download these three files from the [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models) into `models/`:
`object_detection_yolox_2022nov.onnx`, `face_detection_yunet_2023mar.onnx`, `face_recognition_sface_2021dec.onnx`.

Task 3 uses the LFW face dataset. Fetch it once:

```powershell
.venv\Scripts\python -c "from sklearn.datasets import fetch_lfw_pairs; fetch_lfw_pairs(subset='test', data_home='lfw_cache')"
```

Photo sources and licences are in `SOURCES.md`.

## Run

```powershell
.venv\Scripts\python Task01\task01_urban_vision.py
.venv\Scripts\python Task02\task02_infra_inspection.py
.venv\Scripts\python Task03\task03_doc_biometric.py
```

## Results

| Task | What it does | Result |
|---|---|---|
| 1 | Denoising, CLAHE, Canny, Otsu, ORB, YOLOX object detection, scene description | 5 real street photos; people and vehicles named |
| 2 | Filtering, Sobel edges, black-hat crack segmentation, inspection report | 4 real photos; 3 flagged for suspected damage, hairline wall cracks missed |
| 3 | Boundary detection, deskewing, regions, OCR, face matching | 75-100% of fields read exactly per document; 98% face accuracy on 198 LFW pairs |

## Image processing, computer vision and computer graphics

| Approach | Input to output | Example here |
|---|---|---|
| Image processing | Image to image | Denoising and CLAHE in Task 1 |
| Computer vision | Image to information | Keypoints and named objects in Task 1 |
| Computer graphics | Description to image | Drawing the specimen documents |

## Limitations

- The object model has no auto-rickshaw class, so they are labelled car or truck.
- Task 2 takes the category from the file name; it is not a trained classifier.
- Task 2 crack detection is a threshold rule: shadows, joints and window frames can be flagged, and hairline cracks (as in `public_wall.jpg`) are missed.
- Task 3 documents are generated specimens with a blank photo box; face matching is tested separately on LFW.
