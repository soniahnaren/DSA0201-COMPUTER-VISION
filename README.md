# DSA02 Computer Vision with OpenCV: Assignment 1 (Tasks 1-9)

- Name: ______
- Register number: ______
- GitHub link: ______
- Python: 3.12
- Libraries: OpenCV 4.14, NumPy, RapidOCR, scikit-learn, Pillow, Matplotlib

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
.venv\Scripts\python Task04\task04_vehicle_tracking.py
.venv\Scripts\python Task05\task05_applications.py
.venv\Scripts\python Task06\task06_calibration.py
.venv\Scripts\python Task07\task07_stereo_distance.py
.venv\Scripts\python Task08\task08_multiview.py
.venv\Scripts\python Task09\task09_structure.py
```

## Results

| Task | What it does | Result |
|---|---|---|
| 1 | Denoising, CLAHE, Canny, Otsu, ORB, YOLOX object detection, scene description | 5 real street photos; people and vehicles named |
| 2 | Filtering, Sobel edges, black-hat crack segmentation, inspection report | 4 real photos; 3 flagged for suspected damage, hairline wall cracks missed |
| 3 | Boundary detection, deskewing, regions, OCR, face matching | 75-100% of fields read exactly per document; 98% face accuracy on 198 LFW pairs |
| 4 | Vehicle detection, tracking IDs, trajectories, direction, speed | Demo video: 3 vehicles, 3 IDs; 7 IDs under occlusion (identity is lost) |
| 5 | Six application areas, compared in `Task05/ANALYSIS.md` | Sample output for each area; VR is analysis and scene detection only |
| 6 | Chessboard calibration and undistortion | 14 generated views: 0.29 px reprojection error, focal length 599 against true 600 |
| 7 | Rectification, SGBM disparity, distance | Generated road scene: distance error under 2% |
| 8 | SIFT, ORB, AKAZE matching, F and E matrices, epipolar lines (see `Task08/ANALYSIS.md`) | Generated views: inlier ratio 0.68-0.90; some pairs give poor rotation estimates |
| 9 | 3D coordinates of structural points from two and three views | Generated building: dimension errors up to 3.1%, one known width sets the scale |

Tasks 4 to 9 use generated inputs. To use real ones, add `Task04/data/traffic.mp4`, `Task05/data/xray.jpg`, chessboard photos in `Task06/data`, or `left.png`, `right.png` and `calib.json` in `Task07/data`, `view1.jpg` to `view3.jpg` in `Task08/data`, or those plus `points.json` in `Task09/data` (formats in the scripts).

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
- Task 4 demo video is made by sliding cut-out vehicles over a plain road. Speed uses an assumed 0.03 m per pixel and is not reported for other videos. Low light and occlusion are simulated.
- Tasks 6 and 7 results come from rendered images, so real cameras will give larger errors.
- Tasks 8 and 9 use rendered views. In Task 9 the corner points are the true projections with 0.5 px noise, standing in for hand-picked points.
