# Task 5: Computer vision in healthcare, multimedia and immersive technologies

Run `task05_applications.py` to produce the sample images referred to below.

## 1. Medical image analysis (X-ray, MRI, CT)
Workflow: denoise, enhance contrast, segment, measure regions, have a clinician review.
The sample uses a top-hat filter to flag areas brighter than their surroundings (`outputs/medical_regions.png`). The default input is a generated phantom, not a patient scan. It flags the bright spot and also, wrongly, the gap between the two lungs.
Limitation: a brightness rule cannot tell disease from bone, vessels or devices.
Recommendation: a U-Net style network trained on expert-labelled scans, validated per modality, used to assist and not to diagnose.

## 2. Content-based image retrieval
Workflow: extract colour (HSV histogram), texture (gradient orientation histogram) and shape (Hu moments of edges), then rank by distance (`outputs/retrieval_top3.jpg`).
Limitation: similar colours do not mean similar content.
Recommendation: these features for small collections; deep embeddings with a vector index for large ones.

## 3. Video activity and event detection
Workflow: frame difference, threshold the changed area, raise an event.
Limitation: lighting changes and camera shake look like motion, and it does not say which activity is happening.
Recommendation: background subtraction plus object tracking; a 3D CNN or video transformer to name activities.

## 4. Multimedia content management
Workflow: split video into shots, keep keyframes (`outputs/keyframes.jpg`), detect objects and read text in them, and index the results for search. This combines Tasks 1, 3 and 4.
Limitation: a histogram change misses cuts between similar-looking scenes; audio is ignored.
Recommendation: keyframes, object tags and OCR text stored in one search index.

## 5. Virtual reality
VR systems track the headset and hands, map the room and find floors and obstacles so virtual objects behave realistically.
Workflow: cameras and motion sensors, SLAM for position, depth for surfaces, then rendering.
Limitation: latency causes discomfort; blank walls and fast motion lose tracking.
Recommendation: visual-inertial SLAM with depth sensing.

## 6. Augmented reality
Workflow: detect an object or marker, estimate its pose, draw virtual information aligned to it.
Samples: labels on detected objects (`outputs/ar_labels.jpg`) and a panel warped onto an ArUco marker (`outputs/ar_marker.png`).
Limitation: markers must be visible; markerless AR needs texture and good light.
Recommendation: markers for fixed signs; SLAM with object detection outdoors.

## Comparison

| Application | Algorithm in sample | Input | Processing cost | Output |
|---|---|---|---|---|
| Medical analysis | Top-hat and threshold | Grey-scale scan | Low (deep model: high) | Suspected regions |
| Image retrieval | Colour, gradient, Hu features | Image collection | Low per image, grows with collection | Ranked similar images |
| Activity detection | Frame differencing | Video | Low (3D CNN: high) | Motion events |
| Content management | Keyframes and detection | Video and images | Medium | Searchable index |
| VR scene understanding | SLAM and depth (not implemented) | Cameras, motion sensors | High, real time | Position and room map |
| AR overlay | ArUco, YOLOX | Live camera | Medium, real time | Information drawn on the scene |
