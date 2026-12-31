# Task 8: Multiple-view geometry analysis

Results are from three generated views of a textured building (`outputs/multiview_report.json`).

## Epipolar geometry
The fundamental matrix F relates pixels in two views: a point in one image must lie on a line (the epipolar line) in the other.
The essential matrix E is the calibrated form, using the camera matrix K, and gives the rotation and translation direction between cameras. Translation length cannot be recovered from images alone.
E is estimated directly here (five-point method), because computing it from F was unreliable with mostly flat surfaces.

## Viewpoint and feature methods
- SIFT, ORB and AKAZE all matched hundreds of points.
- Low epipolar error does not prove the camera pose is right: AKAZE on pair 2-3 (about 14 degrees) and SIFT on pair 1-3 (about 27 degrees) had large rotation errors with sub-pixel epipolar error.

## Conditions (SIFT inlier ratio, pair 1-2)
| Condition | Inlier ratio |
|---|---|
| Original | 0.78 |
| Dark second view | 0.61 |
| Blurred (few features) | 0.56 |
| Occlusion | 0.41 |
| Repeated windows | 0.13 |

## Limitations
- Repeated patterns produce confident but wrong matches.
- Occlusion and blur remove correspondences.
- Flat scenes and small camera movement make the estimates unstable.
