# stereo-visual-slam

Visual SLAM from two cameras in Python: it works out where a car has been, and maps what it saw, from images alone. OpenCV finds and follows the image features. Everything after that is written here in NumPy: pose estimation, bundle adjustment, place recognition, pose graph and map merging.

On a real 694 m city drive from KITTI it ends 7 cm from where it should, with an average position error of 0.6 m.

![Map, path and error on KITTI sequence 07](docs/kitti07.png)

## Quick start

```bash
pip install -r requirements.txt
python3 demo.py                                 # SLAM on a rendered street, no dataset needed
python3 -m unittest discover -s tests -t .      # 36 tests
```

On real data, with the [KITTI](https://www.cvlibs.net/datasets/kitti/) raw drive `2011_09_30_drive_0027` (synced) and the odometry benchmark's calibration and poses for sequence 07:

```bash
python3 run.py --images 2011_09_30_drive_0027_sync --calib sequences/07/calib.txt --truth poses/07.txt --out out
```

In your own code:

```python
from vslam.kitti import Sequence, read_camera
from vslam.slam import Slam

slam = Slam(read_camera("calib.txt"))
for left, right in Sequence("2011_09_30_drive_0027_sync"):
    pose = slam.add(left, right)             # 4x4, camera to world
slam.finish()                                # adjust the whole drive once more
path, points = slam.trajectory(), slam.well_seen_points()
```

## Results

KITTI sequence 07: 1,101 stereo pairs, 694 m, scored with the benchmark's own measure (average drift over every stretch of 100 to 800 m) and with the RMS position error after a rigid fit. The first row is the pipeline most tutorials stop at; each row after it adds one part. Every version ran 8 times with a little image noise (1 grey level); brackets show the lowest and highest result.

| Version | Drift | Rotation error per 100 m | Position error |
|---|---|---|---|
| ORB matches + OpenCV PnP, frame to frame | 1.82% (1.74 to 1.91) | 1.17° (1.08 to 1.21) | 3.36 m (3.12 to 3.63) |
| Optical-flow tracking against a map | 1.37% (1.31 to 1.45) | 0.78° (0.71 to 0.83) | 2.45 m (2.23 to 2.64) |
| + bundle adjustment | 1.08% (1.05 to 1.11) | 0.57° (0.55 to 0.60) | 1.77 m (1.67 to 1.89) |
| + loop closure | 0.61% (0.57 to 0.65) | 0.33° (0.32 to 0.36) | 0.56 m (0.50 to 0.66) |
| **+ final adjustment (full system)** | **0.58%** (0.53 to 0.73) | **0.31°** (0.28 to 0.42) | **0.57 m** (0.50 to 0.81) |

Reproduce it with `python3 scripts/ablation.py`. The final adjustment is the weakest of these steps: on this drive its gain is within the noise.

## How it works

```
stereo pair -> follow known points with optical flow -> pose against the map -> new keyframe? -> new points from stereo
                                                                                     |
                       bundle adjustment over the last keyframes  <------------------+
                                                                                     |
                  seen this place before? -> do the points really fit? -> could drift explain it? -> pose graph
                                                                                     |
                                                            merge doubled points -> adjust the whole drive
```

| Module | What it does |
|---|---|
| `geometry.py` | Rigid motions with exponential and logarithm, the stereo camera model, rigid alignment. |
| `features.py` | Corners spread over the image, optical flow checked forwards and backwards, sub-pixel stereo depth. |
| `pose.py` | Camera pose by Gauss-Newton with a robust cost, started by RANSAC when tracking is lost. |
| `bundle.py` | Bundle adjustment: poses and points together, solving the small camera system through the Schur complement. |
| `places.py` | Finds images of the same place by hashing binary descriptors. |
| `posegraph.py` | Spreads a loop's correction over the path, with a sparse solver. |
| `slam.py` | Ties it together: keyframes, loop checks, recovery, merging. |
| `simulate.py` | Renders a textured street block with exact ground truth, for the tests and the demo. |

### What I learned from the errors

- **Most of the remaining error is in the turns, and it looks like calibration.** On KITTI the heading error is a steady +0.65% of every turn. On rendered streets, where the calibration is exact, the same code makes +0.03%. That fits with [Cvišić et al.](https://arxiv.org/abs/2109.03462), who recalibrated KITTI's cameras and improved three different systems by doing so. I tried to recover the calibration from the images alone, which made things worse, so the published one is used here.
- **Optical flow has a bias of its own.** On the road, the near half of each compared patch moves faster than the far half, which pulls the match downwards. Comparing 11 pixel patches instead of OpenCV's default 21 halves the position error on rendered streets, from 0.59 m to 0.28 m before loop closure, and helps a little on KITTI.
- **Repeating facades cause false loops.** Enough points can agree on a wrong place. A loop is now also refused when drift since the last visit could not plausibly explain the correction.
- **After a loop, the map holds everything twice.** Moving the path is not enough: the points seen on both visits have to be merged, or later adjustments pull the two copies apart again.

`python3 scripts/diagnose.py` reproduces the first two.

## Limits

- **One real sequence.** I had KITTI 07 only, and chose the settings while looking at it and at rendered streets. Expect somewhat worse numbers elsewhere.
- **Not comparable with published systems.** Those are scored on many sequences, this on one. The point here is a complete system that is small enough to read.
- **Not steadily real time.** On an Apple M3 Pro a frame took 45 ms on average, but frames with a new keyframe or loop took up to 0.3 s in the same thread. A C++ system would move that work to the background.
- **No moving-object handling** beyond the robust cost, no IMU, and rectified images are assumed.

## References

- Geiger et al., "Vision meets Robotics: The KITTI Dataset", IJRR 2013. The figure above is made from KITTI data, which is licensed [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/). The dataset is not included here.
- Cvišić, Marković and Petrović, "Recalibrating the KITTI Dataset Camera Setup for Improved Odometry Accuracy", ECMR 2021.
- Mur-Artal and Tardós, "ORB-SLAM2", T-RO 2017: the overall structure of keyframes, loops and a final adjustment.
- Triggs et al., "Bundle Adjustment: A Modern Synthesis", 2000.

## Where the numbers come from

Every number in this README comes from running the code in this repository.

## License

MIT, for the code. See [LICENSE](LICENSE).
