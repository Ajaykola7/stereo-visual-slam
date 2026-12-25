"""Run stereo visual SLAM on a KITTI drive and score it if the true poses are given.

    python3 run.py --images <sequence folder> --calib calib.txt --truth 07.txt --out out
"""

import argparse
import json
import pathlib
import time

import numpy as np

from vslam.geometry import inverse
from vslam.kitti import Sequence, drift, position_error, read_camera, read_poses, write_poses
from vslam.slam import Options, Slam


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--images", required=True, help="folder with image_0 and image_1, or image_00/data and image_01/data")
    parser.add_argument("--calib", required=True, help="calib.txt from the odometry benchmark")
    parser.add_argument("--truth", help="true poses, to score the result")
    parser.add_argument("--out", default="out")
    parser.add_argument("--frames", type=int, help="stop after this many frames")
    parser.add_argument("--no-loops", action="store_true", help="switch loop closure off")
    parser.add_argument("--no-bundle", action="store_true", help="switch bundle adjustment off")
    arguments = parser.parse_args()

    sequence = Sequence(arguments.images, arguments.frames)
    truth = read_poses(arguments.truth) if arguments.truth else None
    count = len(sequence) if truth is None else min(len(sequence), len(truth))
    slam = Slam(read_camera(arguments.calib), Options(loops=not arguments.no_loops, bundle=not arguments.no_bundle))
    took = []
    for i in range(count):
        left, right = sequence[i]
        start = time.perf_counter()
        slam.add(left, right)
        took.append(time.perf_counter() - start)
        if (i + 1) % 100 == 0:
            print(f"{i + 1} frames, {len(slam.keyframes)} keyframes, {len(slam.loops)} loop closures")

    start = time.perf_counter()
    if not arguments.no_bundle:
        slam.finish()
    finishing = time.perf_counter() - start
    path = slam.trajectory()
    summary = {"frames": count, "keyframes": len(slam.keyframes), "lost_frames": slam.lost, "map_points": int(len(slam.position)),
               "loops": [vars(loop) for loop in slam.loops],
               "milliseconds_per_frame": {"median": 1000 * float(np.median(took)), "mean": 1000 * float(np.mean(took)), "worst": 1000 * max(took)},
               "final_adjustment_seconds": finishing}
    if truth is not None:
        percent, degrees, stretches = drift(truth[:count], path)
        summary.update({"drift_percent": percent, "rotation_deg_per_100m": degrees, "stretches": stretches,
                    "position_error_m": position_error(truth[:count], path),
                    "end_point_error_m": float(np.linalg.norm((inverse(inverse(truth[0]) @ truth[count - 1]) @ path[-1])[:3, 3]))})
        print(f"drift {percent:.3f} %, rotation {degrees:.3f} deg/100m, position error {summary['position_error_m']:.2f} m")
    out = pathlib.Path(arguments.out)
    out.mkdir(parents=True, exist_ok=True)
    write_poses(out / "trajectory.txt", path)
    np.savez_compressed(out / "map.npz", points=slam.well_seen_points().astype(np.float32))
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(f"{summary['milliseconds_per_frame']['mean']:.0f} ms per frame; results in {out}/")


if __name__ == "__main__":
    main()
