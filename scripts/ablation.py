"""Compare the full system with simpler versions of itself, and with a typical tutorial pipeline.

    python3 scripts/ablation.py --images <sequence folder> --calib calib.txt --truth 07.txt

Every version runs on several copies of the drive with faint random noise added
to the images (one grey level), so the table shows how repeatable each score is.
"""

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import argparse
import json
import pathlib
import sys
from multiprocessing import Pool

import cv2
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from vslam.features import Extractor  # noqa: E402
from vslam.geometry import inverse  # noqa: E402
from vslam.kitti import Sequence, drift, position_error, read_camera, read_poses  # noqa: E402
from vslam.slam import Options, Slam, mutual_matches  # noqa: E402

VERSIONS = {
    "Tutorial pipeline (ORB matches + OpenCV PnP, frame to frame)": None,
    "Optical-flow tracking against a map": dict(bundle=False, loops=False),
    "+ bundle adjustment": dict(loops=False),
    "+ loop closure": dict(),
    "+ final adjustment of the whole drive (full system)": dict(finish=True),
}


def tutorial(camera, frames):
    """Match each frame to the one before and solve for the motion with OpenCV."""
    matrix = np.array([[camera.focal, 0, camera.cx], [0, camera.focal, camera.cy], [0, 0, 1.0]])
    extract, poses, last = Extractor(1500), [np.eye(4)], None
    for left, right in frames:
        frame = extract(left, right)
        if last is not None:
            match = mutual_matches(frame.descriptors, last.descriptors)
            found = np.flatnonzero(match >= 0)
            step = np.eye(4)
            if len(found) >= 6:
                ok, r, t, _ = cv2.solvePnPRansac(camera.back_project(last.measured[match[found]]), frame.measured[found, :2], matrix, None,
                                                 iterationsCount=200, reprojectionError=2.0)
                if ok:
                    step[:3, :3], step[:3, 3] = cv2.Rodrigues(r)[0], t.ravel()
            poses.append(poses[-1] @ inverse(step))
        last = frame
    return np.stack(poses)


def score(job):
    name, seed, arguments = job
    cv2.setNumThreads(1)
    truth, sequence = read_poses(arguments.truth), Sequence(arguments.images)
    count = min(len(truth), len(sequence))
    camera, rng = read_camera(arguments.calib), np.random.default_rng(seed)

    def frames():
        for i in range(count):
            yield [np.clip(np.round(image + rng.normal(0, 1, image.shape)), 0, 255).astype(np.uint8) for image in sequence[i]]

    if VERSIONS[name] is None:
        path = tutorial(camera, frames())
    else:
        options = dict(VERSIONS[name])
        finish = options.pop("finish", False)
        slam = Slam(camera, Options(seed=seed, **options))
        for left, right in frames():
            slam.add(left, right)
        if finish:
            slam.finish()
        path = slam.trajectory()
    percent, degrees, _ = drift(truth[:count], path)
    return name, {"drift_percent": percent, "rotation_deg_per_100m": degrees, "position_error_m": position_error(truth[:count], path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--images", required=True)
    parser.add_argument("--calib", required=True)
    parser.add_argument("--truth", required=True)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--workers", type=int, default=4)
    arguments = parser.parse_args()
    results = {name: [] for name in VERSIONS}
    with Pool(arguments.workers) as pool:
        for name, result in pool.imap(score, [(n, s, arguments) for n in VERSIONS for s in range(arguments.seeds)]):
            results[name].append(result)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results/ablation.json").write_text(json.dumps(results, indent=1) + "\n")
    print("| Version | Drift | Rotation (deg/100 m) | Position error |\n|---|---|---|---|")
    for name, runs in results.items():
        cells = []
        for key, unit, digits in (("drift_percent", "%", 2), ("rotation_deg_per_100m", "", 2), ("position_error_m", " m", 2)):
            values = [r[key] for r in runs]
            cells.append(f"{np.mean(values):.{digits}f}{unit} ({min(values):.{digits}f} to {max(values):.{digits}f})")
        print(f"| {name} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
