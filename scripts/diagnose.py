"""Where does the remaining error come from? Two experiments on rendered streets, where the calibration is exact.

    python3 scripts/diagnose.py [--images <sequence folder> --calib calib.txt --truth 07.txt]

1. Heading: is the error in each turn a fixed share of the turn? Then something
   is scaled wrongly. Compares rendered streets with the real drive, if given.
2. Optical flow: how does the size of the compared patch change the result?
"""

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import argparse
import pathlib
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from vslam.geometry import inverse, log  # noqa: E402
from vslam.kitti import Sequence, position_error, read_camera, read_poses  # noqa: E402
from vslam.simulate import SMALL_CAMERA, Street, drive, relative_to_first  # noqa: E402
from vslam.slam import Options, Slam  # noqa: E402


def track(camera, frames, window=11):
    slam = Slam(camera, Options(loops=False, flow_window=window))
    for left, right in frames:
        slam.add(left, right)
    return slam.trajectory()


def turn_error(truth, estimate):
    """Heading error as a share of the angle turned, by least squares over all frames."""
    true_step = inverse(truth[:-1]) @ truth[1:]
    turned = log(true_step)[:, 4]
    error = log(inverse(true_step) @ inverse(estimate[:-1]) @ estimate[1:])[:, 4]
    return float(turned @ error / (turned @ turned))


def synthetic(job):
    seed, window = job
    street, path, rng = Street(seed), drive(step=0.6), np.random.default_rng(seed)
    truth = relative_to_first(path)
    estimate = track(SMALL_CAMERA, (street.pair(SMALL_CAMERA, pose, rng) for pose in path), window)
    return window, turn_error(truth, estimate), position_error(truth, estimate)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--images")
    parser.add_argument("--calib")
    parser.add_argument("--truth")
    arguments = parser.parse_args()
    with Pool(4) as pool:
        results = pool.map(synthetic, [(seed, window) for window in (21, 11) for seed in range(1, 5)], chunksize=1)
    for window in (21, 11):
        mine = [r for r in results if r[0] == window]
        print(f"rendered streets, {window} px patch: heading error {100 * np.mean([r[1] for r in mine]):+.2f}% of the turn "
              f"({', '.join(f'{100 * r[1]:+.2f}' for r in mine)}), position error {np.mean([r[2] for r in mine]):.2f} m "
              f"({', '.join(f'{r[2]:.2f}' for r in mine)})")
    if arguments.images:
        sequence, truth = Sequence(arguments.images), read_poses(arguments.truth)
        count = min(len(sequence), len(truth))
        for window in (21, 11):
            estimate = track(read_camera(arguments.calib), (sequence[i] for i in range(count)), window)
            print(f"KITTI, {window} px patch: heading error {100 * turn_error(truth[:count], estimate):+.2f}% of the turn, "
                  f"position error {position_error(truth[:count], estimate):.2f} m without loop closure")


if __name__ == "__main__":
    main()
