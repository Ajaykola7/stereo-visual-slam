"""Visual SLAM on a rendered street. Needs no dataset; takes about a minute.

    python3 demo.py
"""

import numpy as np

from vslam.kitti import position_error
from vslam.simulate import SMALL_CAMERA, Street, drive, relative_to_first
from vslam.slam import Options, Slam


def main():
    street, path = Street(seed=1), drive(step=0.6)
    truth = relative_to_first(path)
    rng = np.random.default_rng(0)
    print(f"Rendering {len(path)} stereo pairs of a drive round the block ...")
    frames = [street.pair(SMALL_CAMERA, pose, rng) for pose in path]
    for name, options in (("tracking only", Options(bundle=False, loops=False)), ("+ bundle adjustment", Options(loops=False)),
                          ("+ loop closure", Options()), ("+ final adjustment", Options())):
        slam = Slam(SMALL_CAMERA, options)
        for left, right in frames:
            slam.add(left, right)
        if name == "+ final adjustment":
            slam.finish()
        print(f"{name:22s} position error {position_error(truth, slam.trajectory()):.3f} m, {len(slam.keyframes)} keyframes, "
              f"{len(slam.loops)} loop closures, {slam.lost} frames lost")


if __name__ == "__main__":
    main()
