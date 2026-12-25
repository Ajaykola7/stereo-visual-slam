"""Read KITTI images, calibration and poses, and score a trajectory the way the benchmark does."""

from __future__ import annotations

import pathlib

import cv2
import numpy as np

from .geometry import StereoCamera, inverse, rotation_angle


class Sequence:
    """Left and right grey images. Works with the odometry layout (image_0) and the raw layout (image_00/data)."""

    def __init__(self, folder, frames=None):
        folder = pathlib.Path(folder)
        for left, right in (("image_0", "image_1"), ("image_00/data", "image_01/data")):
            if (folder / left).is_dir() and (folder / right).is_dir():
                self.left, self.right = sorted((folder / left).glob("*.png")), sorted((folder / right).glob("*.png"))
                break
        else:
            raise FileNotFoundError(f"no KITTI grey images in {folder}")
        if len(self.left) != len(self.right) or not self.left:
            raise ValueError("the left and right folders must hold the same number of images")
        if frames is not None:
            self.left, self.right = self.left[:frames], self.right[:frames]

    def __len__(self):
        return len(self.left)

    def __getitem__(self, index):
        pair = [cv2.imread(str(side[index]), cv2.IMREAD_GRAYSCALE) for side in (self.left, self.right)]
        if pair[0] is None or pair[1] is None:
            raise OSError(f"cannot read {self.left[index]}")
        return pair


def read_camera(path):
    """The grey stereo pair from an odometry calib.txt."""
    rows = {}
    for line in pathlib.Path(path).read_text().splitlines():
        name, _, values = line.partition(":")
        if values.strip():
            rows[name.strip()] = np.array(values.split(), float)
    if "P0" not in rows or "P1" not in rows or rows["P0"].size != 12 or rows["P1"].size != 12:
        raise ValueError(f"{path} has no P0 and P1 lines")
    left, right = rows["P0"].reshape(3, 4), rows["P1"].reshape(3, 4)
    return StereoCamera(left[0, 0], left[0, 2], left[1, 2], -right[0, 3] / right[0, 0])


def read_poses(path):
    rows = np.loadtxt(path, ndmin=2)
    if rows.shape[1] != 12:
        raise ValueError(f"{path} must have 12 numbers per line")
    poses = np.tile(np.eye(4), (len(rows), 1, 1))
    poses[:, :3] = rows.reshape(-1, 3, 4)
    return poses


def write_poses(path, poses):
    np.savetxt(path, np.asarray(poses)[:, :3].reshape(-1, 12), fmt="%.9e")


def drift(truth, estimate, lengths=range(100, 900, 100)):
    """Average drift over every stretch of 100 to 800 m: percent, degrees per 100 m, and the number of stretches."""
    if len(truth) != len(estimate):
        raise ValueError("trajectories differ in length")
    driven = np.r_[0, np.cumsum(np.linalg.norm(np.diff(truth[:, :3, 3], axis=0), axis=1))]
    move, turn = [], []
    for first in range(0, len(truth), 10):
        for length in lengths:
            last = np.searchsorted(driven, driven[first] + length, side="right")
            if last >= len(truth):
                continue
            error = inverse(inverse(estimate[first]) @ estimate[last]) @ inverse(truth[first]) @ truth[last]
            move.append(100 * np.linalg.norm(error[:3, 3]) / length)
            turn.append(np.degrees(rotation_angle(error)) * 100 / length)
    return (float(np.mean(move)), float(np.mean(turn)), len(move)) if move else (0.0, 0.0, 0)


def aligned(truth, estimate):
    """Estimated positions after the rigid motion that fits them best to the true ones."""
    from .pose import rigid_fit

    fit = rigid_fit(estimate[:, :3, 3], truth[:, :3, 3])
    return estimate[:, :3, 3] @ fit[:3, :3].T + fit[:3, 3]


def position_error(truth, estimate):
    """Root mean square position error after the best rigid fit (m)."""
    return float(np.sqrt(((aligned(truth, estimate) - truth[:, :3, 3]) ** 2).sum(1).mean()))
