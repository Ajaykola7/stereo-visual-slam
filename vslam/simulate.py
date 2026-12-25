"""Render stereo images of a made-up street, so that the whole system can be tested without a dataset.

The calibration and the true path are known exactly here, which real data never offers.
"""

from __future__ import annotations

import cv2
import numpy as np

from .geometry import StereoCamera, inverse

SMALL_CAMERA = StereoCamera(focal=360.0, cx=310.0, cy=95.0, baseline=0.54)
SMALL_SIZE = (190, 620)


class Street:
    """Textured buildings round a square block, on textured ground. x is right, y is down, z is forward."""

    def __init__(self, seed=0, side=50.0):
        rng = np.random.default_rng(seed)
        self.side = side
        boxes = []
        for line, outward in ((-7.0, -1), (side + 7.0, 1)):
            for along_x in (True, False):
                s = -20.0
                while s < side + 20.0:
                    wide, deep, tall, gap, back = rng.uniform((5, 5, 4, 0.5, 0), (11, 9, 12, 3, 2))
                    near, far = sorted((line + outward * back, line + outward * (back + deep)))
                    boxes.append((s, near, s + wide, far, tall) if along_x else (near, s, far, s + wide, tall))
                    s += wide + gap
        boxes += [(7.0 + b, 7.0 + b, side - 7.0 - b, side - 7.0 - b, t) for b, t in ((0.0, 3.0), (3.0, 9.0))]
        boxes = np.array(boxes)
        self.low = np.column_stack([boxes[:, 0], -boxes[:, 4], boxes[:, 1]])          # y points down, so up is negative
        self.high = np.column_stack([boxes[:, 2], np.zeros(len(boxes)), boxes[:, 3]])
        self.shade = rng.uniform(0.6, 1.1, len(boxes) + 1)
        self.textures = []
        base = sum(cv2.resize(rng.random((n, n), np.float32), (1024, 1024), interpolation=cv2.INTER_CUBIC) * w
                   for n, w in ((1024, 0.25), (512, 0.35), (128, 0.5), (32, 0.4)))
        base = np.clip((base - base.mean()) / base.std() * 45 + 125, 5, 250).astype(np.float32)
        for level in range(6):                                                          # blurred copies for far surfaces
            blur = 2.0 ** level * 0.5
            self.textures.append(cv2.GaussianBlur(base, (0, 0), blur, borderType=cv2.BORDER_REFLECT))

    def render(self, camera, pose, size=SMALL_SIZE):
        """Grey image from a camera-to-world pose, by casting one ray per pixel."""
        v, u = np.mgrid[:size[0], :size[1]].astype(np.float32)
        ray = np.stack([(u - camera.cx) / camera.focal, (v - camera.cy) / camera.focal, np.ones_like(u)], -1).reshape(-1, 3)
        ray = ray @ pose[:3, :3].T.astype(np.float32)
        start = pose[:3, 3].astype(np.float32)
        ray = np.where(np.abs(ray) < 1e-7, 1e-7, ray)
        with np.errstate(divide="ignore"):
            best = np.where(ray[:, 1] > 0, -start[1] / ray[:, 1], np.inf)                 # the ground, at y = 0
        which, axis = np.full(len(ray), len(self.low)), np.full(len(ray), 1)
        number = np.arange(len(ray)).reshape(size)
        for i, (low, high) in enumerate(zip(self.low.astype(np.float32), self.high.astype(np.float32))):
            part = number[self._window(camera, pose, low, high, size)].ravel()         # only the pixels it can cover
            if len(part) == 0:
                continue
            a, b = (low - start) / ray[part], (high - start) / ray[part]
            near, far = np.minimum(a, b), np.maximum(a, b)
            enter = near.max(1)
            hit = (enter <= far.min(1)) & (enter > 0.1) & (enter < best[part])
            best[part[hit]], which[part[hit]], axis[part[hit]] = enter[hit], i, near[hit].argmax(1)
        sky = ~np.isfinite(best) | (best > 150)
        spot = start + ray * np.where(sky, 1.0, best)[:, None]
        across = np.where(axis == 0, spot[:, 2], spot[:, 0]) + 3.7 * which
        along = np.where(axis == 1, spot[:, 2], spot[:, 1])
        scale = 40.0                                                                    # texture pixels per metre
        level = np.clip(np.log2(np.maximum(best * scale / camera.focal, 1e-3) + 1e-9), 0, 5)
        level = np.where(sky, 0, level)
        lower = np.floor(level).astype(int)
        blend = (level - lower).astype(np.float32)
        x, y = (across * scale % 1023).astype(np.float32), (along * scale % 1023).astype(np.float32)
        stack = np.stack([cv2.remap(t, x.reshape(size), y.reshape(size), cv2.INTER_LINEAR).ravel() for t in self.textures])
        row = np.arange(len(ray))
        value = stack[lower, row] * (1 - blend) + stack[np.minimum(lower + 1, 5), row] * blend
        value = np.where(sky, 230.0, value * self.shade[which])
        return value.reshape(size)

    @staticmethod
    def _window(camera, pose, low, high, size):
        corners = np.array([[x, y, z] for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])])
        local = (corners - pose[:3, 3]) @ pose[:3, :3]
        if (local[:, 2] < 0.1).all():
            return slice(0), slice(0)
        if (local[:, 2] < 0.1).any():
            return slice(None), slice(None)
        u = camera.focal * local[:, 0] / local[:, 2] + camera.cx
        v = camera.focal * local[:, 1] / local[:, 2] + camera.cy
        return (slice(max(0, int(v.min()) - 1), max(0, min(size[0], int(v.max()) + 2))),
                slice(max(0, int(u.min()) - 1), max(0, min(size[1], int(u.max()) + 2))))

    def pair(self, camera, pose, rng=None, size=SMALL_SIZE, noise=2.0):
        """Left and right image as a camera would deliver them, with some sensor noise."""
        shift = np.eye(4)
        shift[0, 3] = camera.baseline
        images = [self.render(camera, p, size) for p in (pose, pose @ shift)]
        if rng is not None:
            images = [i + rng.normal(0, noise, size) for i in images]
        return [np.clip(np.round(i), 0, 255).astype(np.uint8) for i in images]


def drive(side=50.0, laps=1.1, step=0.5, height=1.6, radius=6.0):
    """Camera-to-world poses for a lap and a bit round the block, turning left at every corner."""
    straight, arc = side - 2 * radius, radius * np.pi / 2
    s = np.arange(0.0, laps * 4 * (straight + arc), step)
    corner, rest = np.divmod(s, straight + arc)
    turn = np.clip(rest - straight, 0, None) / radius
    x = np.minimum(rest, straight) + radius + radius * np.sin(turn) - side / 2
    z = radius * (1 - np.cos(turn)) - side / 2
    yaw = corner * np.pi / 2
    px, pz = np.cos(yaw) * x - np.sin(yaw) * z, np.sin(yaw) * x + np.cos(yaw) * z
    heading = yaw + turn                                                                # direction of travel in the x-z plane
    poses = np.tile(np.eye(4), (len(s), 1, 1))
    poses[:, :3, 2] = np.column_stack([np.cos(heading), np.zeros(len(s)), np.sin(heading)])
    poses[:, :3, 1] = [0, 1, 0]
    poses[:, :3, 0] = np.cross(poses[:, :3, 1], poses[:, :3, 2])
    poses[:, :3, 3] = np.column_stack([px + side / 2, np.full(len(s), -height), pz + side / 2])
    return poses


def relative_to_first(poses):
    return inverse(poses[0]) @ poses
