"""Rigid motions and the stereo camera model, for whole arrays at once.

A pose is a 4x4 matrix. Tangent vectors are (translation, rotation). Functions
accept any number of leading dimensions.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def hat(w):
    """Cross-product matrices: hat(w) @ v == cross(w, v)."""
    w = np.asarray(w, dtype=float)
    out = np.zeros(w.shape[:-1] + (3, 3))
    out[..., 0, 1], out[..., 0, 2], out[..., 1, 2] = -w[..., 2], w[..., 1], -w[..., 0]
    out[..., 1, 0], out[..., 2, 0], out[..., 2, 1] = w[..., 2], -w[..., 1], w[..., 0]
    return out


def _coefficients(angle):
    """sin(a)/a, (1-cos a)/a^2 and (a-sin a)/a^3, safe near zero."""
    small = angle < 1e-4
    a = np.where(small, 1.0, angle)
    square = angle * angle
    return (np.where(small, 1 - square / 6, np.sin(a) / a),
            np.where(small, 0.5 - square / 24, (1 - np.cos(a)) / a ** 2),
            np.where(small, 1 / 6 - square / 120, (a - np.sin(a)) / a ** 3))


def exp(x):
    """Tangent vectors (..., 6) to poses (..., 4, 4)."""
    x = np.asarray(x, dtype=float)
    w = x[..., 3:]
    a, b, c = (v[..., None, None] for v in _coefficients(np.linalg.norm(w, axis=-1)))
    k = hat(w)
    k2 = k @ k
    out = np.zeros(x.shape[:-1] + (4, 4))
    out[..., :3, :3] = np.eye(3) + a * k + b * k2
    out[..., :3, 3] = ((np.eye(3) + b * k + c * k2) @ x[..., :3, None])[..., 0]
    out[..., 3, 3] = 1.0
    return out


def rotation_log(r):
    """Rotation matrices (..., 3, 3) to rotation vectors, through quaternions so that half turns work."""
    r = np.asarray(r, dtype=float)
    m00, m11, m22 = r[..., 0, 0], r[..., 1, 1], r[..., 2, 2]
    squares = np.stack([1 + m00 + m11 + m22, 1 + m00 - m11 - m22, 1 - m00 + m11 - m22, 1 - m00 - m11 + m22], -1)
    best = squares.argmax(-1)
    s = np.sqrt(np.maximum(np.take_along_axis(squares, best[..., None], -1)[..., 0], 1e-300)) * 2
    a, b, c = r[..., 2, 1] - r[..., 1, 2], r[..., 0, 2] - r[..., 2, 0], r[..., 1, 0] - r[..., 0, 1]
    d, e, f = r[..., 1, 0] + r[..., 0, 1], r[..., 0, 2] + r[..., 2, 0], r[..., 2, 1] + r[..., 1, 2]
    quarter = s * s / 4
    table = np.stack([np.stack([quarter, a, b, c], -1), np.stack([a, quarter, d, e], -1),
                      np.stack([b, d, quarter, f], -1), np.stack([c, e, f, quarter], -1)], -2)
    q = np.take_along_axis(table, best[..., None, None], -2)[..., 0, :] / s[..., None]
    q = np.where(q[..., :1] < 0, -q, q)
    v = q[..., 1:]
    n = np.linalg.norm(v, axis=-1)
    small = n < 1e-9
    scale = np.where(small, 2.0 / np.maximum(q[..., 0], 1e-12), 2 * np.arctan2(n, q[..., 0]) / np.where(small, 1.0, n))
    return v * scale[..., None]


def left_jacobian_inverse(w):
    """Inverse of the SO(3) left Jacobian."""
    w = np.asarray(w, dtype=float)
    angle = np.linalg.norm(w, axis=-1)
    small = angle < 1e-4
    a = np.where(small, 1.0, angle)
    half = a / 2
    c = np.where(small, 1 / 12 + angle ** 2 / 720, (1 - half / np.tan(np.where(small, 1.0, half))) / a ** 2)
    k = hat(w)
    return np.eye(3) - 0.5 * k + c[..., None, None] * (k @ k)


def log(t):
    """Poses (..., 4, 4) to tangent vectors (..., 6)."""
    t = np.asarray(t, dtype=float)
    w = rotation_log(t[..., :3, :3])
    v = (left_jacobian_inverse(w) @ t[..., :3, 3, None])[..., 0]
    return np.concatenate([v, w], -1)


def inverse(t):
    t = np.asarray(t, dtype=float)
    out = np.zeros_like(t)
    r = np.swapaxes(t[..., :3, :3], -1, -2)
    out[..., :3, :3] = r
    out[..., :3, 3] = -(r @ t[..., :3, 3, None])[..., 0]
    out[..., 3, 3] = 1.0
    return out


def transform(t, points):
    """Apply poses (..., 4, 4) to points (..., 3)."""
    return (t[..., :3, :3] @ points[..., None])[..., 0] + t[..., :3, 3]


def adjoint(t):
    out = np.zeros(t.shape[:-2] + (6, 6))
    r = t[..., :3, :3]
    out[..., :3, :3] = out[..., 3:, 3:] = r
    out[..., :3, 3:] = hat(t[..., :3, 3]) @ r
    return out


def orthonormalized(t):
    """Remove the rounding error that builds up in a rotation after many products."""
    u, _, vt = np.linalg.svd(t[..., :3, :3])
    out = np.array(t, dtype=float)
    out[..., :3, :3] = u @ vt
    return out


def rotation_angle(t):
    return np.linalg.norm(rotation_log(t[..., :3, :3]), axis=-1)


@dataclass(frozen=True)
class StereoCamera:
    """Two rectified cameras side by side, `baseline` metres apart. A measurement is (u, v, right u)."""

    focal: float
    cx: float
    cy: float
    baseline: float

    def __post_init__(self):
        if not (self.focal > 0 and self.baseline > 0):
            raise ValueError("focal length and baseline must be positive")

    def project(self, points):
        """Camera-frame points (..., 3) to (u, v, right u). Points must be in front of the camera."""
        x, y, z = points[..., 0], points[..., 1], points[..., 2]
        u = self.focal * x / z + self.cx
        return np.stack([u, self.focal * y / z + self.cy, u - self.focal * self.baseline / z], -1)

    def back_project(self, measured):
        """(u, v, right u) to camera-frame points. The disparity must be positive."""
        z = self.focal * self.baseline / (measured[..., 0] - measured[..., 2])
        return np.stack([(measured[..., 0] - self.cx) * z / self.focal, (measured[..., 1] - self.cy) * z / self.focal, z], -1)

    def jacobian(self, points):
        """Derivative of project(), (..., 3, 3)."""
        x, y, z = points[..., 0], points[..., 1], points[..., 2]
        out = np.zeros(points.shape[:-1] + (3, 3))
        out[..., 0, 0] = out[..., 1, 1] = out[..., 2, 0] = self.focal / z
        out[..., 0, 2] = -self.focal * x / z ** 2
        out[..., 1, 2] = -self.focal * y / z ** 2
        out[..., 2, 2] = -self.focal * (x - self.baseline) / z ** 2
        return out
