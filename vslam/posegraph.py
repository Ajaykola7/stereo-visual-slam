"""Pose graph: spread the correction from loop closures over the whole trajectory."""

from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

from .geometry import adjoint, exp, hat, inverse, left_jacobian_inverse, log


def right_jacobian_inverse(x):
    """How log(T exp(d)) changes with d, at x = log(T)."""
    v, w = -x[..., :3], -x[..., 3:]                       # the right Jacobian at x is the left one at -x
    out = np.zeros(x.shape[:-1] + (6, 6))
    j = left_jacobian_inverse(w)
    out[..., :3, :3] = out[..., 3:, 3:] = j
    out[..., :3, 3:] = -j @ _translation_part(v, w) @ j
    return out


def _translation_part(v, w):
    """The upper right block of the SE(3) left Jacobian (Barfoot, State Estimation for Robotics, 7.86)."""
    p, q = hat(v), hat(w)
    angle = np.linalg.norm(w, axis=-1)[..., None, None]
    small = angle < 1e-2
    a = np.where(small, 1.0, angle)
    c1 = np.where(small, 1 / 6 - angle ** 2 / 120, (a - np.sin(a)) / a ** 3)
    c2 = np.where(small, 1 / 24 - angle ** 2 / 720, (a ** 2 + 2 * np.cos(a) - 2) / (2 * a ** 4))
    c3 = np.where(small, 1 / 120 - angle ** 2 / 2520, (2 * a - 3 * np.sin(a) + a * np.cos(a)) / (2 * a ** 5))
    qp, pq, qpq = q @ p, p @ q, q @ p @ q
    return 0.5 * p + c1 * (qp + pq + qpq) + c2 * (q @ qp + pq @ q - 3 * qpq) + c3 * (qpq @ q + q @ qpq)


def optimize(poses, start, end, measured, sigma, robust, iterations=30, limit=9.0):
    """Poses are camera to world; measured[k] is the pose of end[k] seen from start[k].

    sigma is (k, 2): expected error in metres and radians. Edges marked robust
    (loop closures) lose their pull when they disagree with everything else. The
    kernel starts wide and is narrowed in steps, so a correct loop is not ignored
    just because a lot of drift has built up. The first pose stays put.
    """
    poses = np.array(poses, float)
    start, end, robust = np.asarray(start), np.asarray(end), np.asarray(robust, bool)
    weight = np.repeat(1.0 / np.asarray(sigma, float) ** 2, 3, axis=1)
    back = inverse(np.asarray(measured))

    def errors(at):
        r = log(back @ inverse(at[start]) @ at[end])
        return r, (r ** 2 * weight).sum(1)

    def cost_of(square, width):
        return float(np.where(robust, width * square / (width + square), square).sum())

    r, square = errors(poses)
    width = max(limit, 2 * square[robust].max()) if robust.any() else limit
    n = len(poses)
    while True:
        cost, damping = cost_of(square, width), 1e-6
        for _ in range(iterations):
            trust = np.where(robust, (width / (width + square)) ** 2, 1.0)
            jb = right_jacobian_inverse(r)
            ja = -jb @ adjoint(inverse(poses[end]) @ poses[start])
            w = weight * trust[:, None]
            rows, columns, values = [], [], []
            gradient = np.zeros((n, 6))
            for i, ji in ((start, ja), (end, jb)):
                np.add.at(gradient, i, -np.einsum("nki,nk->ni", ji, w * r))
                for j, jj in ((start, ja), (end, jb)):
                    block = np.einsum("nki,nk,nkj->nij", ji, w, jj)
                    rows.append((6 * i[:, None, None] + np.arange(6)[None, :, None] + np.zeros((1, 1, 6), int)).ravel())
                    columns.append((6 * j[:, None, None] + np.arange(6)[None, None, :] + np.zeros((1, 6, 1), int)).ravel())
                    values.append(block.ravel())
            h = sparse.csc_matrix((np.concatenate(values), (np.concatenate(rows), np.concatenate(columns))), (6 * n, 6 * n))
            improved = False
            for _ in range(8):
                solver = splu((h + sparse.diags(h.diagonal() * damping + 1e-9)).tocsc()[6:, 6:])
                step = np.concatenate([np.zeros((1, 6)), solver.solve(gradient[1:].ravel()).reshape(-1, 6)])
                candidate = poses @ exp(step)
                new_r, new_square = errors(candidate)
                if cost_of(new_square, width) <= cost:
                    improved = True
                    break
                damping *= 10
            if not improved:
                break
            gain = cost - cost_of(new_square, width)
            poses, r, square, cost, damping = candidate, new_r, new_square, cost - gain, max(damping / 10, 1e-12)
            if gain <= 1e-9 * (cost + 1e-12):
                break
        if width <= limit:
            return poses, cost
        width = max(limit, width / 4)
