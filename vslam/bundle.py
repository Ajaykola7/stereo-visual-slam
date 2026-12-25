"""Bundle adjustment: move cameras and points together until every measurement fits.

Each point touches only its own three unknowns, so the points can be eliminated
first (the Schur complement). What is left is a small system in the camera poses,
and the points follow from it one by one.
"""

from __future__ import annotations

import numpy as np
from scipy import sparse

from .geometry import exp, hat, transform
from .pose import MAHALANOBIS_LIMIT


def residuals(camera, poses, points, cam, pt, measured):
    local = transform(poses[cam], points[pt])
    front = local[:, 2] > 0.1
    local = np.where(front[:, None], local, 1.0)
    return camera.project(local) - measured, local, front


def robust_cost(error, front):
    return float(np.where(front, MAHALANOBIS_LIMIT * error / (MAHALANOBIS_LIMIT + error), MAHALANOBIS_LIMIT).sum())


def bundle_adjust(camera, poses, points, cam, pt, measured, sigma, fixed, iterations=10, tolerance=1e-4):
    """Levenberg-Marquardt with a Geman-McClure kernel.

    poses (c, 4, 4) world to camera; points (p, 3); observation k says that camera
    cam[k] saw point pt[k] at measured[k] with sigma[k] pixels of error. Cameras
    with fixed[c] set do not move. Returns new poses, new points and a report.
    """
    cam, pt = np.asarray(cam), np.asarray(pt)
    poses, points = np.array(poses, float), np.array(points, float)
    free = np.flatnonzero(~np.asarray(fixed))
    if len(free) == len(poses):
        raise ValueError("at least one camera must be fixed, or the whole map can float away")
    slot = np.full(len(poses), -1)
    slot[free] = np.arange(len(free))
    weight = 1.0 / np.asarray(sigma) ** 2
    c, p = len(free), len(points)

    r, local, front = residuals(camera, poses, points, cam, pt, measured)
    cost = first_cost = robust_cost((r ** 2).sum(1) * weight, front)
    damping, done = 1e-4, 0
    for done in range(1, iterations + 1):
        error = (r ** 2).sum(1) * weight
        w = np.where(front, weight * (MAHALANOBIS_LIMIT / (MAHALANOBIS_LIMIT + error)) ** 2, 0.0)
        outer = camera.jacobian(local)
        jp = outer @ poses[cam][:, :3, :3]
        jpw = jp * w[:, None, None]
        v = _sum_blocks(np.einsum("nki,nkj->nij", jpw, jp), pt, p)
        bp = _sum_blocks(-np.einsum("nki,nk->ni", jpw, r), pt, p)

        moving = slot[cam] >= 0
        s, q = slot[cam][moving], pt[moving]
        jc = np.concatenate([outer[moving], -outer[moving] @ hat(local[moving])], -1)
        jcw = jc * w[moving][:, None, None]
        u = _sum_blocks(np.einsum("nki,nkj->nij", jcw, jc), s, c)
        bc = _sum_blocks(-np.einsum("nki,nk->ni", jcw, r[moving]), s, c)
        cross = np.einsum("nki,nkj->nij", jcw, jp[moving])                     # one 6x3 block per observation

        improved = False
        for _ in range(6):
            vd = v + np.einsum("nii->ni", v)[:, :, None] * damping * np.eye(3) + 1e-9 * np.eye(3)
            v_inverse = np.linalg.inv(vd)
            y = cross @ v_inverse[q]
            ud = u + np.einsum("nii->ni", u)[:, :, None] * damping * np.eye(6) + 1e-9 * np.eye(6)
            step_c = _solve_cameras(ud, y, cross, bc - _sum_blocks((y @ bp[q][:, :, None])[:, :, 0], s, c), s, q, c, p)
            back = bp - _sum_blocks((np.swapaxes(cross, 1, 2) @ step_c[s][:, :, None])[:, :, 0], q, p)
            step_p = (v_inverse @ back[:, :, None])[:, :, 0]
            new_poses = poses.copy()
            new_poses[free] = exp(step_c) @ poses[free]
            new_points = points + step_p
            new_r, new_local, new_front = residuals(camera, new_poses, new_points, cam, pt, measured)
            new_cost = robust_cost((new_r ** 2).sum(1) * weight, new_front)
            if new_cost <= cost:
                improved = True
                break
            damping *= 10
        if not improved:
            break
        gain, cost = cost - new_cost, new_cost
        poses, points, r, local, front = new_poses, new_points, new_r, new_local, new_front
        damping = max(damping / 10, 1e-9)
        if gain < tolerance * cost:
            break
    error = np.where(front, (r ** 2).sum(1) * weight, np.inf)
    return poses, points, {"first_cost": first_cost, "cost": cost, "iterations": done, "error": error}


def _sum_blocks(blocks, index, size):
    """Add up blocks that belong to the same camera or point."""
    flat = blocks.reshape(len(blocks), -1)
    out = np.stack([np.bincount(index, flat[:, k], size) for k in range(flat.shape[1])], 1)
    return out.reshape((size,) + blocks.shape[1:])


def _solve_cameras(u, y, cross, rhs, s, q, c, p):
    """Solve the reduced camera system S x = rhs with S = U - Y W^T."""
    if c == 0:
        return np.zeros((0, 6))
    dense = np.zeros((6 * c, 6 * c))
    rows = np.arange(c)
    dense.reshape(c, 6, c, 6)[rows, :, rows, :] = u
    if c * p <= 60000:                                    # few cameras: plain arrays are fastest
        a, b = np.zeros((c, 6, p, 3)), np.zeros((c, 6, p, 3))
        a[s, :, q], b[s, :, q] = y, cross
        dense -= a.reshape(6 * c, 3 * p) @ b.reshape(6 * c, 3 * p).T
    else:
        row = (6 * s[:, None, None] + np.arange(6)[None, :, None] + np.zeros((1, 1, 3), int)).ravel()
        column = (3 * q[:, None, None] + np.arange(3)[None, None, :] + np.zeros((1, 6, 1), int)).ravel()
        a = sparse.csr_matrix((y.ravel(), (row, column)), (6 * c, 3 * p))
        b = sparse.csr_matrix((cross.ravel(), (row, column)), (6 * c, 3 * p))
        dense -= (a @ b.T).toarray()
    return np.linalg.solve(dense, rhs.ravel()).reshape(c, 6)
