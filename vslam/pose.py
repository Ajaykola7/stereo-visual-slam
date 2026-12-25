"""Find the camera pose from points with known 3D positions.

First RANSAC, to survive wrong matches: guess the motion from three random
matches, many times over, and keep the guess most points agree with. Then
Gauss-Newton on the reprojection error, to make it accurate.
"""

from __future__ import annotations

import numpy as np

from .geometry import exp, hat, transform

MAHALANOBIS_LIMIT = 7.815          # chi-square, 3 degrees of freedom, 95 %


def rigid_fit(source, target):
    """Least-squares rigid motions taking source (..., n, 3) to target (Kabsch)."""
    a, b = source.mean(-2, keepdims=True), target.mean(-2, keepdims=True)
    u, _, vt = np.linalg.svd(np.swapaxes(source - a, -1, -2) @ (target - b))
    v, ut = np.swapaxes(vt, -1, -2), np.swapaxes(u, -1, -2)
    flip = np.zeros(u.shape)
    flip[..., 0, 0] = flip[..., 1, 1] = 1.0
    flip[..., 2, 2] = np.sign(np.linalg.det(v @ ut))
    out = np.zeros(u.shape[:-2] + (4, 4))
    out[..., :3, :3] = v @ flip @ ut
    out[..., :3, 3] = (b - (out[..., :3, :3] @ np.swapaxes(a, -1, -2)).swapaxes(-1, -2))[..., 0, :]
    out[..., 3, 3] = 1.0
    return out


def squared_error(camera, pose, points, measured, sigma):
    """Reprojection error in sigmas, squared; infinite for points behind the camera."""
    local = transform(pose[..., None, :, :], points)
    front = local[..., 2] > 0.1
    safe = np.where(front[..., None], local, 1.0)
    r = (camera.project(safe) - measured) / sigma[..., None]
    return np.where(front, (r ** 2).sum(-1), np.inf)


def ransac_pose(camera, points, measured, sigma, rng, iterations=200, limit=4 * MAHALANOBIS_LIMIT):
    """Camera pose (world to camera) and inlier mask, or None if there is no agreement."""
    n = len(points)
    if n < 4:
        return None
    seen = camera.back_project(measured)
    picks = rng.random((iterations, n)).argpartition(3, axis=1)[:, :3]
    guesses = rigid_fit(points[picks], seen[picks])
    agree = squared_error(camera, guesses, points[None], measured[None], sigma[None]) < limit
    counts = agree.sum(1)
    best = counts.argmax()
    return None if counts[best] < 4 else (guesses[best], agree[best])


def refine_pose(camera, pose, points, measured, sigma, iterations=15):
    """Gauss-Newton with a Geman-McClure kernel. Returns the pose, the inlier mask and the 6x6 information matrix."""
    weight = 1.0 / sigma ** 2
    information = np.eye(6)
    for _ in range(iterations):
        local = transform(pose, points)
        front = local[:, 2] > 0.1
        local = np.where(front[:, None], local, 1.0)
        residual = camera.project(local) - measured
        error = (residual ** 2).sum(1) * weight
        w = np.where(front, weight * (MAHALANOBIS_LIMIT / (MAHALANOBIS_LIMIT + error)) ** 2, 0.0)
        outer = camera.jacobian(local)
        j = np.concatenate([outer, -outer @ hat(local)], -1)          # left perturbation: exp(x) * pose
        jw = j * w[:, None, None]
        information = np.einsum("nki,nkj->ij", jw, j)
        step = np.linalg.solve(information + 1e-9 * np.eye(6), -np.einsum("nki,nk->i", jw, residual))
        pose = exp(step) @ pose
        if np.abs(step).max() < 1e-7:
            break
    return pose, squared_error(camera, pose, points, measured, sigma) < MAHALANOBIS_LIMIT, information
