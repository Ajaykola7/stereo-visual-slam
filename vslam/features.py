"""Corners, their descriptors, and matching between the left and right image."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

SCALE, LEVELS = 1.2, 8
_BITS = np.array([bin(i).count("1") for i in range(256)], np.uint8)


def hamming(a, b):
    """Number of differing bits between packed descriptors, over broadcast leading dimensions."""
    return _BITS[np.bitwise_xor(a, b)].sum(-1, dtype=np.int32)


@dataclass
class Frame:
    """The ORB corners of one stereo pair that could be measured in both images."""

    measured: np.ndarray          # (n, 3): left u, v, right u
    descriptors: np.ndarray       # (n, 32) bytes
    sigma: np.ndarray             # (n,) expected pixel error, larger for corners found at a coarser scale
    level: np.ndarray             # (n,)

    def __len__(self):
        return len(self.measured)


class Extractor:
    """ORB corners spread evenly over the image, with a subpixel stereo match for each."""

    def __init__(self, features=1500, max_disparity=160.0):
        self.features = features
        self.max_disparity = max_disparity
        self.orb = cv2.ORB_create(features * 3, SCALE, LEVELS, 31, 0, 2, cv2.ORB_HARRIS_SCORE, 31, 10)

    def _corners(self, image, keep):
        keypoints = self.orb.detect(image, None)
        if keep and len(keypoints) > keep:
            keypoints = spread(keypoints, image.shape, keep)
        keypoints, descriptors = self.orb.compute(image, keypoints)
        if not keypoints:
            return np.zeros((0, 2)), np.zeros(0, int), np.zeros((0, 32), np.uint8)
        return (np.array([k.pt for k in keypoints]), np.array([k.octave for k in keypoints]), descriptors)

    def __call__(self, left, right):
        if left.ndim != 2 or left.shape != right.shape or left.dtype != np.uint8:
            raise ValueError("expected two 8-bit grey images of the same size")
        points, level, descriptors = self._corners(left, self.features)
        other, other_level, other_descriptors = self._corners(right, 0)
        match = match_rows(points, level, descriptors, other, other_level, other_descriptors, self.max_disparity)
        found = np.flatnonzero(match >= 0)
        right_u, good = refine_disparity(left, right, points[found], other[match[found], 0], level[found])
        disparity = points[found, 0] - right_u
        good &= (disparity > 0.5) & (disparity < self.max_disparity)
        keep = found[good]
        return Frame(np.column_stack([points[keep], right_u[good]]), descriptors[keep], SCALE ** level[keep], level[keep])


def follow(before, after, points, guess, size=21, levels=3, tolerance=0.5):
    """Where corners of one image are in the next, by optical flow (Lucas-Kanade), and which can be trusted.

    Each corner is followed forwards and then back again; it must return to where it started.
    """
    if len(points) == 0:
        return np.zeros((0, 2)), np.zeros(0, bool)
    setup = dict(winSize=(size, size), maxLevel=levels, flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
                 criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    start = points.astype(np.float32).reshape(-1, 1, 2)
    there, ok, _ = cv2.calcOpticalFlowPyrLK(before, after, start, guess.astype(np.float32).reshape(-1, 1, 2).copy(), **setup)
    back, ok_back, _ = cv2.calcOpticalFlowPyrLK(after, before, there, start.copy(), **setup)
    there, back = there.reshape(-1, 2).astype(float), back.reshape(-1, 2)
    good = (ok.ravel() == 1) & (ok_back.ravel() == 1) & (np.abs(back - points).max(1) < tolerance)
    height, width = after.shape
    good &= (there > 5).all(1) & (there[:, 0] < width - 6) & (there[:, 1] < height - 6)
    return there, good


def spread(keypoints, shape, keep, cell=32):
    """Take the strongest corner of every image cell, then the second strongest, and so on."""
    points = np.array([k.pt for k in keypoints])
    response = np.array([k.response for k in keypoints])
    cells = (points[:, 1] // cell).astype(int) * (shape[1] // cell + 1) + (points[:, 0] // cell).astype(int)
    order = np.lexsort((-response, cells))
    start = np.r_[0, np.flatnonzero(np.diff(cells[order])) + 1]
    rank = np.arange(len(order)) - np.repeat(start, np.diff(np.r_[start, len(order)]))
    chosen = order[np.lexsort((-response[order], rank))[:keep]]
    return [keypoints[i] for i in np.sort(chosen)]


def match_rows(points, level, descriptors, other, other_level, other_descriptors, max_disparity, limit=60):
    """For each left corner, the best right corner on the same row. -1 where there is none."""
    best = np.full(len(points), -1)
    if len(points) == 0 or len(other) == 0:
        return best
    order = np.argsort(other[:, 1])
    rows = other[order, 1]
    reach = 2.0 * SCALE ** level
    low, high = np.searchsorted(rows, points[:, 1] - reach), np.searchsorted(rows, points[:, 1] + reach, side="right")
    count = high - low
    left_index = np.repeat(np.arange(len(points)), count)
    offset = np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count)
    right_index = order[np.repeat(low, count) + offset]
    disparity = points[left_index, 0] - other[right_index, 0]
    ok = (disparity > -1) & (disparity < max_disparity) & (np.abs(level[left_index] - other_level[right_index]) <= 1)
    left_index, right_index = left_index[ok], right_index[ok]
    distance = hamming(descriptors[left_index], other_descriptors[right_index])
    ok = distance <= limit
    left_index, right_index, distance = left_index[ok], right_index[ok], distance[ok]
    order = np.lexsort((distance, left_index))
    first = np.r_[True, np.diff(left_index[order]) > 0] if len(order) else np.zeros(0, bool)
    best[left_index[order][first]] = right_index[order][first]
    return best


def refine_disparity(left, right, points, right_u, level, half=5, slide=5):
    """Slide a patch along the row and fit a parabola through the best score, for subpixel disparity.

    Returns the refined right u and a mask of the matches with a clear minimum.
    """
    n = len(points)
    if n == 0:
        return np.zeros(0), np.zeros(0, bool)
    scale = SCALE ** level
    grid_y, grid_x = np.mgrid[-half:half + 1, -half:half + 1].astype(np.float32)
    flat_x, flat_y = grid_x.ravel(), grid_y.ravel()
    shifts = np.arange(-slide, slide + 1, dtype=np.float32)

    def sample(image, x, y):
        return cv2.remap(image, x.astype(np.float32), y.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)

    size = scale[:, None].astype(np.float32)
    x = points[:, :1] + flat_x * size
    y = points[:, 1:] + flat_y * size
    patch = sample(left, x, y)
    patch = patch - patch.mean(1, keepdims=True)
    cost = np.empty((n, len(shifts)), np.float32)
    for k, shift in enumerate(shifts):
        there = sample(right, right_u[:, None] + (flat_x + shift) * size, y)
        cost[:, k] = np.abs(there - there.mean(1, keepdims=True) - patch).mean(1)
    best = cost.argmin(1)
    good = (best > 0) & (best < len(shifts) - 1)
    k = np.clip(best, 1, len(shifts) - 2)
    row = np.arange(n)
    a, b, c = cost[row, k - 1], cost[row, k], cost[row, k + 1]
    bend = a - 2 * b + c
    good &= bend > 1e-6
    offset = np.where(good, 0.5 * (a - c) / np.where(bend > 1e-6, bend, 1.0), 0.0)
    return right_u + (shifts[k] + offset) * scale, good
