"""The whole system: track every frame, build a map at keyframes, and correct drift when a place is seen again."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .bundle import bundle_adjust
from .features import Extractor, Frame, follow, hamming, refine_disparity
from .geometry import exp, inverse, log, orthonormalized, rotation_angle, transform
from .places import PlaceIndex
from .pose import MAHALANOBIS_LIMIT, ransac_pose, refine_pose, squared_error
from .posegraph import optimize


@dataclass
class Options:
    features: int = 1500
    window: int = 10                      # keyframes adjusted together
    bundle: bool = True
    loops: bool = True
    keyframe_ratio: float = 0.6           # new keyframe when fewer than this share of points are still tracked
    keyframe_distance: float = 4.0        # ... or after this many metres
    loop_travel: float = 50.0             # a revisit must be at least this much driving later (m)
    loop_inliers: int = 60
    loop_drift_floor: float = 2.0         # largest believable correction: this much (m) ...
    loop_drift_share: float = 0.05        # ... plus this share of the distance driven in between
    pixel_error: float = 0.8              # expected error of a tracked corner
    flow_window: int = 11                 # side of the patch that optical flow compares (pixels)
    keep_limit: float = 4.0               # follow a point until its squared error is this many times the inlier limit
    seed: int = 0


@dataclass
class Tracks:
    """Where map points were seen in one stereo pair."""

    points: np.ndarray                    # (n,) map point numbers, -1 once a measurement is found to be wrong
    measured: np.ndarray                  # (n, 3): left u, v, right u
    sigma: np.ndarray                     # (n,) expected error in pixels

    def __getitem__(self, keep):
        return Tracks(self.points[keep], self.measured[keep], self.sigma[keep])

    def __len__(self):
        return len(self.points)


EMPTY = Tracks(np.zeros(0, int), np.zeros((0, 3)), np.zeros(0))


@dataclass
class Keyframe:
    frame: Frame                          # all corners with descriptors, to recognise the place later
    pose: np.ndarray                      # world to camera
    tracks: Tracks
    driven: float


@dataclass
class Loop:
    old: int
    new: int
    inliers: int
    correction: float                     # how far the estimate was off (m)


@dataclass
class Slam:
    camera: object
    options: Options = field(default_factory=Options)

    def __post_init__(self):
        self.extract = Extractor(self.options.features)
        self.rng = np.random.default_rng(self.options.seed)
        self.keyframes: list[Keyframe] = []
        self.loops: list[Loop] = []
        self.edges: list = []             # start, end, pose, sigma, robust
        self.position = np.zeros((0, 3))
        self.descriptor = np.zeros((0, 32), np.uint8)
        self.places = PlaceIndex()
        self.frames: list = []            # (keyframe number, pose relative to it)
        self.velocity = np.eye(4)
        self.lost = 0
        self.driven = 0.0
        self.last_pose = np.eye(4)
        self.last_left = None
        self.tracks = EMPTY               # points seen in the last frame
        self.reference = 0                # how many were seen in the last keyframe

    # ---- one frame -----------------------------------------------------------

    def add(self, left, right):
        """Track one stereo pair. Returns the camera pose, world to camera."""
        if not self.keyframes:
            self._new_keyframe(left, right, np.eye(4), EMPTY)
            return self.last_pose
        pose, tracks = self._track(left, right)
        self.velocity = pose @ inverse(self.last_pose)
        self.driven += float(np.linalg.norm(inverse(pose)[:3, 3] - inverse(self.last_pose)[:3, 3]))
        self.last_pose, self.last_left, self.tracks = pose, left, tracks
        moved = pose @ inverse(self.keyframes[-1].pose)
        if (len(tracks) < self.options.keyframe_ratio * self.reference or rotation_angle(moved) > 0.15
                or np.linalg.norm(moved[:3, 3]) > self.options.keyframe_distance):
            self._new_keyframe(left, right, pose, tracks)
        else:
            self.frames.append((len(self.keyframes) - 1, moved))
        return self.last_pose

    def _track(self, left, right):
        predicted = self.velocity @ self.last_pose
        tracks = self._follow(left, right, predicted)
        if len(tracks) >= 30:
            where = self.position[tracks.points]
            pose, inlier, _ = refine_pose(self.camera, predicted, where, tracks.measured, tracks.sigma)
            if inlier.sum() >= 30:
                # Keep following points that are a little off: their depth may not have settled yet.
                error = squared_error(self.camera, pose, where, tracks.measured, tracks.sigma)
                return orthonormalized(pose), tracks[error < self.options.keep_limit * MAHALANOBIS_LIMIT]
        # Optical flow lost the thread. Match by appearance alone and start from scratch.
        frame, ids = self.extract(left, right), self._local_points()
        match = mutual_matches(frame.descriptors, self.descriptor[ids])
        found = np.flatnonzero(match >= 0)
        tracks = Tracks(ids[match[found]], frame.measured[found], frame.sigma[found])
        guess = ransac_pose(self.camera, self.position[tracks.points], tracks.measured, tracks.sigma, self.rng)
        if guess is None or guess[1].sum() < 15:
            self.lost += 1                                   # nothing to go on: coast at the last speed
            return orthonormalized(predicted), EMPTY
        pose, agree = guess
        tracks = tracks[agree]
        pose, inlier, _ = refine_pose(self.camera, pose, self.position[tracks.points], tracks.measured, tracks.sigma)
        return orthonormalized(pose), tracks[inlier]

    def _follow(self, left, right, predicted):
        """Follow the points seen in the last frame into this one, then find them in the right image."""
        old = self.tracks
        local = transform(predicted, self.position[old.points])
        near = local[:, 2] > 1.0
        old, local = old[near], local[near]
        if len(old) == 0:
            return EMPTY
        expected = self.camera.project(local)
        there, good = follow(self.last_left, left, old.measured[:, :2], expected[:, :2], self.options.flow_window)
        old, there, expected = old[good], there[good], expected[good]
        right_u, good = refine_disparity(left, right, there, there[:, 0] - (expected[:, 0] - expected[:, 2]), np.zeros(len(there)))
        good &= there[:, 0] - right_u > 0.5
        return Tracks(old.points, np.column_stack([there, right_u]), old.sigma)[good]

    def _local_points(self):
        ids = np.concatenate([k.tracks.points for k in self.keyframes[-self.options.window:]])
        return np.unique(ids[ids >= 0])

    def _project_and_match(self, frame, pose, ids, radius, limit=64):
        """For each corner, the map point that projects near it and looks like it."""
        match = np.full(len(frame), -1)
        local = transform(pose, self.position[ids])
        ids, local = ids[local[:, 2] > 0.5], local[local[:, 2] > 0.5]
        if len(ids) == 0 or len(frame) == 0:
            return match
        where = self.camera.project(local)
        reach = radius * frame.sigma
        order = np.argsort(where[:, 0])
        low = np.searchsorted(where[order, 0], frame.measured[:, 0] - reach)
        high = np.searchsorted(where[order, 0], frame.measured[:, 0] + reach)
        count = high - low
        corner = np.repeat(np.arange(len(frame)), count)
        point = order[np.repeat(low, count) + np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count)]
        near = (np.abs(where[point, 1:] - frame.measured[corner, 1:]) < reach[corner, None]).all(1)
        corner, point = corner[near], point[near]
        distance = hamming(frame.descriptors[corner], self.descriptor[ids[point]])
        order = np.argsort(distance, kind="stable")
        order = order[distance[order] < limit]
        corner, point = corner[order], point[order]
        best = np.zeros((2, len(order)), bool)                     # the corner's best point that is also the point's best corner
        best[0, np.unique(corner, return_index=True)[1]] = True
        best[1, np.unique(point, return_index=True)[1]] = True
        both = best.all(0)
        match[corner[both]] = ids[point[both]]
        return match

    # ---- keyframes -----------------------------------------------------------

    def _new_keyframe(self, left, right, pose, tracks):
        """Add corners where nothing is tracked, as old map points if they can be recognised and new ones if not."""
        frame = self.extract(left, right)
        taken = np.zeros((left.shape[0] // 8 + 1, left.shape[1] // 8 + 1), bool)
        cell = (tracks.measured[:, 1::-1] // 8).astype(int)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                taken[np.clip(cell[:, 0] + dy, 0, taken.shape[0] - 1), np.clip(cell[:, 1] + dx, 0, taken.shape[1] - 1)] = True
        free = np.flatnonzero(~taken[tuple((frame.measured[:, 1::-1] // 8).astype(int).T)])
        corners = Frame(frame.measured[free], frame.descriptors[free], frame.sigma[free], frame.level[free])
        points = np.full(len(corners), -1)
        if self.keyframes:
            unseen = np.setdiff1d(self._local_points(), tracks.points)
            points = self._project_and_match(corners, pose, unseen, 4.0)
        fresh = np.flatnonzero(points < 0)
        points[fresh] = len(self.position) + np.arange(len(fresh))
        self.position = np.concatenate([self.position, transform(inverse(pose), self.camera.back_project(corners.measured[fresh]))])
        self.descriptor = np.concatenate([self.descriptor, corners.descriptors[fresh]])
        self.descriptor[points] = corners.descriptors
        tracks = Tracks(np.concatenate([tracks.points, points]), np.concatenate([tracks.measured, corners.measured]),
                        np.concatenate([tracks.sigma, np.full(len(corners), self.options.pixel_error)]))
        self.keyframes.append(Keyframe(frame, pose, tracks, self.driven))
        number = len(self.keyframes) - 1
        self.frames.append((number, np.eye(4)))
        if self.options.bundle and number > 0:
            self._local_bundle()
        if number > 0:
            older = self.keyframes[number - 1]
            self.edges.append((number - 1, number, older.pose @ inverse(self.keyframes[number].pose), (0.03, 0.0007), False))
        self.places.add(frame.descriptors)
        if self.options.loops:
            self._close_loop(number)
        self.last_pose, self.last_left = self.keyframes[-1].pose, left
        self.tracks = tracks[tracks.points >= 0]
        self.reference = len(self.tracks)

    def observations(self, numbers):
        """All measurements made by these keyframes: which keyframe, which point, what and how sure."""
        tracks = [self.keyframes[n].tracks for n in numbers]
        tracks = [t[t.points >= 0] for t in tracks]
        return (np.repeat(np.arange(len(numbers)), [len(t) for t in tracks]), np.concatenate([t.points for t in tracks]),
                np.concatenate([t.measured for t in tracks]), np.concatenate([t.sigma for t in tracks]))

    def _local_bundle(self):
        last = len(self.keyframes)
        window = list(range(max(0, last - self.options.window), last))
        older = list(range(max(0, window[0] - self.options.window), window[0]))       # fixed: they hold the window in place
        self._bundle(older + window, len(older) if older else 1, 5)

    def _bundle(self, numbers, fixed_count, iterations):
        cam, ids, measured, sigma = self.observations(numbers)
        free = np.unique(ids[cam >= (fixed_count if fixed_count < len(numbers) else 0)])
        free = free[np.bincount(np.searchsorted(free, ids[np.isin(ids, free)]), minlength=len(free)) > 1]     # seen twice at least
        keep = np.isin(ids, free)
        cam, ids, measured, sigma = cam[keep], ids[keep], measured[keep], sigma[keep]
        if len(ids) == 0:
            return None
        fixed = np.arange(len(numbers)) < fixed_count
        poses, points, report = bundle_adjust(self.camera, np.stack([self.keyframes[n].pose for n in numbers]), self.position[free],
                                              cam, np.searchsorted(free, ids), measured, sigma, fixed, iterations)
        single = []
        for i, n in enumerate(numbers):
            if fixed[i]:
                continue
            key = self.keyframes[n]
            moved = inverse(poses[i]) @ key.pose                   # points seen only once ride along with their keyframe
            mine = np.setdiff1d(key.tracks.points[key.tracks.points >= 0], free)
            single.append((mine, transform(moved, self.position[mine])))
            key.pose = orthonormalized(poses[i])
        self.position[free] = points
        for mine, where in single:
            self.position[mine] = where
        bad = report["error"] > 2 * MAHALANOBIS_LIMIT
        for i, n in enumerate(numbers):
            gone = ids[bad & (cam == i)]
            if len(gone):
                t = self.keyframes[n].tracks
                t.points[np.isin(t.points, gone)] = -1
        return report

    # ---- loops ---------------------------------------------------------------

    def _close_loop(self, number):
        current = self.keyframes[number]
        old = [i for i, k in enumerate(self.keyframes[:number]) if current.driven - k.driven > self.options.loop_travel]
        if not old or (self.loops and number - self.loops[-1].new < 3):
            return
        scores = self.places.scores(current.frame.descriptors)[: len(old)]
        for candidate in np.argsort(-scores)[:3]:
            there = self.keyframes[candidate]
            match = mutual_matches(current.frame.descriptors, there.frame.descriptors)
            found = np.flatnonzero(match >= 0)
            if len(found) < self.options.loop_inliers:
                continue
            points = self.camera.back_project(there.frame.measured[match[found]])
            guess = ransac_pose(self.camera, points, current.frame.measured[found], current.frame.sigma[found], self.rng, 500)
            if guess is None or guess[1].sum() < self.options.loop_inliers // 2:
                continue
            # Points from a single stereo view are noisy far away, so give them that much slack.
            pose, agree = guess
            sigma = current.frame.sigma[found] * np.sqrt(2.0)
            pose, inlier, _ = refine_pose(self.camera, pose, points[agree], current.frame.measured[found][agree], sigma[agree])
            if inlier.sum() < self.options.loop_inliers:
                continue
            # Two places can look the same. Believe it only if drift could have put us this far off.
            shift = np.linalg.norm((inverse(there.pose) @ inverse(pose) - inverse(current.pose))[:3, 3])
            if shift > self.options.loop_drift_floor + self.options.loop_drift_share * (current.driven - there.driven):
                continue
            same = found[agree][inlier]
            self._merge_points(there, match[same], current, same)
            self._apply_loop(int(candidate), number, inverse(pose), int(inlier.sum()))
            return

    def _merge_points(self, there, old_corners, current, new_corners):
        """Corners matched across the loop are the same physical points: give them one entry in the map."""
        def nearest(key, corners):
            at = key.tracks.measured[:, :2]
            gap = np.abs(key.frame.measured[corners, None, :2] - at[None]).max(2)
            best = gap.argmin(1)
            return np.where(gap[np.arange(len(corners)), best] < 1.5, key.tracks.points[best], -1)

        if len(there.tracks) == 0 or len(current.tracks) == 0:
            return
        old, new = nearest(there, old_corners), nearest(current, new_corners)
        ok = (old >= 0) & (new >= 0) & (old != new)
        alias = np.arange(len(self.position))
        alias[new[ok]] = old[ok]
        for key in self.keyframes:
            points = key.tracks.points
            points[points >= 0] = alias[points[points >= 0]]
            seen, first = np.unique(points, return_index=True)
            again = np.ones(len(points), bool)
            again[first] = False
            points[again] = -1                                     # one sighting per point and keyframe

    def finish(self, iterations=15):
        """Adjust every keyframe and point of the whole drive together. Call once, after the last frame."""
        if len(self.keyframes) > 2:
            self._bundle(list(range(len(self.keyframes))), 1, iterations)

    def _apply_loop(self, old, new, measured, inliers):
        self.edges.append((old, new, measured, (0.05, 0.002), True))
        before = np.stack([k.pose for k in self.keyframes])
        start, end, relative, sigma, robust = zip(*self.edges)
        after, _ = optimize(inverse(before), start, end, np.stack(relative), sigma, robust)
        after = inverse(after)
        owner = np.full(len(self.position), -1)
        for i, k in reversed(list(enumerate(self.keyframes))):
            owner[k.tracks.points[k.tracks.points >= 0]] = i                     # the first keyframe that saw the point carries it along
        mine = owner >= 0
        move = inverse(after) @ before
        self.position[mine] = transform(move[owner[mine]], self.position[mine])
        correction = float(np.linalg.norm(inverse(after)[new, :3, 3] - inverse(before)[new, :3, 3]))
        for k, pose in zip(self.keyframes, after):
            k.pose = orthonormalized(pose)
        self.loops.append(Loop(old, new, inliers, correction))

    # ---- results -------------------------------------------------------------

    def trajectory(self):
        """Pose of every frame, camera to world. Frames follow their keyframe when it is corrected."""
        key = np.array([k for k, _ in self.frames])
        poses = np.stack([self.keyframes[k].pose for k in key])
        return inverse(np.stack([r for _, r in self.frames]) @ poses)

    def well_seen_points(self, views=3):
        """World positions of the map points that at least this many keyframes agree on."""
        seen = np.concatenate([k.tracks.points for k in self.keyframes])
        return self.position[np.bincount(seen[seen >= 0], minlength=len(self.position)) >= views]


def mutual_matches(a, b, limit=50, ratio=0.8):
    """Index into b for each row of a, or -1. Both must prefer each other, clearly."""
    import cv2

    out = np.full(len(a), -1)
    if len(a) < 2 or len(b) < 2:
        return out
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    back = np.full(len(b), -1)
    for m in matcher.match(b, a):
        back[m.queryIdx] = m.trainIdx
    for first, second in matcher.knnMatch(a, b, k=2):
        if first.distance < limit and first.distance < ratio * second.distance and back[first.trainIdx] == first.queryIdx:
            out[first.queryIdx] = first.trainIdx
    return out
