import pathlib
import tempfile
import unittest

import cv2
import numpy as np

from vslam import bundle, posegraph
from vslam.features import Extractor, follow, hamming, match_rows, refine_disparity, spread
from vslam.geometry import (StereoCamera, adjoint, exp, hat, inverse, left_jacobian_inverse, log, orthonormalized, rotation_angle,
                            rotation_log, transform)
from vslam.kitti import Sequence, drift, position_error, read_camera, read_poses, write_poses
from vslam.places import PlaceIndex
from vslam.pose import ransac_pose, refine_pose, rigid_fit
from vslam.simulate import SMALL_CAMERA, SMALL_SIZE, Street, drive, relative_to_first
from vslam.slam import Options, Slam, mutual_matches

CAMERA = StereoCamera(700.0, 600.0, 180.0, 0.54)


def random_pose(rng, move=1.0, turn=0.3):
    return exp(np.concatenate([rng.uniform(-move, move, 3), rng.uniform(-turn, turn, 3)]))


def difference(a, b):
    d = inverse(a) @ b
    return float(np.linalg.norm(d[:3, 3]) + rotation_angle(d))


def scene(rng, n=200):
    """Points in front of a camera at the origin."""
    z = rng.uniform(5, 40, n)
    return np.column_stack([rng.uniform(-0.7, 0.7, n) * z, rng.uniform(-0.2, 0.2, n) * z, z])


class Geometry(unittest.TestCase):
    def test_exp_and_log_are_inverse(self):
        rng = np.random.default_rng(0)
        x = rng.uniform(-1, 1, (500, 6))
        x[:, 3:] *= rng.uniform(0, 3.1, (500, 1)) / np.linalg.norm(x[:, 3:], axis=1, keepdims=True)
        np.testing.assert_allclose(log(exp(x)), x, atol=1e-7)

    def test_tiny_and_half_turns(self):
        axis = np.array([0.6, 0.0, 0.8])
        for angle in (0.0, 1e-12, 1e-7, 1e-4, 1.001e-4, np.pi - 1e-6, np.pi):
            r = exp(np.r_[1, 2, 3, axis * angle])
            self.assertAlmostEqual(np.linalg.norm(rotation_log(r[:3, :3])), angle, places=7)
            self.assertLess(difference(exp(log(r)), r), 1e-6)

    def test_against_the_matrix_exponential(self):
        from scipy.linalg import expm

        for x in np.random.default_rng(1).uniform(-1.5, 1.5, (20, 6)):
            twist = np.zeros((4, 4))
            twist[:3, :3], twist[:3, 3] = hat(x[3:]), x[:3]
            np.testing.assert_allclose(exp(x), expm(twist), atol=1e-12)

    def test_inverse_transform_and_adjoint(self):
        rng = np.random.default_rng(2)
        t, x = random_pose(rng), rng.uniform(-0.5, 0.5, 6)
        np.testing.assert_allclose(t @ inverse(t), np.eye(4), atol=1e-12)
        p = rng.normal(size=(5, 3))
        np.testing.assert_allclose(transform(t, p), (t @ np.column_stack([p, np.ones(5)]).T).T[:, :3], atol=1e-12)
        np.testing.assert_allclose(t @ exp(x) @ inverse(t), exp(adjoint(t) @ x), atol=1e-12)

    def test_left_jacobian_inverse(self):
        for w in (np.zeros(3), np.array([1e-6, 0, 0]), np.array([0.5, -0.8, 0.3])):
            numeric = np.column_stack([(rotation_log(exp(np.r_[0, 0, 0, d])[:3, :3] @ exp(np.r_[0, 0, 0, w])[:3, :3])
                                        - rotation_log(exp(np.r_[0, 0, 0, -d])[:3, :3] @ exp(np.r_[0, 0, 0, w])[:3, :3])) / 2e-6
                                       for d in np.eye(3) * 1e-6])
            np.testing.assert_allclose(left_jacobian_inverse(w), numeric, atol=1e-6)

    def test_orthonormalized(self):
        t = orthonormalized(random_pose(np.random.default_rng(3)) + np.pad(np.full((3, 3), 1e-3), (0, 1)))
        np.testing.assert_allclose(t[:3, :3] @ t[:3, :3].T, np.eye(3), atol=1e-12)

    def test_camera(self):
        p = np.array([[1.0, 2.0, 10.0]])
        np.testing.assert_allclose(CAMERA.project(p), [[670.0, 320.0, 670.0 - 37.8]])
        np.testing.assert_allclose(CAMERA.back_project(CAMERA.project(p)), p)
        numeric = np.stack([(CAMERA.project(p + d) - CAMERA.project(p - d)) / 2e-5 for d in np.eye(3) * 1e-5], -1)
        np.testing.assert_allclose(CAMERA.jacobian(p), numeric, atol=1e-5)
        self.assertRaises(ValueError, StereoCamera, 700, 0, 0, 0)


class Pose(unittest.TestCase):
    def test_rigid_fit_never_returns_a_mirror_image(self):
        rng = np.random.default_rng(0)
        t = random_pose(rng, 5, 2)
        for n in (3, 10):
            p = rng.normal(size=(n, 3))
            np.testing.assert_allclose(rigid_fit(p, transform(t, p)), t, atol=1e-9)
        p = rng.normal(size=(10, 3))
        self.assertAlmostEqual(np.linalg.det(rigid_fit(p, p * [1, 1, -1])[:3, :3]), 1.0)

    def test_survives_wrong_matches(self):
        rng = np.random.default_rng(1)
        for outliers in (0.0, 0.3, 0.5):
            t, p = random_pose(rng), scene(rng)
            world = transform(inverse(t), p)
            seen = CAMERA.project(p) + rng.normal(0, 0.3, p.shape)
            wrong = rng.random(len(p)) < outliers
            seen[wrong] += rng.uniform(15, 60, (wrong.sum(), 3)) * rng.choice([-1, 1], (wrong.sum(), 3))
            sigma = np.full(len(p), 0.5)
            found = seen[:, 0] - seen[:, 2] > 0.5
            guess, agree = ransac_pose(CAMERA, world[found], seen[found], sigma[found], rng)
            pose, inlier, _ = refine_pose(CAMERA, guess, world[found][agree], seen[found][agree], sigma[found][agree])
            self.assertLess(difference(pose, t), 0.03)
            self.assertLess(wrong[found][agree][inlier].sum(), 3)

    def test_refinement_is_unbiased_and_its_uncertainty_is_right(self):
        rng = np.random.default_rng(2)
        p, sigma = scene(rng, 150), np.full(150, 0.5)
        errors, information = [], None
        for _ in range(300):
            pose, _, information = refine_pose(CAMERA, np.eye(4), p, CAMERA.project(p) + rng.normal(0, 0.5, p.shape), sigma)
            errors.append(log(pose))
        errors = np.array(errors)
        expected = np.sqrt(np.diag(np.linalg.inv(information)))
        self.assertLess(np.abs(errors.mean(0) / (expected / np.sqrt(300))).max(), 4.5)
        np.testing.assert_array_less(errors.std(0) / expected, 1.3)          # the robust kernel costs a little precision
        np.testing.assert_array_less(0.6, errors.std(0) / expected)

    def test_gives_up_when_nothing_agrees(self):
        self.assertIsNone(ransac_pose(CAMERA, np.zeros((3, 3)), np.ones((3, 3)), np.ones(3), np.random.default_rng(0)))


class Bundle(unittest.TestCase):
    def problem(self, seed=0, cameras=5, points=120, noise=0.0):
        rng = np.random.default_rng(seed)
        world = scene(rng, points)
        poses = np.stack([exp(np.r_[rng.uniform(-0.5, 0.5, 2), -0.8 * i, rng.uniform(-0.03, 0.03, 3)]) for i in range(cameras)])
        cam, pt = (a.ravel() for a in np.meshgrid(np.arange(cameras), np.arange(points), indexing="ij"))
        keep = rng.random(len(cam)) < 0.8
        cam, pt = cam[keep], pt[keep]
        local = transform(poses[cam], world[pt])
        front = local[:, 2] > 1
        cam, pt = cam[front], pt[front]
        measured = CAMERA.project(local[front]) + rng.normal(0, 1, (front.sum(), 3)) * noise
        return rng, world, poses, cam, pt, measured, np.full(len(cam), 0.5)

    def test_recovers_the_truth_from_exact_measurements(self):
        rng, world, poses, cam, pt, measured, sigma = self.problem()
        start = np.stack([poses[0]] + [random_pose(rng, 0.1, 0.01) @ p for p in poses[1:]])
        got, points, report = bundle.bundle_adjust(CAMERA, start, world + rng.normal(0, 0.1, world.shape), cam, pt, measured, sigma,
                                                   np.arange(5) < 1, 40, 1e-12)
        self.assertLess(max(difference(a, b) for a, b in zip(got, poses)), 1e-5)
        self.assertLess(np.abs(points - world).max(), 1e-4)
        self.assertLess(report["cost"], 1e-8 * report["first_cost"])
        np.testing.assert_array_equal(got[0], poses[0])

    def test_sparse_and_dense_routes_agree_with_a_plain_solver(self):
        """Compare one step of the Schur complement with solving for everything at once."""
        rng = np.random.default_rng(4)
        c, p = 3, 8
        s, q = (a.ravel() for a in np.meshgrid(np.arange(c), np.arange(p), indexing="ij"))
        jc, jp = rng.normal(size=(c * p, 3, 6)), rng.normal(size=(c * p, 3, 3))
        full = np.zeros((6 * c + 3 * p,) * 2)
        for i, j, a, b in zip(s, q, jc, jp):
            row = np.zeros((3, len(full)))
            row[:, 6 * i:6 * i + 6], row[:, 6 * c + 3 * j:6 * c + 3 * j + 3] = a, b
            full += row.T @ row
        full += np.eye(len(full)) * 0.1
        rhs = rng.normal(size=len(full))
        want = np.linalg.solve(full, rhs)
        u = np.stack([full[6 * i:6 * i + 6, 6 * i:6 * i + 6] for i in range(c)])
        v = np.linalg.inv(np.stack([full[6 * c + 3 * j:6 * c + 3 * j + 3, 6 * c + 3 * j:6 * c + 3 * j + 3] for j in range(p)]))
        cross = np.einsum("nki,nkj->nij", jc, jp)
        y = cross @ v[q]
        reduced = rhs[:6 * c].reshape(c, 6).copy()
        np.subtract.at(reduced, s, (y @ rhs[6 * c:].reshape(p, 3)[q][:, :, None])[:, :, 0])
        for size in (p, 60001):                                    # the larger size takes the sparse route
            got = bundle._solve_cameras(u, y, cross, reduced, s, q, c, size)
            np.testing.assert_allclose(got.ravel(), want[:6 * c], atol=1e-9)

    def test_ignores_wrong_measurements(self):
        rng, world, poses, cam, pt, measured, sigma = self.problem(1, noise=0.3)
        wrong = rng.random(len(cam)) < 0.05
        measured[wrong] += 25
        start = np.stack([poses[0]] + [random_pose(rng, 0.05, 0.003) @ p for p in poses[1:]])
        got, _, report = bundle.bundle_adjust(CAMERA, start, world, cam, pt, measured, sigma, np.arange(5) < 1, 30)
        self.assertLess(max(difference(a, b) for a, b in zip(got, poses)), 0.03)
        self.assertGreater(report["error"][wrong].min(), report["error"][~wrong].max() * 0.5)

    def test_needs_a_fixed_camera(self):
        _, world, poses, cam, pt, measured, sigma = self.problem()
        self.assertRaises(ValueError, bundle.bundle_adjust, CAMERA, poses, world, cam, pt, measured, sigma, np.zeros(5, bool))


class PoseGraph(unittest.TestCase):
    def test_right_jacobian_inverse(self):
        rng = np.random.default_rng(0)
        for x in np.vstack([rng.uniform(-1, 1, (10, 6)), rng.uniform(-1e-3, 1e-3, (3, 6)), np.zeros((1, 6)), [[1, 2, 3, 0.005, 0.005, 0]]]):
            numeric = np.column_stack([(log(exp(x) @ exp(d)) - log(exp(x) @ exp(-d))) / 2e-6 for d in np.eye(6) * 1e-6])
            np.testing.assert_allclose(posegraph.right_jacobian_inverse(x), numeric, atol=1e-6)

    def test_recovers_the_truth(self):
        rng = np.random.default_rng(1)
        truth = [np.eye(4)]
        for _ in range(30):
            truth.append(truth[-1] @ exp([1, 0, 0.1, 0, 0.2, 0]) @ random_pose(rng, 0.05, 0.02))
        truth = np.stack(truth)
        start, end = np.r_[np.arange(30), 0, 25], np.r_[np.arange(1, 31), 20, 3]          # one edge points backwards
        guess = np.concatenate([truth[:1], truth[1:] @ np.stack([random_pose(rng, 0.4, 0.2) for _ in range(30)])])
        got, cost = posegraph.optimize(guess, start, end, inverse(truth[start]) @ truth[end], np.tile([0.1, 0.01], (32, 1)), np.zeros(32, bool))
        self.assertLess(cost, 1e-9)
        self.assertLess(max(difference(a, b) for a, b in zip(got, truth)), 1e-5)

    def test_a_true_loop_is_used_and_a_false_one_is_not(self):
        step = exp([0, 0, 1, 0, 2 * np.pi / 60, 0])
        biased = step @ exp([0, 0, 0.01, 0, 0.001, 0])
        drifted = [np.eye(4)]
        for _ in range(60):
            drifted.append(drifted[-1] @ biased)
        drifted = np.stack(drifted)
        start, end = np.r_[np.arange(60), 0], np.r_[np.arange(1, 61), 60]
        sigma, robust = np.r_[np.tile([0.04, 0.004], (60, 1)), [[0.05, 0.002]]], np.arange(61) == 60
        edges = np.concatenate([np.tile(biased, (60, 1, 1)), np.eye(4)[None]])
        closed, _ = posegraph.optimize(drifted, start, end, edges, sigma, robust)
        self.assertGreater(np.linalg.norm(drifted[-1][:3, 3]), 0.4)
        self.assertLess(np.linalg.norm(closed[-1][:3, 3]), 0.05)
        start[-1], end[-1] = 10, 40                                  # opposite sides of the circle are not the same place
        fooled, _ = posegraph.optimize(drifted, start, end, edges, sigma, robust)
        self.assertLess(np.abs(fooled - drifted).max(), 0.1)


class Features(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(0)
        noise = cv2.GaussianBlur(rng.random((240, 500), np.float32), (0, 0), 1.5)
        cls.image = cv2.normalize(noise, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    def shifted(self, dx, dy=0.0):
        m = np.float32([[1, 0, dx], [0, 1, dy]])
        return cv2.warpAffine(self.image, m, (500, 240), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)

    def test_hamming(self):
        a, b = np.zeros((1, 32), np.uint8), np.zeros((1, 32), np.uint8)
        b[0, 0], b[0, 31] = 0b1011, 0xFF
        self.assertEqual(hamming(a, b)[0], 11)

    def test_stereo_depth_to_a_fraction_of_a_pixel(self):
        for true in (8.0, 12.3, 20.75):
            frame = Extractor(400, max_disparity=60)(self.image, self.shifted(-true))
            self.assertGreater(len(frame), 100)
            error = frame.measured[:, 0] - frame.measured[:, 2] - true
            self.assertLess(abs(np.median(error)), 0.1)
            self.assertGreater((np.abs(error) < 0.5).mean(), 0.9)

    def test_nothing_is_found_in_an_empty_image(self):
        blank = np.full((240, 500), 90, np.uint8)
        self.assertEqual(len(Extractor(400)(blank, blank)), 0)
        self.assertRaises(ValueError, Extractor(400), blank, blank[:100])

    def test_refine_rejects_a_patch_without_texture(self):
        blank = np.full((240, 500), 90, np.uint8)
        _, good = refine_disparity(blank, blank, np.array([[200.0, 100.0]]), np.array([190.0]), np.zeros(1))
        self.assertFalse(good[0])

    def test_matching_respects_rows_and_disparity(self):
        d = np.random.default_rng(1).integers(0, 256, (3, 32), np.uint8)
        left, level = np.array([[100.0, 50.0], [100.0, 90.0], [100.0, 130.0]]), np.zeros(3, int)
        right = np.array([[90.0, 50.5], [90.0, 97.0], [130.0, 130.0]])           # fine; wrong row; behind the camera
        np.testing.assert_array_equal(match_rows(left, level, d, right, level, d, 60), [0, -1, -1])

    def test_optical_flow(self):
        points = np.array([[x, y] for x in range(60, 440, 40) for y in range(40, 200, 40)], float)
        there, good = follow(self.image, self.shifted(5.4, -2.2), points, points + [5, -2], 11)
        self.assertGreater(good.mean(), 0.9)
        self.assertLess(np.abs(there[good] - points[good] - [5.4, -2.2]).max(), 0.15)
        _, good = follow(self.image, np.random.default_rng(2).integers(0, 255, self.image.shape, np.uint8), points, points, 11)
        self.assertLess(good.mean(), 0.1)

    def test_corners_are_spread_out(self):
        crowd = [cv2.KeyPoint(float(x), 10.0, 31, 0, 100 + x) for x in range(20)] + [cv2.KeyPoint(300.0, 200.0, 31, 0, 1)]
        kept = spread(crowd, (240, 500), 2)
        self.assertEqual(sorted(k.pt[0] for k in kept), [19.0, 300.0])

    def test_mutual_matches(self):
        rng = np.random.default_rng(3)
        a = rng.integers(0, 256, (50, 32), np.uint8)
        order = rng.permutation(50)
        np.testing.assert_array_equal(order[mutual_matches(a, a[order])], np.arange(50))
        self.assertTrue((mutual_matches(a, rng.integers(0, 256, (50, 32), np.uint8)) == -1).all())


class Places(unittest.TestCase):
    def test_finds_the_place_despite_changed_bits(self):
        rng = np.random.default_rng(0)
        index, places = PlaceIndex(), [rng.integers(0, 256, (300, 32), np.uint8) for _ in range(40)]
        for place in places:
            index.add(place)
        bits = np.unpackbits(places[17], axis=1)
        bits ^= (rng.random(bits.shape) < 0.08).astype(np.uint8)                 # 8 % of the bits flip
        seen = np.concatenate([np.packbits(bits, axis=1)[:150], rng.integers(0, 256, (150, 32), np.uint8)])
        scores = index.scores(seen)
        self.assertEqual(scores.argmax(), 17)
        self.assertGreater(scores[17], 5 * np.delete(scores, 17).max())


class Kitti(unittest.TestCase):
    def test_drift_by_hand(self):
        truth = np.tile(np.eye(4), (301, 1, 1))
        truth[:, 2, 3] = np.arange(301)
        longer = truth.copy()
        longer[:, 2, 3] *= 1.02
        self.assertEqual(drift(truth, truth), (0.0, 0.0, 30))                    # 20 stretches of 100 m, 10 of 200 m
        self.assertAlmostEqual(drift(truth, longer)[0], 2.0, delta=0.03)
        turning = truth @ exp(np.column_stack([np.zeros((301, 4)), np.radians(0.01) * np.arange(301), np.zeros(301)]))
        self.assertAlmostEqual(drift(truth, turning)[1], 1.0, delta=0.02)
        self.assertRaises(ValueError, drift, truth, truth[:5])

    def test_position_error_ignores_the_choice_of_frame(self):
        rng = np.random.default_rng(0)
        truth = np.stack([random_pose(rng, 20, 1) for _ in range(100)])
        moved = random_pose(rng, 50, 2) @ truth
        self.assertAlmostEqual(position_error(truth, moved), 0.0, places=9)

    def test_files(self):
        with tempfile.TemporaryDirectory() as name:
            folder = pathlib.Path(name)
            poses = np.stack([random_pose(np.random.default_rng(i), 30, 2) for i in range(5)])
            write_poses(folder / "p.txt", poses)
            np.testing.assert_allclose(read_poses(folder / "p.txt"), poses, atol=1e-7)
            (folder / "c.txt").write_text("P0: 700 0 600 0 0 700 180 0 0 0 1 0\nP1: 700 0 600 -378 0 700 180 0 0 0 1 0\n\n")
            self.assertEqual(read_camera(folder / "c.txt"), StereoCamera(700, 600, 180, 0.54))
            (folder / "bad.txt").write_text("P0: 1 2 3\n")
            self.assertRaises(ValueError, read_camera, folder / "bad.txt")
            self.assertRaises(ValueError, read_poses, self.save(folder / "q.txt", "1 2 3\n"))
            self.assertRaises(FileNotFoundError, Sequence, folder)
            for side in ("image_0", "image_1"):
                (folder / side).mkdir()
                cv2.imwrite(str(folder / side / "000000.png"), np.full((4, 6), 7, np.uint8))
            self.assertEqual(Sequence(folder)[0][1].shape, (4, 6))
            cv2.imwrite(str(folder / "image_0" / "000001.png"), np.zeros((4, 6), np.uint8))
            self.assertRaises(ValueError, Sequence, folder)

    @staticmethod
    def save(path, text):
        path.write_text(text)
        return path


class WholeSystem(unittest.TestCase):
    """A rendered drive once round a small block and a little further, where the truth is known exactly."""

    @classmethod
    def setUpClass(cls):
        side = 26.0
        cls.path = drive(side, laps=1.12, step=0.6, radius=5.0)
        cls.truth = relative_to_first(cls.path)
        street, rng = Street(3, side), np.random.default_rng(0)
        cls.frames = [street.pair(SMALL_CAMERA, pose, rng) for pose in cls.path]

    def run_slam(self, frames=None, **options):
        slam = Slam(SMALL_CAMERA, Options(**options))
        for left, right in frames or self.frames:
            slam.add(left, right)
        return slam

    def test_closes_the_loop_and_removes_the_drift(self):
        slam, open_loop = self.run_slam(loop_travel=40.0), self.run_slam(loops=False)
        self.assertEqual(slam.lost, 0)
        self.assertGreaterEqual(len(slam.loops), 1)
        starts = np.cumsum([0] + [sum(k == i for k, _ in slam.frames) for i in range(len(slam.keyframes))])     # first frame of each keyframe
        for loop in slam.loops:
            gap = inverse(self.truth[starts[loop.old]]) @ self.truth[starts[loop.new]]
            self.assertLess(np.linalg.norm(gap[:3, 3]), 8.0, "a loop joined two different places")
        self.assertLess(position_error(self.truth, slam.trajectory()), 0.12)
        self.assertLess(position_error(self.truth, slam.trajectory()), 0.7 * position_error(self.truth, open_loop.trajectory()))
        self.assertEqual(len(slam.trajectory()), len(self.frames))

    def distance_to_surfaces(self, slam):
        points = transform(self.path[0], slam.well_seen_points(4))
        street = Street(3, 26.0)
        outside = np.maximum(np.maximum(street.low - points[:, None], points[:, None] - street.high), 0)
        inside = np.minimum(points[:, None] - street.low, street.high - points[:, None]).min(2).max(1)
        to_building = np.maximum(np.linalg.norm(outside, axis=2).min(1), inside)
        self.assertGreater(len(points), 200)
        return np.minimum(to_building, np.abs(points[:, 1]))                  # or to the ground

    def test_map_points_lie_on_the_walls(self):
        slam = self.run_slam(self.frames[:40], loop_travel=15.0)
        self.assertEqual(slam.loops, [])                                      # nothing seen so far is a revisit
        self.assertLess(np.median(self.distance_to_surfaces(slam)), 0.1)

    def worst_projection(self, slam):
        """Median reprojection error (pixels) of the keyframe where it is largest."""
        worst = 0.0
        for key in slam.keyframes:
            seen = key.tracks.points >= 0
            error = SMALL_CAMERA.project(transform(key.pose, slam.position[key.tracks.points[seen]])) - key.tracks.measured[seen]
            worst = max(worst, np.median(np.abs(error)))
        return worst

    def test_the_final_adjustment_makes_map_and_trajectory_agree(self):
        slam = self.run_slam(loop_travel=40.0)
        self.assertGreater(max(loop.correction for loop in slam.loops), 0.1)
        old = np.concatenate([k.tracks.points for k in slam.keyframes[:6]])
        new = np.concatenate([k.tracks.points for k in slam.keyframes[-6:]])
        self.assertGreater(len(np.intersect1d(old[old >= 0], new[new >= 0])), 30)        # points are shared across the loop
        for key in slam.keyframes:
            ids = key.tracks.points[key.tracks.points >= 0]
            self.assertEqual(len(ids), len(np.unique(ids)))
        before, error = self.worst_projection(slam), position_error(self.truth, slam.trajectory())
        self.assertLess(before, 2.0)                              # the pose graph alone leaves the map slightly off
        slam.finish()
        self.assertLess(self.worst_projection(slam), 0.25)
        self.assertLess(position_error(self.truth, slam.trajectory()), 1.1 * error)     # the path itself moves within the noise

    def test_points_seen_once_stay_with_their_keyframe(self):
        slam = self.run_slam(self.frames[:40], loops=False)
        for key in slam.keyframes[:-1]:
            ids = key.tracks.points
            count = np.bincount(np.concatenate([k.tracks.points[k.tracks.points >= 0] for k in slam.keyframes]), minlength=len(slam.position))
            once = (ids >= 0) & (count[ids] == 1)
            error = SMALL_CAMERA.project(transform(key.pose, slam.position[ids[once]])) - key.tracks.measured[once]
            self.assertLess(np.quantile(np.abs(error), 0.5), 1e-6)

    def test_recovers_after_a_blackout(self):
        dark = [np.zeros(SMALL_SIZE, np.uint8)] * 2
        frames = self.frames[:12] + [dark] * 2 + self.frames[14:25]
        slam = self.run_slam(frames, loops=False)
        self.assertGreaterEqual(slam.lost, 1)
        self.assertLess(np.linalg.norm(slam.trajectory()[-1][:3, 3] - self.truth[24][:3, 3]), 0.5)

    def test_same_input_same_output(self):
        a, b = (self.run_slam(self.frames[:20]).trajectory() for _ in range(2))
        np.testing.assert_array_equal(a, b)


if __name__ == "__main__":
    unittest.main()
