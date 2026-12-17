"""A single wrist exposure, no arm movement or ROS graph."""
import unittest
from collections import deque
from types import SimpleNamespace

import cv2
import numpy as np

from pbl_perception.catalog import CATALOG
from pbl_perception.debug_view import cv_panel
from pbl_perception.geometry import _extents, fuse
from pbl_perception.green_screen import _row_extremes, detect_green
from pbl_perception.object_node import ObjectEstimator
from pbl_perception.segmentation import Params, detect_objects
from pbl_perception.silhouette import back_project, outline, project, silhouette


def adjoining_boxes(height=.045, length=80, split=True):
    # About 1 mm/pixel. No visible table between the two top faces.
    depth = np.ones((140, 220))
    depth[40:85, 20:90] = .960  # B1
    depth[40:82, 90:90+length] = 1. - height
    return detect_objects(depth, (950., 950., 110., 70.), np.diag([1., -1., -1.]), (.5, 0., 1.),
                          Params(split_merged_tops=split))


class TestVerticalPerception(unittest.TestCase):
    def test_five_frame_median_ignores_missing_depth_and_needs_three_votes(self):
        frames = np.array([[5, 0, 0, 0], [4, 1, 0, -1], [3, 3, 4, np.nan],
                           [1, 4, 2, 7], [2, 9, 8, 2]], dtype=np.float32)[:, None, :]
        np.testing.assert_array_equal(fuse(frames), [[3, 3.5, 4, 0]])

    def test_trimmed_widths_equal_sorted_projections(self):
        points = np.random.default_rng(1).normal(size=(5000, 2))
        angles = np.radians(np.arange(180))
        rotated = np.sort(points @ np.stack([np.cos(angles), np.sin(angles)]), axis=0)
        widths, centres = _extents(points, angles, 2)
        np.testing.assert_allclose(widths, rotated[-3] - rotated[2], atol=1e-12)
        np.testing.assert_allclose(centres, (rotated[-3] + rotated[2]) / 2, atol=1e-12)

    def test_profile_change_discards_previous_frames_and_overlay(self):
        node = SimpleNamespace(frames=deque(maxlen=15), noise=False, last=None)

        def receive(w, h, focal):
            msg = SimpleNamespace(width=w, height=h, encoding='16UC1', step=2*w,
                                  header=SimpleNamespace(frame_id='camera_color_optical_frame'),
                                  is_bigendian=False, data=bytes(2*w*h))
            info = SimpleNamespace(width=w, height=h, k=[focal, 0., w/2, 0., focal, h/2, 0., 0., 1.])
            ObjectEstimator.on_frame(node, msg, info)

        receive(640, 360, 455.)
        receive(640, 360, 455.)
        self.assertEqual(len(node.frames), 2)
        for focal in (1365., 1366.):
            node.last = object()
            receive(1920, 1080, focal)
            self.assertIsNone(node.last)
            self.assertEqual(len(node.frames), 1)
            self.assertEqual(node.frames[0]['depth'].shape, (1080, 1920))

    def test_two_catalogue_tops_fit_the_same_image(self):
        self.assertFalse(any(e.ok for e in adjoining_boxes(split=False)))
        pair = sorted(adjoining_boxes(), key=lambda e: e.code)
        self.assertEqual([e.code for e in pair if e.ok], ['B1', 'B2'])
        np.testing.assert_allclose([e.center for e in pair],
                                   [[.444, .008, .040], [.520, .010, .045]], atol=.002)
        self.assertLessEqual(pair[0].roi[2], pair[1].roi[0])

    def test_no_guessed_split_without_a_depth_step(self):
        self.assertFalse(any(e.ok for e in adjoining_boxes(height=.040)))

    def test_one_good_fit_cannot_hide_an_unknown_neighbour(self):
        self.assertFalse(any(e.ok for e in adjoining_boxes(length=103)))


class TestGreenScreen(unittest.TestCase):
    camera = (455., 455., 320., 180.), np.diag([1., -1., -1.]), np.array([.5, 0., .65])

    def setUp(self):
        self.colour = np.full((360, 640, 3), (35, 130, 21), np.uint8)
        self.colour[:, :320] //= 4  # shadow on the green cloth
        self.depth = np.full((360, 640), .65, np.float32)
        self.depth[100:126, 160:480] = .633  # a raised fold across the shadow boundary

    def add_part(self, code, x, y, yaw=.47):
        poly = silhouette(code, x, y, yaw, 0., *self.camera)
        cv2.fillConvexPoly(self.colour, np.rint(poly).astype(np.int32), (200, 210, 215))
        c, s = np.cos(yaw), np.sin(yaw)
        xy = outline(code) @ np.array([[c, s], [-s, c]]) + (x, y)
        top = project(np.c_[xy, np.full(len(xy), CATALOG[code].height)], *self.camera)
        cv2.fillConvexPoly(self.depth, np.rint(top).astype(np.int32), .65 - CATALOG[code].height)
        u, v = np.rint(top.mean(axis=0)).astype(int)
        self.depth[v-40:v+45, u-38:u] = 0.  # missing depth on half the top

    def test_shadow_and_raised_fold_are_background(self):
        self.assertEqual(detect_green(self.depth, self.colour, *self.camera), [])

    def test_dark_green_reflection_on_high_hex_not_cloth(self):
        self.add_part('H3', .50, 0.)
        part = self.colour[..., 2] == 215
        self.colour[part] = (26, 49, 21)
        self.depth[part] = .65 - CATALOG['H3'].height
        estimates = detect_green(self.depth, self.colour, *self.camera)
        self.assertEqual([e.code for e in estimates if e.ok], ['H3'])
        self.depth[part] = 0.
        self.assertEqual(detect_green(self.depth, self.colour, *self.camera), [])

    def test_projected_row_extremes_preserve_widths_and_centres(self):
        v, u = np.nonzero(np.random.default_rng(12).random((57, 81)) > .15)
        c, s = np.cos(.31), np.sin(.31)
        rotation = np.array([[c, 0., s], [0., -1., 0.], [s, 0., -c]])
        points = back_project(np.c_[u + 300, v + 200], self.camera[0], rotation,
                              self.camera[2], .08)[:, :2]
        angles = np.radians(np.arange(180))
        for trim in (0, 2, 5):
            edges = _row_extremes(points, v, trim)
            np.testing.assert_allclose(_extents(edges, angles, trim),
                                       _extents(points, angles, trim), atol=1e-12)

    def test_two_cylinders_with_incomplete_depth(self):
        self.add_part('C1', .41, -.07)
        self.add_part('C3', .59, .065)
        estimates = sorted(detect_green(self.depth, self.colour, *self.camera), key=lambda e: e.code)
        self.assertEqual([e.code for e in estimates], ['C1', 'C3'])
        self.assertTrue(all(e.ok for e in estimates))
        np.testing.assert_allclose([e.center for e in estimates],
                                   [[.41, -.07, .08], [.59, .065, .11]], atol=.003)

    def test_other_shapes_are_measured_too(self):
        for code in CATALOG:
            with self.subTest(code=code):
                self.setUp()
                self.add_part(code, .59, .065)
                estimates = detect_green(self.depth, self.colour, *self.camera)
                self.assertEqual([e.code for e in estimates if e.ok], [code])

    def test_full_hd_outlines_with_lower_resolution_depth(self):
        self.camera = ((1365., 1365., 960., 540.), *self.camera[1:])
        for code in CATALOG:
            with self.subTest(code=code):
                self.setUp()
                self.colour = cv2.resize(self.colour, (1920, 1080), interpolation=cv2.INTER_NEAREST)
                self.depth = cv2.resize(self.depth, (1920, 1080), interpolation=cv2.INTER_NEAREST)
                self.add_part(code, .59, .065)
                native = cv2.resize(self.depth, (848, 480), interpolation=cv2.INTER_NEAREST)
                aligned = cv2.resize(native, (1920, 1080), interpolation=cv2.INTER_NEAREST)
                debug = {}
                estimates = detect_green(aligned, self.colour, *self.camera, debug=debug)
                self.assertEqual([e.code for e in estimates if e.ok], [code])
                np.testing.assert_allclose(estimates[0].center, [.59, .065, CATALOG[code].height], atol=.003)
                if code == 'C1':
                    self.assertEqual(cv_panel(debug, estimates, size=(640, 360)).shape, (360, 640, 3))

    def test_no_pick_from_colour_alone_or_very_sparse_depth(self):
        self.add_part('C3', .5, 0.)
        self.depth.fill(0.)
        self.assertFalse(any(e.ok for e in detect_green(self.depth, self.colour, *self.camera)))
        self.depth[180:190, 320:330] = .54
        estimates = detect_green(self.depth, self.colour, *self.camera)
        self.assertEqual(len(estimates), 1)
        self.assertFalse(estimates[0].ok)

    def test_wrong_resolution_or_missing_green_background(self):
        with self.assertRaisesRegex(ValueError, 'resolution'):
            detect_green(self.depth, self.colour[1:], *self.camera)
        with self.assertRaisesRegex(ValueError, 'green cloth'):
            detect_green(self.depth, np.zeros_like(self.colour), *self.camera)
