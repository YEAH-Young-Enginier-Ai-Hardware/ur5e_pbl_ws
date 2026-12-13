"""A single wrist exposure, no arm movement or ROS graph."""
import unittest

import numpy as np

from pbl_perception.segmentation import Params, detect_objects


def adjoining_boxes(height=.045, length=80, split=True):
    # About 1 mm/pixel. No visible table between the two top faces.
    depth = np.ones((140, 220))
    depth[40:85, 20:90] = .960  # B1
    depth[40:82, 90:90+length] = 1. - height
    return detect_objects(depth, (950., 950., 110., 70.), np.diag([1., -1., -1.]), (.5, 0., 1.),
                          Params(split_merged_tops=split))


class TestVerticalPerception(unittest.TestCase):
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
