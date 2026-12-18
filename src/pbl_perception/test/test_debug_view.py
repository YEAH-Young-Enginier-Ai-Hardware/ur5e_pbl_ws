"""Sticker YOLO overlay on /pbl/perception/debug_image. No ROS graph."""
import time
from types import SimpleNamespace as NS

import numpy as np
import pytest
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose

from pbl_perception import debug_view
from pbl_perception.object_node import ObjectEstimator


def message(code, drop=''):
    detection = Detection2D(id=drop)
    detection.bbox.center.position.x, detection.bbox.center.position.y = 700., 392.
    detection.bbox.size_x, detection.bbox.size_y = 172., 134.
    hypothesis = ObjectHypothesisWithPose()
    hypothesis.hypothesis.class_id, hypothesis.hypothesis.score = code, .91
    detection.results.append(hypothesis)
    return Detection2DArray(detections=[detection])


def test_recent_yolo_boxes_are_drawn_and_stale_ones_expire():
    node = ObjectEstimator.__new__(ObjectEstimator)
    node.yolo = dict(front=(time.monotonic(), message('F')), wrist=(time.monotonic()-5., message('N')))
    boxes = node.yolo_boxes('front')
    assert boxes == [('F', boxes[0][1], (614., 325., 786., 459.), '')]
    assert node.yolo_boxes('wrist') == []          # older than 3 s
    image = np.zeros((360, 640, 3), np.uint8)
    debug_view.draw_yolo(image, boxes, .5)
    assert tuple(image[int(325*.5), int(700*.5)]) == debug_view.YOLO_BGR['F']


def test_front_panel_shows_kept_and_dropped_yolo_boxes():
    colour = np.zeros((720, 1280, 3), np.uint8)
    kept = ('F', .91, (614., 325., 786., 459.), '')
    dropped = ('H', .80, (100., 400., 160., 460.), 'outside')
    panel = debug_view.front_panel(colour, [], (700., 392.), (640, 360), yolo=[kept, dropped])
    assert panel.shape == (360, 1280, 3)
    left = panel[:, :640]
    assert tuple(left[int(325*.5), int(700*.5)]) == debug_view.YOLO_BGR['F']
    edge = left[200, 60:70]   # thin anti-aliased grey edge, never a class colour
    assert (edge.max(axis=1) > 100).any() and (edge[:, 0] == edge[:, 2]).all()


def test_yolo_evidence_frames_form_one_extra_row():
    from sensor_msgs.msg import Image
    node = ObjectEstimator.__new__(ObjectEstimator)
    node.yolo_frames = dict(wrist=None, front=None)
    assert node.yolo_row((640, 360)) is None          # nothing until the first decision
    frame = np.full((540, 960, 3), 90, np.uint8)
    node.yolo_frames['wrist'] = (time.monotonic(), Image(height=540, width=960, encoding='bgr8', step=960*3,
                                                         data=frame.tobytes()))
    row = node.yolo_row((640, 360))
    assert row.shape == (360, 1280, 3)
    assert (row[180, 320] == 90).all()               # wrist evidence on the left
    assert (row[180, 960] == 40).all()               # front placeholder on the right


def test_missing_still_burst_keeps_the_multiview_sequence():
    from std_srvs.srv import Trigger
    from pbl_perception.object_node import StillBurstError
    node = ObjectEstimator.__new__(ObjectEstimator)
    node.get_logger = lambda: NS(warning=lambda *a: None)
    node.cad = NS(sequence=['start', 'left'])
    node.run = lambda **kw: (_ for _ in ()).throw(StillBurstError('need a fresh stationary wrist depth burst'))
    response = node.on_detect(None, Trigger.Response(), stage='tilt30')
    assert not response.success and 'stationary' in response.message
    assert node.cad.sequence == ['start', 'left']        # the caller may retry this stage
    node.run = lambda **kw: (_ for _ in ()).throw(ValueError('other'))
    node.on_detect(None, Trigger.Response(), stage='tilt30')
    assert node.cad.sequence == []


def test_debug_image_draws_the_supply_area_only_as_an_outline():
    # Camera 0.6 m above (0.655, 0), looking straight down, image +x along world -y.
    rotation = np.array([[0., -1., 0.], [-1., 0., 0.], [0., 0., -1.]])
    translation = np.array([.655, 0., .585])
    image = np.zeros((360, 640, 3), np.uint8)
    out = debug_view.camera_panel(image, [], (300., 300., 320., 180.), rotation, translation,
                                  table_z=-.015, supply=(.48, .83, -.25, .25))
    edge = debug_view.project([(.60, .25, -.015)], (300., 300., 320., 180.), rotation, translation)[0]
    u, v = int(round(edge[0])), int(round(edge[1]))
    def orange(img):   # anti-aliased: red and green high, blue low
        patch = img[v-2:v+3, u-2:u+3].astype(int)
        return ((patch[..., 2] > 120) & (patch[..., 1] > 80) & (patch[..., 0] < 40)).any()

    assert orange(out)
    plain = debug_view.camera_panel(image, [], (300., 300., 320., 180.), rotation, translation, table_z=-.015)
    assert not orange(plain)


def test_cad_box_hangs_from_the_measured_top_only_for_display():
    from pbl_perception.fragments import end_faces, footprint
    from pbl_perception.geometry import Estimate
    # B2 upright (45 mm) on a cloth 4 mm above the table at -15 mm: top at +34 mm.
    e = Estimate('box', (0,)*4, ok=True, code='B2', center=np.array([.62, -.15, .034]), height=.049)
    bottom, top = end_faces(e, from_top=True)
    assert max(top[:, 2].max(), bottom[:, 2].max()) == pytest.approx(34.)
    assert min(top[:, 2].min(), bottom[:, 2].min()) == pytest.approx(34.-45.)
    # The geometric checks keep standing the model on top minus measured height.
    bottom, top = end_faces(e)
    assert min(top[:, 2].min(), bottom[:, 2].min()) == pytest.approx(-15.)
    assert footprint(e)[1] == pytest.approx(-15.)


def test_side_lying_box_hangs_from_its_top_too():
    from pbl_perception.fragments import end_faces
    from pbl_perception.geometry import Estimate
    # B2 standing on its end: lateral pose, 80 mm tall, measured 82.8 mm.
    e = Estimate('box_side_length', (0,)*4, code='B2', center=np.array([.606, -.157, .0678]), height=.0828)
    e.cad = [NS(pose='box_side_length')]
    faces = np.vstack(end_faces(e, from_top=True))
    assert faces[:, 2].max() == pytest.approx(67.8) and faces[:, 2].min() == pytest.approx(67.8-80.)
