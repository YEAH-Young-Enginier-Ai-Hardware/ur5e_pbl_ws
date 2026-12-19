"""Front sticker association with synthetic depths. No ROS graph or hardware."""
from collections import Counter
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest

from pbl_perception import side_box
from pbl_task import front_yolo as fy
from pbl_task.labels import Box, held_box


# Fixed-camera calibration and the RGB detection from inspect_B2_1797630267173532471.png.
K = (911.384, 0., 649.422, 0., 911.576, 374.122, 0., 0., 1.)
S = np.sqrt(.5)
R = np.array([[0., S, -S], [1., 0., 0.], [0., -S, -S]])
T = np.array([1.084, 0., .501])


def b2():
    item = side_box.part_of(NS(code='B2', shape=side_box.WIDTH))
    held = held_box(np.eye(3), (.840, 0., .300), item, 0.)
    box = dict(code='F', score=.9162, xyxy=[676.73, 137.80, 820.45, 237.03])
    # The upper edge hits the background. Intersect each inner ray with
    # the horizontal end of the 80 mm part, viewed at an oblique angle.
    depth = np.full((720, 1280), .45, np.float32)
    rows = np.arange(156, 230)[:, None]
    depth[156:230, 677:816] = (.340 - T[2]) / (R[2, 2] + R[2, 1] * (rows - K[5]) / K[4])
    return box, held, depth


def test_b2_loose_box_uses_interior_depth_across_one_face():
    box, held, depth = b2()
    depth[::5, ::2] = 0
    reasons = Counter()
    assert fy.held_detections([box], depth, K, R, T, held, reasons) == [box]
    assert box['drop'] == '' and box['recovered'] == 'occluded' and not reasons


@pytest.mark.parametrize('failure', ['confidence', 'sparse', 'tilted_away', 'back_face',
                                     'inner_edge', 'one_quadrant', 'background', 'size'])
def test_no_recovery_without_reliable_foreground_support(failure):
    box, held, depth = b2()
    if failure == 'confidence':
        box['score'] = .65
    elif failure == 'sparse':
        depth[160:215] = 0
        depth[187, 749] = .285
    elif failure == 'tilted_away':
        # The median is on the target, but a substantial fraction is behind it.
        depth[168:206, 730:755] = .44
    elif failure == 'back_face':
        held.centre[2] = .380
    elif failure == 'inner_edge':
        depth[156:163] = .45
    elif failure == 'one_quadrant':
        depth[160:188, 710:749] = 0
    elif failure == 'background':
        depth.fill(.38)
    elif failure == 'size':
        box['xyxy'] = [620., 138., 880., 237.]
    reasons = Counter()
    assert not fy.held_detections([box], depth, K, R, T, held, reasons)
    assert reasons == Counter({box['drop']: 1}) and 'recovered' not in box


def test_closer_view_allows_only_small_tangential_miss_with_real_overlap():
    depth = np.full((240, 400), .24, dtype=np.float32)
    k = (900., 0., 160., 0., 900., 120., 0., 0., 1.)
    held = Box((0., 0., .26), np.eye(3), (.0225, .040, .020))
    # 36 mm from centre, 1.5 mm past the nominal margin on the right.
    box = dict(code='F', score=.83, xyxy=[225, 65, 365, 175])
    assert fy.held_detections([box], depth, k, np.eye(3), np.zeros(3), held) == [box]
    assert box['recovered'] == 'outside'
    assert not fy.held_detections([box], depth, k, np.eye(3), np.zeros(3), held, occlusion=False)
    assert box['drop'] == 'outside' and 'recovered' not in box
    box['xyxy'] = [250, 65, 390, 175]
    assert not fy.held_detections([box], depth, k, np.eye(3), np.zeros(3), held)
    assert box['drop'] == 'outside'


def test_front_vote_reports_recovery_and_still_requires_five_single_frames(monkeypatch):
    box, held, depth = b2()
    yolo = fy.FrontYolo.__new__(fy.FrontYolo)
    yolo.node, yolo.publish = Mock(), Mock()
    yolo.node.tf.lookup_transform.return_value.transform.translation = NS(x=T[0], y=T[1], z=T[2])
    monkeypatch.setattr(fy, 'rotation_matrix', lambda _: R)
    monkeypatch.setattr(fy, 'colour_bgr', lambda colour: colour)
    monkeypatch.setattr(fy, 'depth_metres', lambda d: d)
    colour = NS(header=NS(frame_id='front'))
    frames = [(i, colour, depth, NS(k=K)) for i in range(10)]

    def read(detections):
        yolo.evidence = None
        yolo.detector = Mock()
        yolo.detector.detect.side_effect = detections
        return yolo._read('front', lambda stamp: held, '정면 YOLO · B2', frames, None)

    assert read([[dict(box)] for _ in frames]) == ('F', '')
    assert '표면 재확인 통과 가림 10' in yolo.report and '표 F 10' in yolo.report
    assert read([[dict(box)]] * 4 + [[]] * 6)[0] == '?'
    assert read([[dict(box), dict(box, code='N')] for _ in frames]) == ('?', '복수 후보만 검출')
    assert read([[dict(box, score=.6)] for _ in frames]) == ('?', '검출 후보 모두 필터 탈락')
    assert '탈락 가림 10' in yolo.report and yolo.associated_frames == 0
    assert read([[] for _ in frames]) == ('?', '물체 위 스티커 없음')
