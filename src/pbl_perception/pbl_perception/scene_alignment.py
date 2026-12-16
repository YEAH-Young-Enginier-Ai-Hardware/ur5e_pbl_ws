"""Align the fixed view to stationary objects for visual comparison only."""
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

METHOD = 'object-centres-translation-preview-v1'


def estimate(reference, validation, front, stamps):
    """Use world coordinates of top centres in mm. Never change camera orientation."""
    (wrist, fixed), (check, other) = [np.asarray(pair, dtype=float) for pair in (reference, validation)]
    for a, b in ((wrist, fixed), (check, other)):
        if (a.shape != b.shape or a.ndim != 2 or a.shape[1] != 3 or len(a) < 3 or
                not np.isfinite([a, b]).all() or np.linalg.matrix_rank(a[:, :2]-a[:, :2].mean(0)) < 2):
            raise ValueError('need corresponding, spatially distributed top centres')
    if stamps[1] <= stamps[0]:
        raise ValueError('need a later validation capture')
    shift = (wrist-fixed).mean(axis=0)
    before = np.linalg.norm(check-other, axis=1)
    after = np.linalg.norm(check-other-shift, axis=1)
    if np.linalg.norm(shift) > 75 or not np.all(after < before):
        raise ValueError('inconsistent translation across validation objects')
    return dict(method=METHOD, frame='front_camera_color_optical_frame', parent='world',
                stamps_ns=stamps, original_xyz=front.translation.tolist(),
                preview_xyz=(front.translation+shift/1000).tolist(),
                quat_xyzw=Rotation.from_matrix(front.rotation).as_quat().tolist(),
                intrinsics=list(front.intrinsics), size=list(front.depth.shape[::-1]),
                shift_mm=shift.tolist(), fit_centers_mm=[wrist.tolist(), fixed.tolist()],
                check_centers_mm=[check.tolist(), other.tolist()],
                before_mm=before.tolist(), after_mm=after.tolist(),
                rms_mm=[float(np.sqrt(np.mean(d**2))) for d in (before, after)])


def preview(front, path):
    """Compare against the original nominal TF, never apply a second correction."""
    from dataclasses import replace
    data = json.loads(Path(path).read_text())
    if (data.get('method') != METHOD or data['parent'] != 'world' or
            data['frame'] != 'front_camera_color_optical_frame' or
            not np.allclose(front.translation, data['original_xyz'], atol=.0001) or
            not np.allclose(front.rotation, Rotation.from_quat(data['quat_xyzw']).as_matrix(), atol=.0001) or
            list(front.depth.shape[::-1]) != data['size'] or
            not np.allclose(front.intrinsics, data['intrinsics'], atol=.1)):
        raise ValueError('보정 당시와 카메라 설정 또는 TF가 다릅니다. 중복 적용을 중단했습니다.')
    return replace(front, translation=np.array(data['preview_xyz'])), data
