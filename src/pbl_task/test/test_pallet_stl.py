"""The panel uses the actual part mesh and never writes to the planner."""
import math

import numpy as np
import pytest

from pbl_perception import cad, side_box
from pbl_perception.catalog import CATALOG
from pbl_task.pallet_stl import mesh, render


def entry(code, pose='', *, rotate=False, base=.025, layer=1):
    part = side_box.posed(code, pose) if pose else CATALOG[code]
    a, b = part.length/2, part.width/2
    if rotate:
        a, b = b, a
    x, y = .34, .40
    return dict(name=code+'#1', label='N', stl_pose=pose or part.shape, height=part.height,
                placement=dict(x=x, y=y, base=base, layer=layer, box=[x-a, y-b, x+a, y+b]))


@pytest.mark.parametrize('code,pose', [
    *((code, '') for code in CATALOG),
    ('B2', side_box.LENGTH), ('B2', side_box.WIDTH), ('H1', side_box.HEX_SIDE), ('H3', side_box.HEX_SIDE)])
@pytest.mark.parametrize('rotate', [False, True])
def test_pallet_stl_uses_release_box_and_support_z(code, pose, rotate):
    item = entry(code, pose, rotate=rotate, base=.07, layer=2)
    original = cad.model(code)[1].copy()
    vertices = mesh(item).reshape(-1, 3)
    x0, y0, x1, y1 = item['placement']['box']
    assert vertices.min(axis=0) == pytest.approx(np.array([x0, y0, .07])*1000, abs=.1)
    assert vertices.max(axis=0) == pytest.approx(np.array([x1, y1, .07+item['height']])*1000, abs=.1)
    del item['stl_pose']
    np.testing.assert_allclose(mesh(item).reshape(-1, 3), vertices)
    np.testing.assert_array_equal(cad.model(code)[1], original)


def test_top_view_hides_buffer_and_occluded_lower_label():
    lower = entry('C4')
    upper = entry('B2', side_box.LENGTH, base=.07, layer=2)
    buffered = dict(entry('H1'), area='F')
    args = ((.19, .49, .3, .5), .025, [lower, upper, buffered])
    image, tags = render(*args, upper, 420, 210, 0., math.pi/2)
    assert image.size == (420, 210)
    assert [item for item, _ in tags] == [upper]
    r, g, b = image.getpixel((210, 105))
    assert r > g > b
    committed, _ = render(*args, None, 420, 210, 0., math.pi/2)
    r, g, b = committed.getpixel((210, 105))
    assert b > g > r


@pytest.mark.parametrize('area,sticker', [('N', 'H'), ('N', 'F'), ('F', 'N'), ('F', None)])
def test_buffer_render_uses_sticker_not_region_or_shape(area, sticker):
    from pbl_task.pallet_stl import LABELS, label_key
    from PIL import ImageColor

    obj = dict(entry('H1'), area=area, label=sticker)
    other = dict(entry('C4'), area='F' if area == 'N' else 'N')
    image, tags = render((.19, .49, .3, .5), .025, [entry('B1'), other, obj], None,
                         420, 210, 0., math.pi/2, area=area)
    assert [item for item, _ in tags] == [obj]
    assert label_key(sticker) == (sticker or '?')
    assert image.getpixel((210, 105)) == pytest.approx(
        ImageColor.getrgb(LABELS[sticker or '?'][1]), abs=6)
