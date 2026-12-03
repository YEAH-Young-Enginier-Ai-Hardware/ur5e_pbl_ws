"""Stand-in for YOLO in simulation: 2D boxes from MuJoCo segmentation.

Classes follow the planned YOLO model: object shapes ``box``, ``cylinder`` and
``hex``, plus label stickers ``label_N``, ``label_H`` and ``label_F``. Boxes
cover only the pixels that are actually visible, like a real detector.
"""
import mujoco
import numpy as np

SHAPES = {'B': 'box', 'C': 'cylinder', 'H': 'hex'}
# A sticker seen this many pixels or more is readable (score 1). Fewer pixels,
# e.g. a strip beside a gripper pad, score lower: a detector would see that
# there is a sticker but not which one.
READABLE_PX = 300
# A sticker pixel lies on its object's surface: within this of the object's
# centre along the camera axis (largest half-diagonal, B6/C3, is 75 mm).
STICKER_DEPTH_TOLERANCE = .09


class SegmentationDetector:
    def __init__(self, model):
        bodies = {int(model.jnt_bodyid[j]) for j in range(model.njnt)
                  if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE}
        self.names = []      # one entry per object, then one per sticker
        self.classes = []
        lookup = np.full(model.ngeom + 1, -1, dtype=np.int32)
        objects = {}
        for body in sorted(bodies):
            name = model.body(body).name
            objects[body] = len(self.names)
            self.names.append(name)
            self.classes.append(SHAPES[name[0]])
        for geom in range(model.ngeom):
            body = int(model.geom_bodyid[geom])
            if body not in objects:
                continue
            lookup[geom] = objects[body]
        self.object_lookup = lookup
        sticker_lookup = np.full(model.ngeom + 1, -1, dtype=np.int32)
        for geom in range(model.ngeom):
            name = model.geom(geom).name
            if name.endswith('_sticker') and model.geom_matid[geom] >= 0:
                sticker_lookup[geom] = len(self.names)
                self.names.append(name)
                # Material N/H/F, or a real design such as F2_4635_3: the class is its letter.
                self.classes.append('label_' + model.material(int(model.geom_matid[geom])).name[0])
        self.sticker_lookup = sticker_lookup

    def detect(self, segmentation, rng=None, jitter_px=0, min_pixels=30, depth=None, geom_depth=None):
        """Return dicts with class_id, score, box=(x_min, y_min, x_max, y_max), source.

        Box corners are pixel edges, so a single pixel u spans [u - 0.5, u + 0.5].
        depth (m, per pixel) and geom_depth (m, each geom's centre along the
        camera axis): drop sticker pixels that the depth image puts somewhere
        else. MuJoCo's segmentation shows stickers far behind through the edges
        of the AG95 pads, where colour and depth show the pad (2026-12-01);
        without this the held object took them as its own ('?').
        """
        ids = segmentation[..., 0]
        # int(): comparing the array with the pybind enum itself took ~0.8 s per 1280x720 frame.
        geom = (segmentation[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)) & (ids >= 0)
        index = np.where(geom, ids, -1)
        if depth is not None and geom_depth is not None:
            sticker = geom & (self.sticker_lookup[np.maximum(index, 0)] >= 0)
            expected = np.asarray(geom_depth)[np.maximum(index, 0)]
            index = np.where(sticker & (np.abs(depth - expected) > STICKER_DEPTH_TOLERANCE), -1, index)
        height, width = ids.shape
        detections = []
        for lookup in (self.object_lookup, self.sticker_lookup):
            owner = lookup[index]
            valid = owner >= 0
            if not valid.any():
                continue
            v, u = np.nonzero(valid)
            owners = owner[valid]
            for item in np.unique(owners):
                mask = owners == item
                if mask.sum() < min_pixels and lookup is self.object_lookup:
                    continue
                if mask.sum() < 4:
                    continue
                box = np.array([u[mask].min() - .5, v[mask].min() - .5,
                                u[mask].max() + .5, v[mask].max() + .5])
                if jitter_px and rng is not None:
                    box += rng.integers(-jitter_px, jitter_px + 1, size=4)
                box = np.clip(box, -.5, [width - .5, height - .5] * 2)
                score = 1.0 if lookup is self.object_lookup else min(1., mask.sum() / READABLE_PX)
                detections.append(dict(class_id=self.classes[item], score=float(score),
                                       box=tuple(float(b) for b in box),
                                       source=self.names[item]))
        return detections
