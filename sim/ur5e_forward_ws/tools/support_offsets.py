"""Local footprint sensitivity after release. This does not advance physics."""
import cv2
import numpy as np


def overlap_percent(bottom, supports, dx=0., dy=0.):
    shifted = bottom + np.array([dx, dy], np.float32)
    area = sum(cv2.intersectConvexConvex(shifted, face)[0] for face in supports)
    return round(100*min(1., area / cv2.contourArea(bottom)), 2)


def sensitivity(rows, faces):
    """Translate each bottom face in isolation, leaving its supports fixed.

    Values are percentages of the bottom footprint in contact with the
    original supporting top faces. This is not a disturbance or a drop test.
    """
    details = []
    for row in rows:
        if row['on'] in ('deck', '-'):
            continue
        key = row['name']
        bottom = faces[key][0]
        below = [faces[n][1] for n in row['on'].split('+')]
        baseline = overlap_percent(bottom, below)
        if abs(baseline-row['support_pct']) > .011:
            raise ValueError(f'inconsistent support overlap for {key}')
        variants = {direction: overlap_percent(bottom, below, dx, dy)
                    for direction, dx, dy in [('x_minus', -3, 0), ('x_plus', 3, 0),
                                              ('y_minus', 0, -3), ('y_plus', 0, 3)]}
        worst = min(variants, key=variants.get)
        details.append(dict(name=key, on=row['on'], observed_pct=baseline, **variants,
                            lowest_pct=variants[worst], direction=worst))
    return details
