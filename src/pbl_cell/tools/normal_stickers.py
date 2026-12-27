"""Cut the five N (normal goods) stickers out of saved inspection photos, for virtual_cell.py.

    python3 tools/normal_stickers.py ~/ur5e_pbl_ws/data/real

extract_labels.py did this for the photographed H and F sheets. No N sheet was photographed,
so these come from the fixed camera's own pictures of parts held in the gripper.
"""
import sys
from pathlib import Path

import cv2
import numpy as np

OUT = Path(__file__).resolve().parents[1]/'labels'
SIZE = 256
# name: photo, sticker box in it (x0, y0, x1, y1), quarter turns to upright, kraft paper on white
SOURCES = {
    'N1': ('inspect_H1_1797643551673396240.png', (678, 295, 820, 411), -1, False),    # GENERAL
    'N2': ('inspect_C4_1797615570829306152.png', (675, 275, 815, 383), 0, False),    # arrows
    'N3': ('inspect_C2_1798118649809218018.png', (662, 263, 818, 393), 2, False),    # PARCEL
    'N4': ('inspect_B3_1797614499819347656.png', (673, 173, 819, 297), 2, True),     # parcel, kraft paper
    'N5': ('inspect_B3_1798107394939145020.png', (678, 292, 810, 404), -1, False),    # box
}


def mask_of(crop, kraft):
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    if kraft:
        mask = hsv[..., 1] > 45
    else:
        mask = hsv[..., 2] > 75
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return max(contours, key=cv2.contourArea)


def quad(outline):
    """Straight sides through the middle of each edge: the corners are round and the view oblique."""
    points = outline[:, 0].astype(np.float32)
    box = cv2.boxPoints(cv2.minAreaRect(outline))
    lines = []
    for i in range(4):
        a, b = box[i], box[(i+1) % 4]
        along = (b-a)/np.linalg.norm(b-a)
        at = (points-a) @ along/np.linalg.norm(b-a)
        off = np.abs((points-a) @ [-along[1], along[0]])
        side = points[(at > .3) & (at < .7) & (off < .2*np.linalg.norm(b-a))]
        vx, vy, x, y = cv2.fitLine(side, cv2.DIST_HUBER, 0, .01, .01).ravel()
        lines.append(np.cross((x, y, 1), (x+vx, y+vy, 1)))
    corners = [np.cross(lines[i-1], lines[i]) for i in range(4)]
    return np.float32([c[:2]/c[2] for c in corners])


def cut(photo, box, turns, kraft):
    x0, y0, x1, y1 = box
    crop = photo[y0:y1, x0:x1].copy()
    outline = mask_of(crop, kraft)
    if not kraft:
        # The part was exposed darker than the H and F sheets. Print white is white there.
        white = np.percentile(crop[4:-4, 4:-4].reshape(-1, 3), 97, axis=0)
        crop = np.clip(crop*(242/white), 0, 255).astype(np.uint8)
    paper = np.zeros(crop.shape[:2], np.uint8)
    cv2.drawContours(paper, [outline], -1, 255, -1)
    crop[cv2.erode(paper, np.ones((3, 3), np.uint8)) == 0] = (236, 236, 236)
    target = np.float32([(0, SIZE), (0, 0), (SIZE, 0), (SIZE, SIZE)])
    image = cv2.warpPerspective(crop, cv2.getPerspectiveTransform(quad(outline), target), (SIZE, SIZE),
                                flags=cv2.INTER_CUBIC, borderValue=(236, 236, 236))
    return np.ascontiguousarray(np.rot90(image, turns))


def main():
    folder = Path(sys.argv[1]).expanduser()
    for name, (file, box, turns, kraft) in SOURCES.items():
        photo = cv2.imread(str(folder/file))
        if photo is None:
            raise SystemExit(f'{folder/file} not found')
        cv2.imwrite(str(OUT/f'{name}_photo.png'), cut(photo, box, turns, kraft))


if __name__ == '__main__':
    main()
