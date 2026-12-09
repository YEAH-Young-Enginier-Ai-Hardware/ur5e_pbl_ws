"""Cut the label stickers out of the photos of the printed sticker sheets.

    python3 src/pbl_cell/tools/extract_labels.py docs/labels src/pbl_cell/labels

Each sheet has 5 rows (one design per row) x 5 columns (print variants of that
design). Output: <design>_<photo>_<column>.png, 256 x 256, e.g. H3_4636_2.png.
Designs: H1-H5 heavy, F1-F5 fragile (see docs/handover/HANDOVER.md, labels). N objects carry
no sticker. The crops are used as simulation textures and as seed images for
training a label detector.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

SHEETS = {'heavy_IMG_4634.jpg': 'H', 'fragile_IMG_4635.jpg': 'F', 'heavy_IMG_4636.jpg': 'H'}
SIZE = 256


def stickers(image):
    """Rotated rectangles of the stickers, grouped in rows (top to bottom, left to right)."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    # Paper is bright and grey; every design has colour or a dark frame.
    mask = ((hsv[..., 1] > 70) | (hsv[..., 2] < 100)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    found = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if 300 < w < 600 and 300 < h < 600 and .8 < w / h < 1.25:
            found.append((cv2.minAreaRect(contour), (x, y)))
    found.sort(key=lambda item: item[1][1])
    rows = []
    for item in found:
        if rows and abs(item[1][1] - rows[-1][0][1][1]) < 200:
            rows[-1].append(item)
        else:
            rows.append([item])
    return [[rect for rect, _ in sorted(row, key=lambda item: item[1][0])] for row in rows]


def crop(image, rect):
    (cx, cy), (w, h), angle = rect
    if angle > 45:  # the sheets are nearly axis aligned: keep the rotation within +-45 deg
        angle -= 90
    if angle < -45:
        angle += 90
    matrix = cv2.getRotationMatrix2D((cx, cy), angle, SIZE / max(w, h))
    matrix[0, 2] += SIZE / 2 - cx
    matrix[1, 2] += SIZE / 2 - cy
    return cv2.warpAffine(image, matrix, (SIZE, SIZE), flags=cv2.INTER_AREA, borderValue=(255, 255, 255))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('photos', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for name, kind in SHEETS.items():
        image = cv2.imread(str(args.photos / name))
        rows = stickers(image)
        if [len(row) for row in rows] != [5] * 5:
            raise SystemExit(f'{name}: expected 5 rows of 5 stickers, found {[len(r) for r in rows]}')
        photo = name.rsplit('_', 1)[-1].split('.')[0]
        for design, row in enumerate(rows, start=1):
            for column, rect in enumerate(row, start=1):
                cv2.imwrite(str(args.out / f'{kind}{design}_{photo}_{column}.png'), crop(image, rect))
        print(f'{name}: 25 stickers')


if __name__ == '__main__':
    main()
