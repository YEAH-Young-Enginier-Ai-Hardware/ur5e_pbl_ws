"""Draw catalog.png, the dimension cards under the objects of the catalog layout.

    /home/taehyun/venvs/fr5_mujoco/bin/python src/pbl_cell/tools/catalog_cards.py

Reads the sizes from scene.py (BOX, ROUND, HEX) and writes src/pbl_cell/catalog.png.
The image covers the 1.04 x 0.83 m sheet of scene.build(None) at 2 px/mm; each
card is centred 75 mm below (-Y) its object's spot. Run it after changing a size.
"""
from pathlib import Path
import sys

from PIL import Image, ImageDraw, ImageFont

CELL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CELL))
import scene  # noqa: E402

SHEET_CENTRE, SHEET_HALF = (1.25, 0.), (.52, .415)   # scene.build: 'sheet' mesh at catalog_table
SCALE = 2000                                           # px per m
BELOW = .075                                           # card centre below the object (m)
BACKGROUND, TEXT = (67, 80, 82), (255, 255, 255)
FONT = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'


def caption(code):
    dims = [round(d * 1000) for d in scene.object_dimensions(code)]
    size = '×'.join(map(str, dims))
    return f'{code}   Ø{size}' if code[0] == 'C' else f'{code}   {size}'


def main():
    width, height = (round(2 * h * SCALE) for h in SHEET_HALF)
    image = Image.new('RGB', (width, height), BACKGROUND)
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype(FONT, 34)
    for code, (x, y) in zip(scene.CATALOG, scene.catalog_spots()):
        u = (x - SHEET_CENTRE[0] + SHEET_HALF[0]) * SCALE
        v = (SHEET_HALF[1] - (y - BELOW - SHEET_CENTRE[1])) * SCALE   # image row 0 is +Y
        draw.text((u, v), caption(code), font=font, fill=TEXT, anchor='mm')
    out = CELL / 'catalog.png'
    image.save(out)
    print('wrote', out)


if __name__ == '__main__':
    main()
