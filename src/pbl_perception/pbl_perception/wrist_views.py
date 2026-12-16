"""Calibrated optical centres and common field of view in world metres."""

DETAIL = (.610, .024, .425)
SIDE_POSITIONS = {'wrist_left35_425': (.490, .324, .425),
                  'wrist_right35_425': (.490, -.276, .425)}
CAPTURE_POSITIONS = {'start': DETAIL, 'finish': DETAIL,
                     'left': SIDE_POSITIONS['wrist_left35_425'],
                     'right': SIDE_POSITIONS['wrist_right35_425']}
POSITION_TOLERANCE = .005
DETAIL_MIN = (.500, -.170)
DETAIL_MAX = (.720, .215)
