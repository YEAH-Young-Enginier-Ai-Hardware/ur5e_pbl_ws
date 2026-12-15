"""Online pallet allocation for the compact 18-piece MuJoCo rehearsal."""
from .forward_pick import ForwardPick


# Centres in world coordinates. The two rows leave the open fingers room
# along Y. Keep broad bases available even if the small parts arrive first.
# No sticker assignments, instance names or feed order are used here.
SMALL = ((.610, .334), (.385, .334))
ROUND = ((.461, .341),)
SQUARE = ((.538, .338),)
WIDE = ((.600, .455), (.400, .455))
NARROW = ((.500, .467),)
FAMILY = {
    'H1': SMALL, 'C1': SMALL, 'C3': ROUND, 'C2': ROUND, 'H2': ROUND,
    'B4': SQUARE, 'B6': SQUARE, 'C4': WIDE, 'B3': WIDE, 'B5': WIDE,
    'H3': WIDE, 'B1': NARROW, 'B2': NARROW,
}
BASES = ('C4', 'C3', 'B4', 'H1', 'B1')


def centred(board, item, code, *, upper=False, min_layer=1, skip=()):
    """Find a supported position close to a column centre on the original grid."""
    choices = []
    for x, y in FAMILY[code]:
        # Permit the closest 5 mm grid point. Pallet.find still checks edges,
        # support, heavy/fragile rules, spacing, slenderness and finger reach.
        dx = item.along_other / 2 + board.MARGIN + board.CELL / 2
        dy = item.along_closing / 2 + board.MARGIN + board.CELL / 2
        spot = board.find(item.along_closing, item.along_other, item.height, item.label,
                          item.open_angle, item.tcp_above_bottom, item.shape,
                          region=(x-dx, x+dx, y-dy, y+dy), upper=upper,
                          min_layer=min_layer, skip=skip, skip_distance=.025)
        if spot is not None:
            choices.append(spot)
    if not choices:
        return None
    return min(choices, key=lambda p: (code not in BASES and p.layer == 1 and item.label != 'H',
                                       p.layer, -p.support, p.base))


class FeedPick(ForwardPick):
    """Keep the usual camera, grasp, motion validation and recovery paths."""

    def scan(self, settle=1., retry_for=5.):
        # A software-rendered frame may span a complete 2 s retry. Settle
        # longer than max_age so no exposure from the return move is used.
        return super().scan(max(3.6, settle), max(30., retry_for))

    def wait_for_servers(self):
        super().wait_for_servers()
        self.direct_n = False  # where_to already tests the actual column

    def spot(self, grasp, area, label=None, prefer='low', upper=False, min_layer=1, skip=()):
        if area == 'pallet':
            spot = centred(self.pallet, self.item(grasp, label), grasp.obj.code,
                           upper=upper, min_layer=min_layer, skip=skip)
            if spot is not None:
                return spot
        return super().spot(grasp, area, label, prefer, upper, min_layer, skip)

    def where_to(self, grasp, label):
        if label in ('N', 'F'):
            code = grasp.obj.code
            spot = centred(self.pallet, self.item(grasp, label), code)
            # Save a floor position for H. F waits until the ordinary parts
            # have been distributed, except when it can finish a pair.
            if spot is not None and (
                    (label == 'N' and (spot.layer > 1 or code in BASES))
                    or (label == 'F' and spot.layer > 1 and code in ('B6', 'C1'))):
                return 'pallet', None
        return super().where_to(grasp, label)

    def choose(self, objects):
        # Prioritise a visible heavy label and the larger support surfaces.
        # Leave a temporarily inaccessible part for the next wrist scan.
        def priority(obj):
            label = self.prelabel(obj)
            return (self.attempts(obj), label != 'H', label == 'F',
                    obj.code not in BASES, -obj.height)

        for obj in sorted((o for o in objects if o.accepted and not self.is_skipped(o)), key=priority):
            grasp, _ = self.plan_grasp(obj, objects)
            if grasp is None:
                continue
            label = self.prelabel(obj)
            if label is None or self.where_to(grasp, label)[0] is not None:
                return grasp
        return None
