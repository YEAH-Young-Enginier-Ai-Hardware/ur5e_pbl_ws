"""MuJoCo-only stream configuration. Never imported by the robot task."""
from collections import Counter
import random

from .capacity_layout import check_limit


def supply(scene, seed, limit):
    """Keep the rehearsal order, then sample with replacement as in packing_stream_eval."""
    limit = check_limit(limit)
    first, rest = scene.feed_plan(seed, 'all')
    first = first[:limit]
    rest = rest[:limit-len(first)]
    counts = Counter(row[1] for row in first+rest)
    rng = random.Random(f'{seed}:extension')
    while len(first)+len(rest) < limit:
        code, label = rng.choice(scene.CATALOG), rng.choice('NHF')
        counts[code] += 1
        number = counts[code]
        rest.append((code if number == 1 else f'{code}_{number}', code, label))
    return first, rest


def configure(scene, seed, limit, rect):
    """Configure only this simulator process, before the scene XML is built."""
    first, rest = supply(scene, seed, limit)
    def plan(requested, feed_set='all'):
        if requested != seed or feed_set != 'all':
            raise ValueError('Inconsistent simulator feed request')
        return list(first), list(rest)
    scene.feed_plan = plan
    scene.PALLET = tuple(rect)
    if hasattr(scene, 'FEED_PARK') and len(rest) > 20:
        # The original waiting row was sized for 14 parts. At index 20
        # it reaches the edge of the 4 m floor. Keep the full row below
        # the worktables and out of view until each feed event.
        scene.FEED_PARK = (-1.75, -1.2, .125)
    return first, rest
