"""Separate intended grasps and support contacts from unexpected MuJoCo contacts."""
from collections import Counter, defaultdict
import re


FINGER = re.compile(r'ag95_(?:left|right)_finger(?:_pad)?')


def grasp_window(start, end, moves):
    """Bind a confirmed grasp to its own close/open commands in MuJoCo ticks."""
    if moves is None:
        # Older recordings lack jaw commands and used a fixed 0.5 s allowance.
        return start-50, end+50
    for close, opening in zip(moves, moves[1:]):
        if (close[3] > close[2] and opening[3] < opening[2]
                and close[0] <= start < opening[0] <= end):
            return close[0], max(end, opening[1])
    raise ValueError(f'No matching jaw commands for grasp at ticks {start}–{end}')


def grasp_intervals(events, moves):
    """One-based closed intervals and the recorded release within each."""
    held = None
    for i, event, name in events:
        if event.startswith('attached '):
            if held is not None:
                raise ValueError('Overlapping attachment intervals')
            held = (name, i+1)
        elif event.startswith('released '):
            if not held or held[0] != name:
                raise ValueError('Unmatched release')
            a, b = grasp_window(held[1], i+1, moves)
            yield a, b, name, i+1
            held = None
    if held:
        raise ValueError('Incomplete attachment interval')


def classify(record, samples, events, parts, placements):
    """Use the recorded attachment events and actual supports, never planned positions."""
    if record['samples'] != samples:
        raise ValueError('Contact and arm sample counts differ')
    windows = defaultdict(list)
    for start, end, name, _ in grasp_intervals(events, record.get('jaw_moves')):
        if name not in parts:
            raise ValueError('Unknown grasped part')
        windows[name].append((start, end))
    supports = {frozenset((row['name'], other)) for row in placements
                for other in row['on'].split('+') if other in parts}
    intervals = []
    for a, b, start, end, depth, points in record['contacts']:
        if not 1 <= start <= end <= samples:
            raise ValueError('Contact interval outside the recording')
        kind = 'unexpected'
        if (frozenset((a, b)) in supports
                and all(not windows[name] or start >= windows[name][-1][0] for name in (a, b))):
            kind = 'support'
        elif (a in parts and FINGER.fullmatch(b)) or (b in parts and FINGER.fullmatch(a)):
            part = a if a in parts else b
            if any(i <= start and end <= j for i, j in windows[part]):
                kind = 'grasp'
        intervals.append(dict(body_a=a, body_b=b, first_sample=start, last_sample=end,
                              peak_mm=depth, contact_points=points, kind=kind))
    counts = Counter(row['kind'] for row in intervals)
    if windows and not counts['grasp']:
        raise ValueError('No finger contacts for recorded grasps')
    return dict(samples=samples, grasp=counts['grasp'], support=counts['support'],
                unexpected=counts['unexpected']), intervals
