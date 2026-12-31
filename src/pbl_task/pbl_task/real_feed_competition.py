"""Real operator panel for the competition series tested with sim_feed."""
import argparse

from .real_feed import INSPECTION_MODES, SPEEDS, RealFeed, virtual_domain


class CompetitionFeed(RealFeed):
    """Use the competition placement and buffer plans with live sensing."""
    COMPETITION_POLICY = True


def main():
    parser = argparse.ArgumentParser(
        description='Competition panel for the physical vertical_x340 cell. No automatic motion.')
    parser.add_argument('--panel', action='store_true', help='Connect on opening the panel')
    parser.add_argument('--speed', choices=SPEEDS, default='standard')
    parser.add_argument('--inspection', choices=INSPECTION_MODES, default='yolo')
    options = parser.parse_args()
    virtual_domain(None)
    from .feed_panel import main as show_panel
    return show_panel(speed=options.speed, inspection=options.inspection, connect=options.panel,
                      feed_type=CompetitionFeed)
