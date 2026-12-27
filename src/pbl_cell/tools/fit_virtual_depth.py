"""Compare the noise of the virtual D435i with the saved real multi-view scans.

    python3 tools/fit_virtual_depth.py ~/.ros/pbl_cad/cad_*.npz [virtual cad_*.npz ...]

Both kinds of file hold median-fused, colour-aligned depth, so the numbers compare
directly. Uses 41 px (17 mm) patches on horizontal surfaces and reports the plane residual
(fast noise), the apparent slope (bumps wider than a patch) and the share of missing depth.
"""
import sys

import numpy as np

STAGES = ('start_', 'left_', 'right_', 'tilt30_', '')


def patches(depth, k, rotation, translation, size=41, step=16):
    """Plane-fit RMS (mm), apparent slope and height of horizontal patches."""
    h, w = depth.shape
    half = size//2
    grid = np.arange(-half, half+1, 4)
    gv, gu = [a.ravel() for a in np.meshgrid(grid, grid, indexing='ij')]
    rms, slope, height = [], [], []
    for v in range(half+40, h-half-40, step):
        for u in range(half+40, w-half-40, step):
            z = depth[v+gv, u+gu]
            if (z <= 0).any() or np.ptp(z) > .02:
                continue
            p = np.column_stack(((u+gu-k[2])*z/k[0], (v+gv-k[3])*z/k[1], z)) @ rotation.T + translation
            a = np.column_stack((p[:, :2]-p[:, :2].mean(0), np.ones(len(p))))
            fit, *_ = np.linalg.lstsq(a, p[:, 2], rcond=None)
            if np.hypot(*fit[:2]) > .20:   # horizontal surfaces only
                continue
            rms.append(1000*np.std(p[:, 2]-a@fit))
            slope.append(np.degrees(np.arctan(np.hypot(*fit[:2]))))
            height.append(p[:, 2].mean())
    return np.array(rms), np.array(slope), np.array(height)


def main():
    for path in sys.argv[1:]:
        with np.load(path, allow_pickle=False) as s:
            if 'stages' not in s or str(s['stage']) != 'finish':
                continue
            row = []
            for prefix in STAGES:
                if prefix+'depth' in s:
                    depth = s[prefix+'depth']
                    found = patches(depth, s[prefix+'intrinsics'], s[prefix+'rotation'], s[prefix+'translation'])
                    text = f'{prefix or "finish_":8s} missing {np.mean(depth <= 0):.1%}'
                    for name, low, high in (('cloth', -.03, .01), ('part tops', .025, .12)):
                        pick = (found[2] > low) & (found[2] < high)
                        if pick.sum() > 5:
                            text += (f' | {name} {pick.sum()}: RMS {np.median(found[0][pick]):.2f} '
                                     f'/ P90 {np.percentile(found[0][pick], 90):.2f} mm, slope {np.median(found[1][pick]):.1f} deg')
                    row.append(text)
            print(path.rsplit('/', 1)[-1], *row, sep='\n   ')


if __name__ == '__main__':
    main()
