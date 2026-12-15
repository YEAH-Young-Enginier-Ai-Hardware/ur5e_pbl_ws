"""Read 100 Hz joint and object poses, including losslessly archived runs."""
import numpy as np


def load_scene(run, arm, *, nq=None):
    """Require one pose per arm sample and the same arm readings in both files."""
    raw = run/'arm.scene.npy'
    if raw.is_file():
        q = np.load(raw, mmap_mode='r', allow_pickle=False)
    else:
        archive = run/'arm.scene.npz'
        if not archive.is_file():
            raise FileNotFoundError('missing scene trace')
        with np.load(archive, allow_pickle=False) as saved:
            if 'qpos' not in saved:
                raise ValueError('missing qpos array in scene archive')
            q = np.ascontiguousarray(saved['qpos'])
    if (arm.ndim != 2 or arm.shape[1] != 7 or len(arm) < 2
            or not np.allclose(np.diff(arm[:, 0]), .01, atol=1.e-6, rtol=0.)
            or q.ndim != 2 or q.shape[0] != len(arm) or q.shape[1] < 12
            or (nq is not None and q.shape[1] != nq)
            or q.dtype != np.dtype('<f4') or not np.isfinite(q).all()
            or not np.array_equal(q[:, :6], arm[:, 1:].astype(q.dtype))):
        raise ValueError('scene trace inconsistent with arm trace')
    return q

