"""Approximate RealSense D435 depth artefacts on clean simulated depth.

The model is a rough stand-in for testing robustness, not a calibrated sensor
model: axial noise growing with distance squared, a smooth low-frequency
offset, holes and "flying pixels" at depth edges, and 1 mm quantisation.
"""
import cv2
import numpy as np

KERNEL = np.ones((3, 3), np.uint8)


def d435_like(depth, rng, sigma_at_1m=.005, smooth_sigma=.0008, edge_step=.015,
              edge_dropout=.35, flying=.35, dropout=.003, dark=None, dark_noise=1.6, dark_dropout=.04):
    """Return a noisy copy of depth (m). About 2.4 mm axial noise at 0.69 m by default.

    dark: optional boolean mask of dark surfaces (black PLA). They return less
    infrared light, so they get more noise and more holes.
    """
    z = np.asarray(depth, np.float32)
    valid = z > 0
    sigma = np.full(z.shape, sigma_at_1m, np.float32)
    if dark is not None:
        sigma[dark] *= dark_noise
    noisy = z + rng.standard_normal(z.shape, dtype=np.float32) * sigma * z * z
    if smooth_sigma > 0:
        offset = cv2.GaussianBlur(rng.standard_normal(z.shape, dtype=np.float32), (0, 0), 8)
        offset *= smooth_sigma / max(float(offset.std()), 1e-9)
        noisy += offset
    near, far = cv2.erode(z, KERNEL), cv2.dilate(z, KERNEL)
    edge = valid & (far - near > edge_step)
    draw = rng.random(z.shape, dtype=np.float32)
    fly = edge & (draw >= edge_dropout) & (draw < edge_dropout + flying)
    mix = rng.random(z.shape, dtype=np.float32)
    noisy[fly] = (near + mix * (far - near))[fly]
    noisy[edge & (draw < edge_dropout)] = 0
    holes = rng.random(z.shape, dtype=np.float32)
    noisy[holes < dropout] = 0
    if dark is not None:
        noisy[dark & (holes < dark_dropout)] = 0
    noisy[~valid] = 0
    return np.round(np.maximum(noisy, 0) * 1000) / 1000
