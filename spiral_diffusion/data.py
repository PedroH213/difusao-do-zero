import numpy as np


def spiral(n=5000, seed=0):
    """Espiral de uma volta e meia com pequena dispersão, em [-1, 1]."""
    rng = np.random.default_rng(seed)
    angle = np.linspace(0.2, 3 * np.pi, n)
    radius = angle / (3 * np.pi)
    points = np.column_stack((radius * np.cos(angle), radius * np.sin(angle)))
    points += rng.normal(0, 0.008, points.shape)
    return (points / np.max(np.abs(points))).astype(np.float32)
