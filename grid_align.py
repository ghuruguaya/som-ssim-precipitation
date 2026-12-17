"""Compare two SOM assignments on a square grid up to its 8 symmetries
(rotations and reflections), which leave the map unchanged."""
import numpy as np


def transforms(g):
    def T(k):
        def f(ij):
            i, j = ij[:, 0], ij[:, 1]
            for _ in range(k % 4):
                i, j = j, g - 1 - i
            if k >= 4:
                j = g - 1 - j
            return np.stack([i, j], 1)
        return f
    return [T(k) for k in range(8)]


def aligned_agreement(ref_ij, ij, g):
    """Best agreement over the 8 grid symmetries.
    Returns (same_node, same_or_adjacent, transform_index)."""
    best = (-1, -1, -1)
    for k, f in enumerate(transforms(g)):
        t = f(ij)
        same = float(np.mean((t == ref_ij).all(1)))
        adj = float(np.mean(np.abs(t - ref_ij).max(1) <= 1))
        if (same, adj) > best[:2]:
            best = (same, adj, k)
    return best
