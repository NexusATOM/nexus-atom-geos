"""Independent, larger PPM tiles for prospective CPU resolution scaling."""

import numpy as np


def cases():
    """Eight order-9 nested tiles, 64--256 times the earlier tile area."""
    for n, m in ((256, 64), (512, 128)):
        rng = np.random.default_rng(20261018 + n)
        positions = np.arange(n + 6)[:, None]
        q = np.sin(positions * 0.42) + np.arange(m)[None, :] * 0.13
        c = rng.uniform(-1.0, 1.0, (n + 1, m))
        c[0] = np.resize([-1.0, 0.0, 1.0], m)
        c[-1] = np.resize([1.0, -0.0, -1.0], m)
        spacing = rng.uniform(0.5, 2.0, (n + 6, m))
        for precision in ("float32", "float64"):
            for axis in (0, 1):

                def cast(value, axis=axis, precision=precision):
                    oriented = value if axis == 0 else value.T
                    return np.asarray(oriented, dtype=precision).tolist()

                yield {
                    "id": f"{n}x{m}-{precision}-{axis}-True-0-9-smooth-scale",
                    "precision": precision,
                    "axis": axis,
                    "order": 9,
                    "nested": True,
                    "grid_type": 0,
                    "lim_fac": 1.5,
                    "q": cast(q),
                    "c": cast(c),
                    "spacing": cast(spacing),
                    "field": "smooth",
                }
