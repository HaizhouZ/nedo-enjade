"""Parent: units/both/max/mean/material/direct

For u = |x|²/|h|², g = 1 - exp(-u) smoothly retains small history.
D_h(g h) has tangential eigenvalue g and radial eigenvalue
1 - (1 + 2u) exp(-u), in [1 - 2/sqrt(e), 1].  The norm of D_x is
2 sqrt(u) exp(-u) <= sqrt(2/e).  At h = 0 and x != 0 the exponential
extends flatly by zero.  At x = 0 the message is identically zero.
Both inputs are displacements. The gate is invariant under a global
translation, an orthogonal transformation and common positive scaling.
"""

import numpy as np


def fuse(x, h):
    a = np.hypot.reduce(x, axis=-1, keepdims=True)
    b = np.hypot.reduce(h, axis=-1, keepdims=True)
    # A ratio that overflows has a vanishing exponential. expm1 also
    # preserves the opposite regime, where the history is much larger.
    with np.errstate(over="ignore", under="ignore"):
        r = a / np.where(b == 0, 1.0, b)
        return h * np.where(b == 0, 1.0, -np.expm1(-(r * r)))
