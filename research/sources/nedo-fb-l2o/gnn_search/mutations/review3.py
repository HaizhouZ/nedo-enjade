"""Parent: balanced/both/review1/symmetric/material/direct (70ad7a054aa8670b3184)

For r = |x|/|h|, round the origin with w = hypot(r, c) - c, c = 1/16.
Use g(r) = f(w), f(w) = tanh(w + w³/3). Then g ~ 8r² as r -> 0,
versus r² for review1. At h = 0, g extends flatly to 1 for x != 0.
Both arguments are displacements. The scalar gate is invariant under
orthogonal changes of frame and common scaling, and fusing is odd in h.

f is increasing and concave on w >= 0, since the sign of f'' is that
of w - (1+w²)² f and f >= tanh(w) >= w/sqrt(1+w²). Thus 0 <= g' <= 1
and r g' = (w + cw/(w+c)) f' <= f + c. The history derivative has
eigenvalues g and g - r g' in [-c, 1]. The current derivative norm is g'.
"""

import numpy as np


def fuse(x, h):
    a = np.hypot.reduce(x, axis=-1, keepdims=True)
    b = np.hypot.reduce(h, axis=-1, keepdims=True)
    # Rationalize the difference of nearly equal lengths for small x.
    den = np.hypot(a, b / 16) + b / 16
    with np.errstate(over="ignore", under="ignore"):
        w = (a / np.where(den > 0, den, 1.0)) * (a / np.where(b > 0, b, 1.0))
        return h * np.where(b > 0, np.tanh(w + w * w * w / 3), 1.0)
