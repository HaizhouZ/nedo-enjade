"""Parent: units/both/soft/mean/material/direct

Set a = |x|, b = |h|, q = a²/(a²+b²) and P = xxᵀ/a² for a > 0.
The odd map q (I - P/2) h retains both directions, favoring transverse
history. D_h(q h) has eigenvalues q and q(2q-1). Left multiplication
by I - P/2 is nonexpansive. In x the radial derivative has norm at
most 2ab³/(a²+b²)² <= 3 sqrt(3)/8. A unit transverse variation of P
has norm 1/a, giving ab/(2(a²+b²)) <= 1/4. By Cauchy-Schwarz the
combined bound is sqrt(31)/8. Expanding qP removes the pole at x=0.
Displacements, dot products and degree-one scaling ensure covariance.
"""

import numpy as np


def fuse(x, h):
    # Normalize both inputs together to keep the quadratic terms finite.
    scale = np.maximum(np.max(np.abs(x), axis=-1, keepdims=True),
                       np.max(np.abs(h), axis=-1, keepdims=True))
    scale = np.where(scale == 0, 1.0, scale)
    u, v = x / scale, h / scale
    xx = np.sum(u * u, axis=-1, keepdims=True)
    xh = np.sum(u * v, axis=-1, keepdims=True)
    s = xx + np.sum(v * v, axis=-1, keepdims=True)
    return scale * ((xx * v - 0.5 * xh * u) / np.where(s == 0, 1.0, s))
