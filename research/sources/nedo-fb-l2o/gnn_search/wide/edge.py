"""Three vector messages evaluated on edges before neighboring signals cancel."""

import torch


def _fuse(u, v):
    """The review2 activation, using a joint change of scale for safe squares."""
    scale = torch.maximum(u.abs().amax(-1, True), v.abs().amax(-1, True))
    scale = torch.where(scale > 0, scale, 1.0).detach()
    a, b = u / scale, v / scale
    aa = (a * a).sum(-1, True)
    ab = (a * b).sum(-1, True)
    den = aa + (b * b).sum(-1, True)
    return scale * ((aa * b - 0.5 * ab * a) / torch.where(den > 0, den, 1.0))


def edge(x, h, s, P):
    """Return [B,N,3,3] with channel before xyz, for three [B,N,3] inputs.

    P is a nonnegative symmetrically normalized adjacency, dense or sparse COO.
    Put u_i = x_i / max(1, sum_j P_ij). Each message has weight P_ij / 2.
    The first channel is even in the sender vector, so opposite neighbors
    still transmit their axis. The two others preserve signed sender history.

    For fixed history, the first channel has current Lipschitz bound 1 and
    each history channel has bound 1/2. Indeed the sender term is controlled
    by P, and the sum of weights multiplying a receiver perturbation is
    at most 1/2. Since |fuse(a,b)| <= |a|/2, each channel's Frobenius
    norm is bounded by |x|/4, independently of the history magnitudes.
    """
    if P.layout == torch.sparse_coo:
        matrix = P.coalesce()
        dst, src = matrix.indices()
        weight = matrix.values()
    elif P.layout == torch.strided:
        dst, src = P.nonzero(as_tuple=True)
        weight = P[dst, src]
    else:
        raise TypeError("P must be dense or sparse COO")

    if dst.numel() == 0:
        return torch.stack((x, h, s), dim=2) * 0

    batch, n, _ = x.shape
    weight = weight.to(dtype=x.dtype)
    mass = weight.new_zeros(n).index_add(0, dst, weight).clamp_min(1)
    center = x / mass[None, :, None]
    out = x.new_zeros((batch, n, 3, 3))
    # Bound the working set on large meshes. No pairwise N by N vector tensor.
    chunk = max(1, 65536 // max(1, batch))
    for start in range(0, dst.numel(), chunk):
        part = slice(start, start + chunk)
        i, j = dst[part], src[part]
        u = center.index_select(1, i)
        msg = torch.stack(
            (
                _fuse(x.index_select(1, j), u),
                _fuse(u, h.index_select(1, j)),
                _fuse(u, s.index_select(1, j)),
            ),
            dim=2,
        )
        out = out.index_add(1, i, msg * (0.5 * weight[None, part, None, None]))
    return out
