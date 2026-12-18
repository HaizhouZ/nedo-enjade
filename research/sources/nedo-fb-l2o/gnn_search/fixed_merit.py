"""CPU diagnostic for already recorded stencils ONLY. Same local SOC-FB value
as training/nedo_fb/soc.py. Does not re-detect contacts or run a simulator."""

import torch


def frozen(record, d):
    i, j = record["i"], record["j"]
    A = record["A"].double()
    Ad = torch.zeros_like(d).index_add_(0, i, (A @ d[j, :, None]).squeeze(-1))
    return (d * (0.5 * Ad - record["b"])).sum()


def soc(record, d):
    def get(key):
        return record[key].double()

    def dot(x, y):
        return (x * y).sum(-1)

    def length(x):
        return torch.linalg.vector_norm(x, dim=-1)

    n = get("normal")
    a = torch.nn.functional.one_hot(n.abs().argmin(-1), num_classes=3).double()
    t = torch.linalg.cross(n, a)
    t = t / length(t).clamp_min(1e-30)[:, None]
    T = torch.stack((t, torch.linalg.cross(n, t)), 1)
    tangent = lambda z: (T @ z[..., None]).squeeze(-1)
    indices = record["indices"]
    valid = (indices >= 0) & (indices < len(d))
    rel = (d[indices.clamp(0, len(d) - 1)] * (valid * get("weights"))[..., None]).sum(1)
    z = tangent(get("shift") + rel)
    gap = get("gap") + dot(n, rel)
    c, q, w, mu = get("compliance").clamp_min(1e-20), get("q"), get("width"), get("mu")
    rho = q * c
    mu0 = torch.where(mu > 0, mu, 1.0)
    old = get("lam")

    def root(y, k):
        soft = rho * y < w * (k + rho)
        return torch.where(soft, y / (k + rho), (y - w) / k).clamp_min(0.0)

    # primal -> branch -> recovered force, before scoring the unsplit SOC residual
    an = rho * dot(n, old) - gap - mu * length(z)
    at = torch.where(
        (mu > 0)[:, None], (rho / mu0)[:, None] * tangent(old) - mu[:, None] * z, 0.0
    )
    m = length(at)
    normal = root(an, rho)
    slide = m > rho * normal
    load = torch.where(slide, root(an + m, 2 * rho), normal)
    ft = (mu * torch.where(slide, load, m / rho))[:, None] * (
        at / m.clamp_min(1e-30)[:, None]
    )
    lam = load[:, None] * n + (T.mT @ ft[..., None]).squeeze(-1)
    L = dot(n, lam)
    uv = tangent(lam)
    k = c.sqrt()
    a = k * L
    h = torch.where((mu > 0)[:, None], (k / mu0)[:, None] * uv, 0.0)
    b = (gap + torch.minimum(w, q * c * L) + mu * length(z)) / k
    p = (mu / k)[:, None] * z
    zz = 2 * (a[:, None] * h + b[:, None] * p)
    l = dot(h, h) + dot(p, p)
    t = a * a + b * b
    sp = (t + l + length(zz)).sqrt()
    sm = length(
        torch.cat(((t - l)[:, None], 2 * (a[:, None] * p - b[:, None] * h)), 1)
    ) / sp.clamp_min(1e-30)
    f = 0.5 * (sp + sm) - a - b
    v = zz / (sp + sm).clamp_min(1e-30)[:, None] - h - p
    return 0.5 * (f * f + dot(v, v) + torch.where(mu > 0, 0.0, c * dot(uv, uv))).sum()
