"""SMCG in physical coordinates. History and the symmetric Schur model are frozen."""

import torch


def dot(a, b):
    return (a * b).sum((1, 2), keepdim=True)


def project(u, v, au, av, rhs):
    uu, uv, vv = dot(u, au), dot(u, av), dot(v, av)
    bu, bv = dot(u, rhs), dot(v, rhs)
    det = uu * vv - uv.square()
    # Drop a missing or numerically dependent second column, including cold starts.
    two = (vv > 0) & (det > 1.0e-6 * uu * vv) & (uu > 0)
    denom = torch.where(two, det, 1.0)
    i00 = torch.where(
        two, vv / denom, torch.where(uu > 0, 1.0 / torch.where(uu > 0, uu, 1.0), 0.0)
    )
    i01 = torch.where(two, -uv / denom, 0.0)
    i11 = torch.where(two, uu / denom, 0.0)
    alpha = i00 * bu + i01 * bv
    beta = i01 * bu + i11 * bv
    step = alpha * u + beta * v
    residual = alpha * au + beta * av - rhs
    q = 0.5 * dot(step, residual - rhs)
    return (
        step,
        q,
        residual,
        alpha,
        beta,
        (u, v, au, av, alpha, residual, i00, i01, i11),
    )


def pullback(cache, g, penalty):
    # Differentiate G c = P^T b, G = P^T A P, P = [u, v]. Only u is learned.
    u, v, au, av, a, residual, i00, i01, i11 = cache
    h0, h1 = dot(u, g) + 2.0 * penalty * (a - 1.0), dot(v, g)
    t0, t1 = i00 * h0 + i01 * h1, i01 * h0 + i11 * h1
    return a * (g - t0 * au - t1 * av) - t0 * residual
