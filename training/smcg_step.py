"""Two-dimensional step from a learned direction and the previous trial displacement."""

import torch


def smcg_step(direction, gradient, old_gradient, trial_step, diagonal):
    d = direction.flatten(1)
    g = gradient.flatten(1)
    s = trial_step.flatten(1)
    y = g - old_gradient.flatten(1)
    diagonal = diagonal.flatten(1).clamp_min(1e-6)

    def dot(a, b):
        return (a * b).sum(dim=1, keepdim=True)

    def norm(a):
        return torch.linalg.vector_norm(a, dim=1, keepdim=True)

    u = d / norm(d).clamp_min(1e-8)
    orthogonal = s - dot(s, u) * u
    v_norm = norm(orthogonal)
    second = v_norm > 1e-4 * norm(s).clamp_min(1e-8)
    v = torch.where(second, orthogonal / v_norm.clamp_min(1e-8), 0)

    # Apply a Powell-damped BFGS correction to the positive bulk diagonal.
    ds = diagonal * s
    sds = dot(s, ds)
    sy = dot(s, y)
    has_secant = (sds > 1e-20) & torch.isfinite(sy) & torch.isfinite(sds)
    damping = torch.where(sy >= 0.2 * sds, 1, 0.8 * sds / (sds - sy).clamp_min(1e-20))
    yd = torch.where(has_secant, damping * y + (1 - damping) * ds, 0)
    ds = torch.where(has_secant, ds, 0)
    sds = torch.where(has_secant, sds, 1)
    syd = torch.where(has_secant, dot(s, yd).clamp_min(1e-20), 1)

    du, dv = dot(u, ds), dot(v, ds)
    yu, yv = dot(u, yd), dot(v, yd)
    h00 = (dot(u, diagonal * u) - du.square() / sds + yu.square() / syd).clamp_min(1e-6)
    h11 = (dot(v, diagonal * v) - dv.square() / sds + yv.square() / syd).clamp_min(1e-6)
    h01 = dot(u, diagonal * v) - du * dv / sds + yu * yv / syd
    return _solve(direction, g, u, v, second, h00, h11, h01)


def _solve(shape_ref, g, u, v, second, h00, h11, h01):
    def dot(a, b):
        return (a * b).sum(dim=1, keepdim=True)

    # Regularize the projected system and use the one-dimensional solution
    # whenever the second basis vector is missing or the system is ill-conditioned.
    ridge = 1e-4 * torch.maximum(h00, h11)
    h00, h11 = h00 + ridge, h11 + ridge
    b0, b1 = -dot(g, u), -dot(g, v)
    determinant = h00 * h11 - h01.square()
    use_second = second & (determinant > 1e-6 * h00 * h11)
    safe_det = torch.where(use_second, determinant, 1)
    c0 = torch.where(use_second, (h11 * b0 - h01 * b1) / safe_det, b0 / h00)
    c1 = torch.where(use_second, (h00 * b1 - h01 * b0) / safe_det, 0)
    return (c0 * u + c1 * v).view_as(shape_ref)


def projected_basis(direction, trial_step):
    d, s = direction.flatten(1), trial_step.flatten(1)
    u = d / d.norm(dim=1, keepdim=True).clamp_min(1e-8)
    t = s - (s * u).sum(1, keepdim=True) * u
    length = t.norm(dim=1, keepdim=True)
    second = length > 1e-4 * s.norm(dim=1, keepdim=True).clamp_min(1e-8)
    v = torch.where(second, t / length.clamp_min(1e-8), 0)
    return u.view_as(direction), v.view_as(direction), second


def projected_step(u, v, second, gradient, au, av):
    # A is frozen and symmetric. The detached actions are fresh outputs of
    # CuTe kernels, so backward can reuse them even after native reassembly.
    def form(x, ax):
        z = (x * ax.detach()).flatten(1).sum(1, keepdim=True)
        return z + (z - z.detach())

    h00 = form(u, au).clamp_min(1e-6)
    h11 = form(v, av).clamp_min(1e-6)
    h01 = 0.5 * (form(u, av) + form(v, au))
    return _solve(u, gradient.flatten(1), u.flatten(1), v.flatten(1), second, h00, h11, h01)


compiled_basis = torch.compile(projected_basis, fullgraph=True, dynamic=True)
compiled_projection = torch.compile(projected_step, fullgraph=True, dynamic=True)


def _dot(x, y):
    return (x * y).flatten(1).sum(1, keepdim=True)


def raw_basis(direction, trial_step):
    """Keep both physical columns unscaled. Mask a redundant history column."""
    dd = _dot(direction, direction)
    ss = _dot(trial_step, trial_step)
    p = _dot(direction, trial_step) / dd.clamp_min(1e-30)
    perpendicular = trial_step - p.unsqueeze(-1) * direction
    second = (dd > 1e-30) & (_dot(perpendicular, perpendicular) > 1e-8 * ss.clamp_min(1e-16))
    return direction, torch.where(second.unsqueeze(-1), trial_step, 0), second


def raw_solve(d, s, second, gradient, a, c, b):
    """Solve in [d,s]. Transport the old isotropic ridge as lambda D^T D."""
    dd, ds, ss = _dot(d, d), _dot(d, s), _dot(s, s)
    valid = (dd > 1e-30) & (a > 0)
    p = ds / dd.clamp_min(1e-30)
    t = s - p.unsqueeze(-1) * d
    tt = _dot(t, t)
    # Rayleigh quotients only set the old damping level. Neither vector is
    # divided by its length. First round reduces to -(g.d)d / (1.0001 d.Ad).
    h0 = a / dd.clamp_min(1e-30)
    h1 = (c - p * (2 * b - p * a)) / tt.clamp_min(1e-30)
    ridge = 1e-4 * torch.maximum(h0, torch.where(second, h1, 0)).clamp_min(1e-6)
    a, b, c = a + ridge * dd, b + ridge * ds, c + ridge * ss
    r, q = -_dot(gradient, d), -_dot(gradient, s)
    det = a * c - b.square()
    use = valid & second & (c > 0) & (det > 1e-6 * a * c)
    safe = torch.where(use, det, 1)
    single = torch.where(valid, r / torch.where(valid, a, 1), 0)
    alpha = torch.where(use, (r * c - q * b) / safe, single)
    beta = torch.where(use, (q * a - r * b) / safe, 0)
    return alpha.unsqueeze(-1) * d + beta.unsqueeze(-1) * s


def raw_projected_step(d, s, second, gradient, ad, ass):
    # Frozen symmetric action. Supply the second half of each quadratic VJP.
    def form(x, ax):
        z = _dot(x, ax.detach())
        return z + (z - z.detach())

    return raw_solve(d, s, second, gradient, form(d, ad), form(s, ass),
                     0.5 * (form(d, ass) + form(s, ad)))


compiled_raw_basis = torch.compile(raw_basis, fullgraph=True, dynamic=True)
compiled_raw_projection = torch.compile(raw_projected_step, fullgraph=True, dynamic=True)
