import torch, triton
import triton.language as tl
from enjade.common.fields import Field


@triton.jit
def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


@triton.jit
def add(a, b):
    return a[0] + b[0], a[1] + b[1], a[2] + b[2]


@triton.jit
def mul(a, s):
    return a[0] * s, a[1] * s, a[2] * s


@triton.jit
def cross(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


@triton.jit
def basis(n):
    x = tl.abs(n[0])
    y = tl.abs(n[1])
    z = tl.abs(n[2])
    a = ((x <= y) & (x <= z)).to(tl.float32)
    b = ((y < x) & (y <= z)).to(tl.float32)
    t = cross(n, (a, b, 1.0 - a - b))
    t = mul(t, tl.rsqrt(tl.maximum(dot(t, t), 1.0e-25)))
    return t, cross(n, t)


@triton.jit
def vec(n, t, b, x, y, z):
    return add(mul(n, x), add(mul(t, y), mul(b, z)))


@triton.jit
def load3(ptr, i, s):
    return tl.load(ptr + i), tl.load(ptr + i + s), tl.load(ptr + i + 2 * s)


@triton.jit
def tangent(z, n):
    return add(z, mul(n, -dot(z, n)))


@triton.jit
def relative(ptr, inp, s, N):
    zero = tl.full(s.shape, 0.0, tl.float32)
    out = (zero, zero, zero)
    for j in tl.static_range(4):
        i = tl.load(inp + 20 * s + j).to(tl.int32, bitcast=True)
        valid = (i >= 0) & (i < N)
        w = tl.where(valid, tl.load(inp + 20 * s + 4 + j), 0.0)
        out = add(out, mul(load3(ptr, 3 * tl.where(valid, i, 0), 1), w))
    return out


@triton.jit
def scatter(G, inp, s, V, ok, N):
    for j in tl.static_range(4):
        i = tl.load(inp + 20 * s + j).to(tl.int32, bitcast=True)
        w = tl.load(inp + 20 * s + 4 + j)
        for k in tl.static_range(3):
            tl.atomic_add(
                G + 3 * i + k, w * V[k], mask=ok & (i >= 0) & (i < N) & (w != 0)
            )


# Standard Lorentz cone. Solve L_s v = phi in the two spectral
# directions and the transverse complement to differentiate the square root.
@triton.jit
def merit(g, x, y, L, u, v, c, q, w, mu):
    c = tl.maximum(c, 1.0e-20)
    k = tl.sqrt(c)
    m = tl.where(mu > 0.0, mu, 1.0)
    speed = tl.sqrt(x * x + y * y)
    shift = q * c * L
    a = k * L
    h = tl.where(mu > 0.0, k * u / m, 0.0)
    j = tl.where(mu > 0.0, k * v / m, 0.0)
    b = (g + tl.minimum(w, shift) + mu * speed) / k
    p = mu * x / k
    r = mu * y / k
    zx = 2.0 * (a * h + b * p)
    zy = 2.0 * (a * j + b * r)
    t = a * a + b * b
    l = h * h + j * j + p * p + r * r
    norm = tl.sqrt(zx * zx + zy * zy)
    ex = zx / tl.maximum(norm, 1.0e-30)
    ey = zy / tl.maximum(norm, 1.0e-30)
    sp = tl.sqrt(t + l + norm)
    # Rationalized smaller eigenvalue avoids cancellation near sliding.
    mx = a * p - b * h
    my = a * r - b * j
    sm = tl.sqrt((t - l) * (t - l) + 4.0 * (mx * mx + my * my)) / tl.maximum(
        sp, 1.0e-30
    )
    s0 = 0.5 * (sp + sm)
    f = s0 - a - b
    fx = zx / tl.maximum(sp + sm, 1.0e-30) - h - p
    fy = zy / tl.maximum(sp + sm, 1.0e-30) - j - r
    radial = ex * fx + ey * fy
    vp = (f + radial) / tl.maximum(sp, 1.0e-30)
    # In the smaller eigenspace evaluate 1 - (a_minus+b_minus)/sigma.
    # Subtracting the final residual components here loses the derivative
    # near a sliding contact. sigma is a norm, including both transverse terms.
    a_minus = a - (ex * h + ey * j)
    b_minus = b - (ex * p + ey * r)
    h_perp = ey * h - ex * j
    p_perp = ey * p - ex * r
    sigma = tl.sqrt(
        a_minus * a_minus + b_minus * b_minus + h_perp * h_perp + p_perp * p_perp
    )
    vm = tl.where(
        norm > 0.0,
        tl.where(
            sigma > 0.0, 1.0 - (a_minus + b_minus) / tl.maximum(sigma, 1.0e-30), 0.0
        ),
        vp,
    )
    v0 = 0.5 * (vp + vm)
    vt = 0.5 * (vp - vm)
    vx = ex * vt + (fx - ex * radial) / tl.maximum(s0, 1.0e-30)
    vy = ey * vt + (fy - ey * radial) / tl.maximum(s0, 1.0e-30)
    gg = (b * v0 + p * vx + r * vy - f) / k
    gl = k * (a * v0 + h * vx + j * vy - f) + tl.where(shift < w, q * c * gg, 0.0)
    gu = tl.where(mu > 0.0, k * (a * vx + h * v0 - fx) / m, c * u)
    gv = tl.where(mu > 0.0, k * (a * vy + j * v0 - fy) / m, c * v)
    gx = mu * ((b * vx + p * v0 - fx) / k + gg * x / tl.maximum(speed, 1.0e-30))
    gy = mu * ((b * vy + r * v0 - fy) / k + gg * y / tl.maximum(speed, 1.0e-30))
    return (
        gg,
        gx,
        gy,
        gl,
        gu,
        gv,
        0.5 * f * f,
        0.5 * (fx * fx + fy * fy + tl.where(mu > 0.0, 0.0, c * (u * u + v * v))),
    )


# At fixed incoming dual ak solve SOC-FB(a,b+q*(a-ak))=0 at the supplied
# primal state. Here a=(cL,cT/mu), b=(g+min(q*cL,w)+mu|s|,mu*s).
@triton.jit
def normal_root(y, d, rho, w):
    soft = rho * y < w * (d + rho)
    inv = 1.0 / tl.where(soft, d + rho, d)
    return tl.maximum(0.0, (y - tl.where(soft, 0.0, w)) * inv), tl.where(
        y > 0.0, inv, 0.0
    )


@triton.jit
def linearize(g, x, y, L, U, V, c, q, w, mu):
    rho = q * c
    m = tl.where(mu > 0.0, mu, 1.0)
    s = tl.sqrt(x * x + y * y)
    sx = x / tl.maximum(s, 1.0e-30)
    sy = y / tl.maximum(s, 1.0e-30)
    a = rho * L - g - mu * s
    bx = tl.where(mu > 0.0, rho * U / m - mu * x, 0.0)
    by = tl.where(mu > 0.0, rho * V / m - mu * y, 0.0)
    norm = tl.sqrt(bx * bx + by * by)
    ex = bx / tl.maximum(norm, 1.0e-30)
    ey = by / tl.maximum(norm, 1.0e-30)
    l0, k0 = normal_root(a, rho, rho, w)
    sliding = norm > rho * l0
    l1, k1 = normal_root(a + norm, 2.0 * rho, rho, w)
    load = tl.where(sliding, l1, l0)
    tang = tl.where(sliding, load, norm / rho)
    f = (load, mu * tang * ex, mu * tang * ey)
    # K = -dF/d(g,x,y). The De Saxce correction and disk radius couple
    # normal and shear. Keep all nine coefficients, including skew terms.
    kn = tl.where(sliding, k1, k0)
    kx = kn * mu * (sx + tl.where(sliding, ex, 0.0))
    ky = kn * mu * (sy + tl.where(sliding, ey, 0.0))
    z = g * 0.0
    tr = mu * mu * load / tl.maximum(norm, 1.0e-30)
    tt = tl.where(load > 0.0, mu * mu / rho, 0.0)
    k0c = (
        kn,
        tl.where(sliding, mu * ex * kn, 0.0),
        tl.where(sliding, mu * ey * kn, 0.0),
    )
    k1c = (
        kx,
        tl.where(sliding, mu * ex * kx + tr * (1.0 - ex * ex), tt),
        tl.where(sliding, mu * ey * kx - tr * ex * ey, z),
    )
    k2c = (
        ky,
        tl.where(sliding, mu * ex * ky - tr * ex * ey, z),
        tl.where(sliding, mu * ey * ky + tr * (1.0 - ey * ey), tt),
    )
    return f, k0c, k1c, k2c


@triton.jit
def block(B, i, n, dy, g, lam, c, q, w, mu, ok):
    t, b = basis(n)
    f, k0, k1, k2 = linearize(
        g, dot(t, dy), dot(b, dy), dot(n, lam), dot(t, lam), dot(b, lam), c, q, w, mu
    )
    F = vec(n, t, b, f[0], f[1], f[2])
    for j in tl.static_range(3):
        tl.store(B + 12 * i + j, F[j], ok)
        u = vec(k0, k1, k2, n[j], t[j], b[j])
        col = vec(n, t, b, u[0], u[1], u[2])
        for r in tl.static_range(3):
            tl.store(B + 12 * i + 3 + 3 * j + r, col[r], ok)
    return F


@triton.jit
def kt(B, i, v):
    return (
        dot(load3(B, 12 * i + 3, 1), v),
        dot(load3(B, 12 * i + 6, 1), v),
        dot(load3(B, 12 * i + 9, 1), v),
    )


@triton.jit
def post(n, dy, g, lam, c, q, w, mu, eq_seed):
    t, b = basis(n)
    gg, gx, gy, gl, gu, gv, f0, f1 = merit(
        g, dot(t, dy), dot(b, dy), dot(n, lam), dot(t, lam), dot(b, lam), c, q, w, mu
    )
    return (
        vec(n, t, b, gg, gx, gy),
        add(vec(n, t, b, gl, gu, gv), mul(eq_seed, -1.0)),
        f0,
        f1,
    )


# MODE 0 initializes a timestep, 1 recovers, 2 publishes next Schur RHS,
# 3 differentiates the physical post-trial merit. Cache the original stencil.
@triton.jit
def mesh(
    X,
    I,
    Status,
    Rows,
    Keys,
    State,
    Data,
    C,
    P,
    B,
    Old,
    OK,
    D,
    G,
    R,
    M,
    CAP: tl.constexpr,
    N,
    INV: tl.constexpr,
    WIDTH: tl.constexpr,
    MODE: tl.constexpr,
):
    count = tl.minimum(tl.load(Status + 1), CAP)
    q = tl.load(I + INV).to(tl.float32, bitcast=True)
    w = tl.load(I + WIDTH).to(tl.float32, bitcast=True)
    for base in range(tl.program_id(0) * 128, count, tl.num_programs(0) * 128):
        i = base + tl.arange(0, 128)
        slot = tl.load(Rows + i, i < count, -1)
        ok = (slot >= 0) & (slot < CAP)
        s = tl.where(ok, slot, 0)
        c = tl.load(C + s)
        active = ok & (c > 0.0)
        if MODE == 1:
            n = load3(State, 8 * s + 4, 1)
            y = add(relative(X, P, s, N), relative(D, P, s, N))
            dy = add(y, mul(load3(Data, s, CAP), -1.0))
            g = dot(n, y) - tl.load(Data + 15 * CAP + s)
            mu = tl.load(Data + 12 * CAP + s)
            lam = load3(State, 8 * s, 1)
            f = block(B, s, n, dy, g, lam, tl.maximum(c, 1.0e-20), q, w, mu, active)
            for j in tl.static_range(2):
                tl.store(OK + s + CAP * j, tl.load(Keys + s + CAP * j), active)
            for j in tl.static_range(8):
                tl.store(Old + 20 * s + j, tl.load(P + 20 * s + j), active)
            for j in tl.static_range(9):
                tl.store(Old + 20 * s + 8 + j, tl.load(B + 12 * s + 3 + j), active)
            for j in tl.static_range(3):
                tl.store(Old + 20 * s + 17 + j, f[j], active)
                tl.store(P + 20 * s + 17 + j, tl.where(active, f[j], 0.0), ok)
        else:
            n = load3(State, 8 * s + 4, 1)
            y = relative(X, P, s, N)
            dy = add(y, mul(load3(Data, s, CAP), -1.0))
            g = dot(n, y) - tl.load(Data + 15 * CAP + s)
            mu = tl.load(Data + 12 * CAP + s)
            zero = g * 0.0
            if MODE == 0:
                lam = (zero, zero, zero)
            else:
                same = (
                    active
                    & (tl.load(Keys + s) == tl.load(OK + s))
                    & (tl.load(Keys + s + CAP) == tl.load(OK + s + CAP))
                )
                lam = (
                    tl.load(Old + 20 * s + 17, same, 0.0),
                    tl.load(Old + 20 * s + 18, same, 0.0),
                    tl.load(Old + 20 * s + 19, same, 0.0),
                )
            if MODE == 3 or MODE == 4:
                gx, adj, m0, m1 = post(
                    n,
                    dy,
                    g,
                    lam,
                    tl.maximum(c, 1.0e-20),
                    q,
                    w,
                    mu,
                    relative(D, P, s, N),
                )
                scatter(G, P, s, gx, active, N)
                via = mul(
                    (
                        dot(load3(Old, 20 * s + 8, 1), adj),
                        dot(load3(Old, 20 * s + 11, 1), adj),
                        dot(load3(Old, 20 * s + 14, 1), adj),
                    ),
                    -1.0,
                )
                scatter(G, Old, s, via, same, N)
                tl.atomic_add(M, tl.sum(tl.where(active, m0, 0.0)))
                tl.atomic_add(M + 1, tl.sum(tl.where(active, m1, 0.0)))
            else:
                for j in tl.static_range(3):
                    tl.store(State + 8 * s + j, lam[j], ok)
                    tl.store(P + 20 * s + 17 + j, lam[j], ok)
                f = block(B, s, n, dy, g, lam, tl.maximum(c, 1.0e-20), q, w, mu, active)
                scatter(G, P, s, f, active, N)
                scatter(R, P, s, lam, active, N)


@triton.jit
def planes(
    X,
    I,
    S,
    Table,
    Active,
    State,
    C,
    Rec,
    B,
    Old,
    Live,
    D,
    G,
    R,
    M,
    N,
    PS: tl.constexpr,
    RS: tl.constexpr,
    INV: tl.constexpr,
    WIDTH: tl.constexpr,
    TH: tl.constexpr,
    REF: tl.constexpr,
    PT: tl.constexpr,
    MODE: tl.constexpr,
):
    v = tl.program_id(0) * 128 + tl.arange(0, 128)
    p = tl.program_id(1)
    i = tl.minimum(v, N - 1)
    s = p * N + i
    c = tl.load(C + s)
    ok = (v < N) & (tl.load(Active + s) != 0) & (c > 0.0)
    if MODE == 1:
        tl.store(Live + s, ok, v < N)
    if tl.sum(ok.to(tl.int32), 0) > 0:
        if MODE == 1:
            n = load3(Table, 22 * p, 1)
            y = add(load3(X, 3 * i, 1), load3(D, 3 * i, 1))
            dy = add(y, mul(load3(S, tl.load(I + REF) + 3 * i, 1), -1.0))
            g = dot(n, y) - (
                tl.load(Table + 22 * p + 3) + tl.load(S + tl.load(I + TH) + i)
            )
            q = tl.load(I + INV).to(tl.float32, bitcast=True)
            w = tl.load(I + WIDTH).to(tl.float32, bitcast=True)
            start = tl.load(I + PT)
            size = tl.load(I + start)
            part = tl.load(I + start + 1 + i)
            mu = tl.load(I + start + N + (part + 1) * size, mask=start > 0, other=0).to(
                tl.float32, bitcast=True
            )
            mu = tl.where(start > 0, mu, tl.load(Table + 22 * p + 8))
            lam = load3(State, s * PS, 1)
            f = block(B, s, n, dy, g, lam, tl.maximum(c, 1.0e-20), q, w, mu, ok)
            for j in tl.static_range(9):
                tl.store(Old + 12 * s + 3 + j, tl.load(B + 12 * s + 3 + j), ok)
            for j in tl.static_range(3):
                tl.store(Old + 12 * s + j, f[j], ok)
                tl.store(Rec + RS * s + j, f[j], ok)
        else:
            n = load3(Table, 22 * p, 1)
            y = load3(X, 3 * i, 1)
            dy = add(y, mul(load3(S, tl.load(I + REF) + 3 * i, 1), -1.0))
            g = dot(n, y) - (
                tl.load(Table + 22 * p + 3) + tl.load(S + tl.load(I + TH) + i)
            )
            q = tl.load(I + INV).to(tl.float32, bitcast=True)
            w = tl.load(I + WIDTH).to(tl.float32, bitcast=True)
            start = tl.load(I + PT)
            size = tl.load(I + start)
            part = tl.load(I + start + 1 + i)
            mu = tl.load(I + start + N + (part + 1) * size, mask=start > 0, other=0).to(
                tl.float32, bitcast=True
            )
            mu = tl.where(start > 0, mu, tl.load(Table + 22 * p + 8))
            zero = g * 0.0
            if MODE == 0:
                lam = (zero, zero, zero)
            else:
                same = ok & (tl.load(Live + s) != 0)
                lam = (
                    tl.load(Old + 12 * s, same, 0.0),
                    tl.load(Old + 12 * s + 1, same, 0.0),
                    tl.load(Old + 12 * s + 2, same, 0.0),
                )
            if MODE == 3 or MODE == 4:
                gx, adj, m0, m1 = post(
                    n, dy, g, lam, tl.maximum(c, 1.0e-20), q, w, mu, load3(D, 3 * i, 1)
                )
                via = kt(Old, s, adj)
                for j in tl.static_range(3):
                    tl.atomic_add(
                        G + 3 * i + j, gx[j] - tl.where(same, via[j], 0.0), mask=ok
                    )
                tl.atomic_add(M, tl.sum(tl.where(ok, m0, 0.0)))
                tl.atomic_add(M + 1, tl.sum(tl.where(ok, m1, 0.0)))
            else:
                f = block(B, s, n, dy, g, lam, tl.maximum(c, 1.0e-20), q, w, mu, ok)
                for j in tl.static_range(3):
                    tl.store(State + PS * s + j, lam[j], ok)
                    tl.store(Rec + RS * s + j, lam[j], ok)
                    tl.atomic_add(G + 3 * i + j, f[j], mask=ok)
                    tl.atomic_add(R + 3 * i + j, lam[j], mask=ok)


from .cloth_forces import ClothForces


class Contact:
    def __init__(self, o, n):
        view = torch.from_dlpack
        w = o.integration
        co = o.contact
        h = co.history
        p = o.plane.data
        self.i = view(w.integers)
        self.s = view(w.scalars)
        assert (
            not co.area_enabled
            and co.predictor_flags is None
            and not int(self.i[0, Field.body_soft_contact_width])
        )
        assert self.i[0, Field.fb_inverse].view(torch.float32).item() > 0.0
        self.x = view(w.trial).view(-1, 3)
        self.N = len(self.x)
        self.n = n
        self.cap = h.rows.shape[1]
        self.metric = self.x.new_zeros(2)
        self.inputs = tuple(
            map(
                view,
                (
                    w.status,
                    h.rows,
                    h.keys,
                    h.state,
                    h.data,
                    co.compliance,
                    o.assembly.contact_inputs,
                ),
            )
        )
        self.plane = tuple(
            map(view, (p.table, p.active, p.state, p.compliance, p.recovered))
        )
        self.p = self.plane[1].shape[0]
        self.free = ClothForces(o, self.x)
        self.eq_seed = torch.zeros_like(self.x)
        self.g = torch.zeros_like(self.x)
        self.rhs = torch.zeros_like(self.x)
        self.B = self.x.new_zeros(self.cap, 12)
        self.old = self.x.new_zeros(self.cap, 20)
        self.keys = torch.empty_like(self.inputs[2])
        self.pb = self.x.new_zeros(self.p * self.N, 12)
        self.po = torch.zeros_like(self.pb)
        self.live = torch.zeros(self.p * self.N, device=self.x.device, dtype=torch.bool)
        assert all(t.is_contiguous() for t in (*self.inputs, *self.plane))
        assert not self.p or self.plane[4].shape[2] >= 3
        o.contact_recovery.calls = ()

    def apply(self, out, d, mode):
        if mode in (0, 2):
            self.free.force_only()
            out.copy_(-self.free.r)
            self.rhs.copy_(out)
        elif mode == 1:
            self.keys.fill_(-1)
        else:
            self.metric.zero_()
            out.zero_()
        mesh[(32,)](
            self.x,
            self.i,
            *self.inputs,
            self.B,
            self.old,
            self.keys,
            d,
            out,
            self.rhs,
            self.metric,
            self.cap,
            self.N,
            Field.fb_inverse,
            Field.mesh_width,
            mode,
        )
        if self.p:
            planes[(triton.cdiv(self.N, 128), self.p)](
                self.x,
                self.i,
                self.s,
                *self.plane,
                self.pb,
                self.po,
                self.live,
                d,
                out,
                self.rhs,
                self.metric,
                self.N,
                self.plane[2].shape[2],
                self.plane[4].shape[2],
                Field.fb_inverse,
                Field.plane_width,
                Field.collision_thickness,
                Field.old_q,
                Field.pair_table,
                mode,
            )


def natural_increment(d, ad, b):
    # Natural.lean: quad and residual. All three arguments have free DOFs only.
    return (d * (0.5 * ad - b)).sum(), ad - b


class Operator:
    requires_full_refresh = True

    def __init__(self, be, owners, n, train):
        self.contacts = {o: Contact(o, n) for o in owners}
        self.be = be
        from training.enjade_matrix import cloth_matrix_views

        self.views = {o: cloth_matrix_views(o.assembly.data) for o in owners}
        self.diag = {o: torch.from_dlpack(o.assembly.data.diagnostic) for o in owners}
        self.index = {o: i for i, o in enumerate(owners)}
        self.frozen = {}

    def probes(self, world, previous, mode):
        """Assemble once *before* the network, no PCG iteration or global inverse."""
        from training.enjade_matrix import apply_cloth_matrix_views as apply

        n = world.n
        actions = {}

        def prepare(owner):
            op = self.contacts[owner]
            packet = op.inputs[-1].clone()
            owner.pcg.initialize()
            owner.assembly()
            enabled = (self.diag[owner] == 0).all().int().reshape(1)
            op.inputs[-1].copy_(packet)
            av = apply(self.views[owner], previous[self.index[owner]], enabled)
            actions[owner] = (av, enabled)

        world.stage(prepare)
        av, enabled = [
            torch.stack(items) for items in zip(*(actions[o] for o in self.contacts))
        ]
        self.av = av
        self.enabled = enabled
        b = torch.stack(world.rhs)[:, :n]
        if mode == "inertia":
            factors = torch.stack(
                [
                    op.free.dt.square().view(1, 1) / op.free.mass[:n]
                    for op in self.contacts.values()
                ]
            )
            z = b * factors
        else:
            # enjade BSR inverse[:,0:3] stores the three columns of each local inverse.
            inv = torch.stack(
                [self.views[o][-1][: 3 * n, :3] for o in self.contacts]
            ).view(-1, n, 3, 3)
            z = (inv * b.unsqueeze(-2)).sum(-1)
        if mode == "action":
            full = torch.zeros_like(previous)
            full[:, :n] = z
            az = {}

            def probe(o):
                i = self.index[o]
                az[o] = apply(self.views[o], full[i], enabled[i])

            world.stage(probe)
            az = torch.stack([az[o] for o in self.contacts])[:, :n]
            defect = (inv * (b - az).unsqueeze(-2)).sum(-1)
            hist_action = (inv * av[:, :n].unsqueeze(-2)).sum(-1)
        else:
            defect = hist_action = torch.zeros_like(z)
        valid = enabled.flatten().bool()
        for v in (z, defect, hist_action):
            valid = valid & torch.isfinite(v).flatten(1).all(1)
        return tuple(
            t.index_select(0, world.sel) for t in (z, defect, hist_action)
        ), valid.index_select(0, world.sel)

    def before_trial(self, world, full, previous, direct):
        from .subspace import project
        from training.enjade_matrix import apply_cloth_matrix_views as apply

        av, enabled = self.av, self.enabled
        actions = {}

        def act(o):
            i = self.index[o]
            actions[o] = apply(self.views[o], full[i], enabled[i])

        world.stage(act)
        au = torch.stack([actions[o] for o in self.contacts])
        n = world.n
        b = torch.stack(world.rhs)[:, :n]
        u, v = full[:, :n], previous[:, :n]
        step, q, residual, alpha, beta, self.cache = project(
            u, v, au[:, :n], av[:, :n], b
        )
        if direct:
            step = u
            residual = au[:, :n] - b
            q = (step * (0.5 * au[:, :n] - b)).sum((1, 2))
        for i, owner in enumerate(self.contacts):
            self.frozen[owner] = (q.reshape(-1)[i], residual[i], enabled[i])
        world.alpha = alpha.flatten().index_select(0, world.sel)
        world.beta = beta.flatten().index_select(0, world.sel)
        world.proposal_rms = u.square().mean((1, 2)).sqrt().index_select(0, world.sel)
        world.moved_rms = step.square().mean((1, 2)).sqrt().index_select(0, world.sel)
        world.correction_rms = (
            (step - u).square().mean((1, 2)).sqrt().index_select(0, world.sel)
        )
        valid = (
            torch.isfinite(step).flatten(1).all(1)
            & enabled.flatten().bool()
            & ((self.cache[-3].flatten() > 0) | (b == 0).flatten(1).all(1))
        )
        if direct:
            valid = torch.isfinite(step).flatten(1).all(1) & enabled.flatten().bool()
        final = torch.zeros_like(full)
        final[:, :n] = torch.where(valid[:, None, None], step, 0.0)
        return final, valid.index_select(0, world.sel)

    def backward_step(self, world, g, penalty):
        from .subspace import pullback

        ordered = torch.zeros_like(g).index_copy_(0, world.sel, g)
        return pullback(self.cache, ordered, penalty).index_select(0, world.sel)

    def refresh(self, owners, mode=0):
        for o in owners:
            op = self.contacts[o]
            op.apply(self.be.outputs[o], op.x, mode)

    def recover(self, full):
        for op, d in zip(self.contacts.values(), full.unbind()):
            op.apply(op.g, d, 1)

    def score(self, world, post):
        sel = world.sel
        idx = world.idx

        def gather(a):
            return torch.stack(list(a)).index_select(0, sel).index_select(1, idx)

        r = -gather(op.rhs for op in self.contacts.values())

        # Differentiate only the post-trial SOC term through multiplier recovery.
        # Its equilibrium cotangent is zero. The frozen quadratic has its own VJP.
        def contact_score(owner):
            op = self.contacts[owner]
            op.apply(op.g, op.eq_seed, 3)

        world.stage(contact_score)
        proposals = [self.frozen[owner] for owner in self.contacts]
        q = torch.stack([item[0] for item in proposals]).index_select(0, sel)
        linear = torch.stack([item[1] for item in proposals]).index_select(0, sel)
        q = q.masked_fill(
            ~torch.cat([item[2] for item in proposals]).index_select(0, sel).bool(),
            float("nan"),
        )
        g = linear + gather(op.g for op in self.contacts.values())
        a, b = (
            torch.stack([op.metric for op in self.contacts.values()])
            .index_select(0, sel)
            .unbind(1)
        )
        return q + a + b, g, q, a, b, r
