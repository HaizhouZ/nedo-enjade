"""Frozen contact action at the incoming SOC-FB presolve, in free coordinates."""
import triton
import triton.language as tl


@triton.jit
def _sym(B, slot, x, y, z, live):
    # block() stores -d(force)/d(relative displacement) by column.
    p = B + 12 * slot + 3
    xx = tl.load(p, live, 0.)
    yy = tl.load(p + 4, live, 0.)
    zz = tl.load(p + 8, live, 0.)
    xy = .5 * (tl.load(p + 1, live, 0.) + tl.load(p + 3, live, 0.))
    yz = .5 * (tl.load(p + 5, live, 0.) + tl.load(p + 7, live, 0.))
    xz = .5 * (tl.load(p + 2, live, 0.) + tl.load(p + 6, live, 0.))
    return xx*x + xy*y + xz*z, xy*x + yy*y + yz*z, xz*x + yz*y + zz*z


@triton.jit
def _mesh(Status, Rows, C, P, B, D, Ad, Enabled, cap, n, BLOCK: tl.constexpr):
    count = tl.minimum(tl.load(Status+1), cap)
    if tl.load(Enabled) != 0:
        for base in range(tl.program_id(0)*BLOCK, count, tl.num_programs(0)*BLOCK):
            i = base + tl.arange(0, BLOCK)
            s = tl.load(Rows+i, i<count, -1)
            live = (s>=0) & (s<cap)
            live = live & (tl.load(C+s, live, 0.)>0.)
            x = tl.full((BLOCK,), 0., tl.float32)
            y = tl.full((BLOCK,), 0., tl.float32)
            z = tl.full((BLOCK,), 0., tl.float32)
            for j in tl.static_range(4):
                v = tl.load(P+20*s+j, live, 0.).to(tl.int32, bitcast=True)
                free = live & (v>=0) & (v<n)
                w = tl.load(P+20*s+4+j, free, 0.)
                x += w*tl.load(D+3*v, free, 0.)
                y += w*tl.load(D+3*v+1, free, 0.)
                z += w*tl.load(D+3*v+2, free, 0.)
            f = _sym(B,s,x,y,z,live)
            for j in tl.static_range(4):
                v = tl.load(P+20*s+j, live, 0.).to(tl.int32, bitcast=True)
                free = live & (v>=0) & (v<n)
                w = tl.load(P+20*s+4+j, free, 0.)
                for a in tl.static_range(3):
                    tl.atomic_add(Ad+3*v+a, w*f[a], mask=free & (w!=0.))


@triton.jit
def _planes(Active, C, B, D, Ad, Enabled, N, n, count: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0)*BLOCK + tl.arange(0, BLOCK)
    ok = (i<n) & (tl.load(Enabled)!=0)
    x = tl.load(D+3*i, ok, 0.)
    y = tl.load(D+3*i+1, ok, 0.)
    z = tl.load(D+3*i+2, ok, 0.)
    for j in tl.static_range(count):
        s = j*N+i
        live = ok & (tl.load(Active+s, ok, 0)!=0) & (tl.load(C+s, ok, 0.)>0.)
        f = _sym(B,s,x,y,z,live)
        for a in tl.static_range(3):
            ptr = Ad+3*i+a
            tl.store(ptr, tl.load(ptr, live, 0.) + f[a], live)


def add_action(op, d, ad, enabled):
    # Called before recovery, which replaces the cached blocks with trial blocks.
    assert d.is_contiguous() and ad.is_contiguous()
    status, rows, _, _, _, compliance, packet = op.inputs
    _mesh[(32,)](status, rows, compliance, packet, op.B, d, ad, enabled, op.cap, op.n, 128)
    if op.p:
        _planes[(triton.cdiv(op.n,128),)](op.plane[1], op.plane[3], op.pb, d, ad,
                                          enabled, op.N, op.n, op.p, 128)
    return ad
