@cute.jit
def embedded_tangent(normal, slip, mu, load, tf, h=None):
    # Negative of official friction_work's slip gradient with frozen normal load.
    # epsilon is 0.01 m/s times the (constant) 1/300 s training timestep.
    t = cute.make_rmem_tensor((3,), cutlass.Float32)
    ns = dot(normal, slip)
    for k in cutlass.range_constexpr(3):
        t[k] = slip[k] - ns * normal[k]
    r = cute.math.sqrt(dot(t, t))
    eps = cutlass.Float32(0.01 / 300.0)
    R = mu * max(load, 0.0)
    z = min(r / eps, 1.0)
    kt = R * (2.0 - z) / max(r, eps)
    kr = 2.0 * R * (1.0 - z) / eps
    err = dot(t, normal)
    for k in cutlass.range_constexpr(3):
        tf[k] = -kt * (t[k] - err * normal[k])
        if cutlass.const_expr(h is not None):
            for j in cutlass.range_constexpr(3):
                eye = cutlass.Float32(1.0 if k == j else 0.0)
                h[k,j] = kt * (eye - normal[k]*normal[j]) + (kr - kt) * t[k] * t[j] / max(r*r, 1.e-30)


@cute.jit
def embedded_writeback(normal, slip, mu, load, force):
    ft = cute.make_rmem_tensor((3,), cutlass.Float32)
    embedded_tangent(normal, slip, mu, load, ft)
    for k in cutlass.range_constexpr(3):
        force[k] = load * normal[k] + ft[k]
