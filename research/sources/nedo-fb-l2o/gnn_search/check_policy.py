"""GraphUpdate integration and adversarial tests. CPU, no training."""

from audit import Graph, GraphUpdate, torch


def run():
    worst = 0.0
    vjp = 0.0
    growth = 0.0
    step_hist = 0.0
    force_hist = 0.0
    # Probe all 1024 valid corners, as well as shared free parameters.
    for swap in [True, False]:
        net = GraphUpdate(swap)
        n = 17
        A = torch.triu((torch.rand(n, n) < 0.14).double(), 1)
        A[0, 1:] = 1.0
        A = A + A.T
        A[-1] = 0
        A[:, -1] = 0
        g = Graph(*A.nonzero(as_tuple=True), n)
        k = torch.rand(1, n, 3)
        k[:, 0, -1] = 0.0
        args = {
            "gradient": torch.randn(1, n, 3),
            "history": torch.randn(1, n, 6),
            "q": k,
            "graph": g,
            "root": g.d.sqrt(),
            "pinned": torch.zeros(n, dtype=torch.bool),
        }
        one = net(**args)
        grad = args["gradient"]
        h, d = args["history"].chunk(2, -1)
        for l, e in [(1, 2.0), (13.0, 0.1), (0.01, 1.0), (1.0, 1e-10), (1e-6, 1e12)]:
            other = net(
                **dict(
                    args,
                    gradient=grad * e / l,
                    history=torch.cat((h * e / l, d * l), -1),
                    q=k * e / l**2,
                )
            )
            worst = max(
                worst, float(((other - one * l).norm() / (l * one.norm())).detach())
            )
        # memory is written only for accepted proposals from the same frame
        mem = args["history"]
        t = torch.tensor([True])
        f = ~t
        assert torch.equal(net.commit(mem, grad, d, f, args["pinned"]), mem)
        assert torch.equal(
            net.commit(mem, grad, d, t, args["pinned"]), torch.cat((-grad, d), -1)
        )
        assert torch.count_nonzero(net.commit(mem, grad, d, t, args["pinned"], t)) == 0

        def inp(x, args=args):
            return dict(args, gradient=x)

        weights = (
            torch.arange(1024)[:, None]
            .bitwise_right_shift(torch.arange(10))
            .bitwise_and(1)
        )
        w = (weights.double() * 2 - 1) / 96
        w[:, :3] = w[:, :3] * 2 + 1 / 12
        for _ in range(24):
            dx = torch.randn_like(grad)
            old, r = net.design(**args)
            new, _ = net.design(**inp(grad - dx * r))

            def calc(delta, w=w, dx=dx):
                return (
                    (
                        (w @ delta[0].transpose(-1, -2).reshape(-1, 10).T).norm(dim=-1)
                        / dx.norm()
                    )
                    .max()
                    .item()
                )

            q = w @ (new - old)[0].transpose(-1, -2).reshape(-1, 10).T
            growth = max(
                growth, float((q - dx.flatten() / 12).norm(dim=1).max() / dx.norm())
            )
            mh, _ = net.design(**dict(args, history=torch.cat((h + dx * r, d), -1)))
            ms, _ = net.design(**dict(args, history=torch.cat((h, d + dx / r), -1)))
            step_hist = max(step_hist, calc(ms - old))
            force_hist = max(force_hist, calc(mh - old))
        # Check vector-Jacobian products without updating any parameter.
        bat = 3
        block = torch.block_diag(*([A] * bat))
        bg = Graph(*block.nonzero(as_tuple=True), bat * n)
        batch = {
            "q": k.repeat(bat, 1, 1),
            "gradient": torch.randn(bat, n, 3),
            "history": torch.randn(bat, n, 6),
            "graph": bg,
            "root": bg.d.sqrt(),
            "pinned": args["pinned"],
        }
        d, views = net(**batch, trace=True)
        seed = torch.randn_like(d)
        (got,) = torch.autograd.grad(d, views, seed)
        for j in range(bat):
            dj = net(
                **dict(
                    args,
                    gradient=batch["gradient"][j : j + 1],
                    history=batch["history"][j : j + 1],
                )
            )
            (serial,) = torch.autograd.grad(dj, net.weight, seed[j : j + 1])
            vjp = max(vjp, float((got[j] - serial).abs().max()))
        # Absolute force response at a single free vertex with arbitrary fixed histories
        v = torch.zeros_like(grad)
        v[0, 4, 1] = 1
        dy = (net(**inp(grad - v * r)) - one) * r
        assert 1 / 24 <= dy[0, 4, 1] <= 1 / 8
        # All channels are unobservable when b=0. Force disturbances need not be zero.
        zero = net(**inp(grad * 0))
        assert torch.equal(zero, torch.zeros_like(one))
    print(
        "units rel error",
        worst,
        "batch VJP abs error",
        vjp,
        "corner disk error",
        growth,
        "history sensitivity",
        step_hist,
        force_hist,
    )
    assert (
        vjp < 1e-13
        and worst < 1e-13
        and growth < 1 / 24
        and max(force_hist, step_hist) < 1 / 192
    )
    assert min(force_hist, step_hist) > 0


if __name__ == "__main__":
    run()
