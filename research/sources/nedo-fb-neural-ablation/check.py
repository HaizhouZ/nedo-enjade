from training.nedo_fb.policy import Policy, build_graph
from reference import NeuralUpdate, Memory, graph_for
import torch, os

torch.manual_seed(317)
p = Policy().cuda()
ref = NeuralUpdate(force_unit=100.0).cuda()
B, N = 3, 249
z = torch.randn(B, N, 9, device="cuda")
g, h, s = z.split(3, -1)
g = g * 40
s = s * 0.0001
pin = torch.arange(N, device="cuda") % 17 == 0
e = torch.randint(N - 1, (2, 714), device="cuda")
graph = build_graph(e, N)
rg = graph_for(e, N)
q = torch.rand_like(g) * p.units


def extend(v):
    return (
        torch.cat((v[:, :12], v.new_zeros(len(v), 6), v[:, 12:]), 1)
        if v.ndim == 2 and v.size(1) in (12, 13)
        else v
    )


with torch.no_grad():
    p.vector.weight.normal_(0, 0.03)
    if p.physics:
        for m in [p.edge, p.encode]:
            m.weight[:, 12:18].normal_(0, 0.1)
    for m, r in zip(p.parameters(), ref.parameters()):
        r.copy_(extend(m))
r = ref(gradient=g, history=Memory(h, s), q=q / p.units * 1e6, pinned=pin, graph=rg)
out, views = p(
    gradient=g, history=torch.cat((h, s), -1), q=q, graph=graph, pinned=pin, trace=True
)
up = torch.randn_like(out)


def err(a, b):
    a, b = a.detach(), b.detach()
    return float((a - b).norm() / b.norm()), float(
        torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0)
    )


print("forward", err(out, r))
assert err(out, r)[0] < 0.02
grad = torch.autograd.grad(out, views, up)
for i in range(B):
    v = torch.autograd.grad(r[i], tuple(ref.parameters()), up[i], retain_graph=True)
    if not p.physics:
        v = [
            torch.cat((x[:, :12], x[:, 18:]), 1)
            if x.ndim == 2 and x.size(1) in (18, 19)
            else x
            for x in v
        ]
    print(i, [err(a[i], b) for a, b in zip(grad, v)])
    assert all(err(a[i], b)[0] < 0.02 for a, b in zip(grad, v))
