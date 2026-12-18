import torch
import sys
from training.nedo_fb.model import History, build_model, load_eval


class Triangle:
    def neighbor_mean(self, x):
        y = x.view(-1, 3, x.shape[-1])
        return ((y.roll(1, 1) + y.roll(-1, 1)) * 0.5).flatten(0, 1)


torch.manual_seed(11)
if len(sys.argv) > 1:
    net, _ = load_eval(sys.argv[1], "cpu")
else:
    net = build_model("cpu").eval()
    with torch.no_grad():
        net.direction_head[-1].weight.normal_(0, 0.1)
        net.direction_head[-1].bias.normal_()
z, old, v, w, av = torch.randn(5, 2, 3, 3) * 1.0e-4


def move(z, old, v, w, av):
    return net(
        reference=z,
        defect=w,
        action=av,
        history=History(old, v),
        pinned=torch.zeros(3, dtype=torch.bool),
        graph=Triangle(),
    )[0]


with torch.no_grad():
    for history in [False, True]:
        inputs = (z, old * history, v * history, w, av * history)
        ref = move(*inputs)
        for c in [2**-20, 2**-10, 17, 2**10]:
            val = move(*(x * c for x in inputs))
            torch.testing.assert_close(val / c, ref, rtol=1e-5, atol=1e-10)
        assert (
            move(z * 0, inputs[1], inputs[2], w * 0, inputs[4]).count_nonzero().item()
            == 0
        )
        batch = move(*(x[:1] for x in inputs))
        torch.testing.assert_close(batch, ref[:1], atol=1e-9, rtol=1e-5)
        print("scale, exact zero and batch isolation OK, history=", history)
