"""CPU identifiability test only. No training and no access to A in the network."""

import torch
from torch import nn


class SecantGraph(nn.Module):
    """Shared update on a two-site graph, one displacement component per site."""

    def __init__(self, width=12):
        super().__init__()
        self.cell = nn.GRUCell(4, width)
        self.readout = nn.Linear(width, 2)

    def observe(self, memory, s, y, reset=False):
        pair = torch.stack((s, y), -1)
        x = torch.cat((pair, pair.flip(1)), -1)
        return self.cell(
            x.flatten(0, 1),
            (torch.zeros_like(memory) if reset else memory).flatten(0, 1),
        ).view_as(memory)

    def apply_step(self, memory, gradient):
        local, neighbor = self.readout(memory).unbind(-1)
        return -(local * gradient + neighbor * gradient.flip(1))


@torch.no_grad()
def check():
    torch.manual_seed(317)
    model = SecantGraph().double()
    # Both systems share the same first column, including nonzero off-diagonal coupling.
    A = torch.tensor(
        [[[2.0, 1.0], [1.0, 1.5]], [[2.0, 1.0], [1.0, 10.5]]], dtype=torch.double
    )
    g0 = A.new_tensor([[2.0, 2.0]]).expand(2, -1)
    g = g0
    observations = []
    for _ in range(2):
        s = A.new_tensor([[-0.5, 0.0]]).expand(2, -1)
        new = g + (A @ s.unsqueeze(-1)).squeeze(-1)
        observations.append((s, new - g))
        g = new
    optimal = torch.linalg.solve(A, -g.unsqueeze(-1)).squeeze(-1)
    torch.testing.assert_close(optimal, A.new_tensor([[0.5, -1.0], [0.05, -0.1]]))
    print("gradient", g.tolist(), "exact steps", optimal.tolist())
    for reset in (False, True):
        h = A.new_zeros((2, 2, 12))
        for s, y in observations:
            h = model.observe(h, s, y, reset)
        u = model.apply_step(h, g)
        torch.testing.assert_close(u[0], u[1])
        torch.testing.assert_close(model.apply_step(h, 2 * g), 2 * u)
        print(
            "reset", reset, "difference between proposals", float((u[0] - u[1]).norm())
        )
    # A new probe with a second-coordinate component disambiguates the matrices.
    y = A @ A.new_tensor([0.0, -1.0])
    assert not torch.equal(y[0], y[1])
    print("additional response", y.tolist())


if __name__ == "__main__":
    check()
