"""Finite differences of the production trial score with recovered contact forces."""
from types import SimpleNamespace

import torch

from training.pair_contact import activate

activate()
from enjade.common.fields import Field
from soc import Contact, Operator


def fixture(channel):
    # A mesh witness between a free and a prescribed vertex, or the same
    # free vertex against a plane. Synthetic units keep float32 FD resolved.
    op = Contact.__new__(Contact)
    op.x = torch.tensor([[-.04, .03, -.015], [0., 0., 0.]], device="cuda")
    zeros = op.x.new_zeros
    ints = lambda shape: torch.zeros(shape, dtype=torch.int32, device="cuda")
    op.n, op.N, op.cap, op.p = 1, 2, 1, int(channel == "plane")
    op.i = ints((1, 256))
    for field, value in [(Field.fb_inverse, .3), (Field.mesh_width, .04), (Field.plane_width, .04)]:
        op.i.view(torch.float32)[0, field] = value
    op.i[0, Field.old_q] = 2
    op.s = zeros((1, 8))
    status, rows, keys = ints(4), ints(1), ints(2)
    status[1] = int(channel == "mesh")
    history, data, compliance, packet = zeros(8), zeros(16), zeros(1), zeros(20)
    history[4] = 1.
    compliance.fill_(.7)
    data[12] = .55
    packet[:4].view(torch.int32).copy_(ints(4).new_tensor([0, 1, -1, -1]))
    packet[4:6] = packet.new_tensor([1., -1.])
    op.inputs = (status, rows, keys, history, data, compliance, packet)
    table, active, plane_history = zeros((1,22)), ints((1,2)), zeros((1,2,4))
    table[0,0], table[0,8], active[0,0] = 1., .55, 1
    op.plane = (table, active, plane_history, zeros((1,2)).fill_(.7), zeros((1,2,3)))
    op.B, op.old, op.keys = zeros((1,12)), zeros((1,20)), keys.clone()
    op.pb, op.po = zeros((2,12)), zeros((2,12))
    op.live = op.x.new_zeros(2, dtype=torch.bool)
    op.metric, op.g, op.rhs = zeros(2), zeros((2,3)), zeros((2,3))

    class Bulk:
        r = zeros((2,3))
        value = zeros(())
        mass = op.x.new_ones((2,1))
        dt = op.x.new_ones(1)
        bias = zeros((2,3))
        def force_only(self):
            self.r.copy_(op.x + self.bias)
            self.value.copy_(.5 * op.x[0].square().sum())

    op.free = Bulk()
    op.eq_seed = torch.zeros_like(op.x)
    op.shell = SimpleNamespace(apply=lambda x, seed, out: None)
    world = SimpleNamespace(sel=ints(1).long(), idx=ints(1).long())
    operator = Operator.__new__(Operator)
    operator.contacts = {0:op}
    return op, world, operator
