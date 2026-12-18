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


def check(channel, slip):
    op, world, operator = fixture(channel)
    start = op.x.clone()
    start[0,1] = slip
    step = start.new_tensor([[.013, -.007, .019], [0., 0., 0.]])
    incoming = start.new_tensor([.9, -.12, .02])

    def evaluate(d, freeze_recovery=False):
        op.x.copy_(start)
        op.inputs[3][:3].copy_(incoming)
        op.plane[2][0,0,:3].copy_(incoming)
        op.apply(op.g, d, 1)
        op.x.add_(d)
        op.apply(op.g, op.x, 2)
        if freeze_recovery:
            op.old[:,8:17].zero_()
            op.po[:,3:].zero_()
        loss, grad, equilibrium, normal, tangent, residual = operator.score(world, None)
        torch.testing.assert_close(loss, equilibrium+normal+tangent, rtol=0, atol=0)
        torch.testing.assert_close(equilibrium, .5 * residual.square().sum((1,2)))
        assert (residual[0,0]-op.free.r[0]).norm().item() > .01
        return loss.item(), grad[0,0].clone()

    _, grad = evaluate(step)
    _, frozen = evaluate(step, True)
    eps = 1.e-4
    fd = torch.empty_like(grad)
    for axis in range(3):
        offset = torch.zeros_like(step)
        offset[0,axis] = eps
        fd[axis] = (evaluate(step+offset)[0]-evaluate(step-offset)[0])/(2*eps)
    relative = ((fd-grad).norm()/grad.norm()).item()
    recovery = (frozen-grad).norm().item()
    print(channel, 'initial_slip', slip, 'FD_relative', relative, 'recovery_VJP_norm', recovery, flush=True)
    assert relative < 2.e-3 and recovery > 1.e-5


def check_loaded_equilibrium(channel):
    op, world, operator = fixture(channel)
    # Exactly representable hard-branch fixture: gap=-width, lambda=1, J=1.
    op.x.zero_()
    op.x[0,0] = -1/32
    op.i.view(torch.float32)[0,Field.fb_inverse] = .5
    for field in (Field.mesh_width,Field.plane_width):
        op.i.view(torch.float32)[0,field] = 1/32
    op.inputs[5].fill_(.5)
    op.plane[3].fill_(.5)
    op.inputs[3][:3].copy_(op.x.new_tensor([1.,0.,0.]))
    op.plane[2][0,0,:3].copy_(op.x.new_tensor([1.,0.,0.]))
    op.apply(op.g,torch.zeros_like(op.x),1)
    for bulk in (1.,0.):
        op.free.bias[0,0]=bulk+1/32
        op.apply(op.g,op.x,2)
        loss,g,eq,a,b,r=operator.score(world,None)
        expected=bulk-1.
        torch.testing.assert_close(r[0,0],op.x.new_tensor([expected,0.,0.]))
        torch.testing.assert_close(a+b,torch.zeros_like(a),atol=1.e-12,rtol=0)
        torch.testing.assert_close(loss,op.x.new_tensor([.5*expected**2]))
        torch.testing.assert_close(g[0,0],op.x.new_tensor([5.*expected,0.,0.]))
        print(channel,'loaded: bulk',bulk,'equilibrium',r[0,0,0].item(),
              'merit',loss.item(),'gradient',g[0,0,0].item(),flush=True)


if __name__ == '__main__':
    for channel in ('mesh','plane'):
        check_loaded_equilibrium(channel)
        for slip in (.03,.28):
            check(channel,slip)
