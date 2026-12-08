import unittest
import torch
from training.smcg_step import projected_basis, projected_step, raw_basis, raw_projected_step
from training.smcg_head import VertexHead, label, raw_teacher_columns


class RawBasisTest(unittest.TestCase):
    def test_same_step_and_vjp(self):
        rng = torch.Generator().manual_seed(7)
        def rand(*shape):
            return torch.randn(*shape, generator=rng, dtype=torch.float64)
        d = rand(4, 6, 3).requires_grad_()
        s = rand(*d.shape) * 1e-4
        s[0] = 0
        s[1] = d[1].detach() * 0.03
        g, cot = rand(*d.shape), rand(*d.shape)
        a = rand(4, 18, 18)
        a = a.mT @ a + torch.eye(18)
        def action(x):
            return (a @ x.flatten(1).unsqueeze(-1)).view_as(d).detach()
        def run(basis, solve):
            u, v, second = basis(d, s)
            step = solve(u, v, second, g, action(u), action(v))
            return step, torch.autograd.grad(step, d, cot)[0]
        old = run(projected_basis, projected_step)
        new = run(raw_basis, raw_projected_step)
        for x, y in zip(old, new):
            torch.testing.assert_close(x, y, atol=1e-10, rtol=1e-9)

    def test_zero_collinear_and_tiny(self):
        d = torch.tensor([[[0.,0.,0.]], [[1.,0.,0.]], [[1e-7,0.,0.]]], requires_grad=True)
        s = torch.tensor([[[0.,1.,0.]], [[1.,1e-6,0.]], [[0.,0.,0.]]])
        x,y,second = raw_basis(d,s)
        self.assertFalse(second.any())
        torch.testing.assert_close(x,d)
        z = raw_projected_step(x,y,second,-torch.ones_like(d),x,y)
        self.assertTrue(torch.isfinite(z).all())
        self.assertEqual(z[0].abs().sum(),0)
        z.sum().backward()
        self.assertTrue(torch.isfinite(d.grad).all())
        self.assertGreater(d.grad[2,0,1],1e6)

    def test_vertex_teacher_and_prediction(self):
        torch.manual_seed(42)
        d,s = torch.randn(2,10,3)*0.01,torch.randn(2,10,3)*1e-5
        s[0].zero_()
        diag = torch.rand_like(d)+1
        hidden, force = torch.randn(2,10,12),torch.randn_like(d)
        head = VertexHead(12)
        old = projected_basis(d,s)
        new = raw_basis(d,s)
        ref = head.solve(*old,force,diag,hidden)
        dx = head.solve_raw(*new,force,diag,hidden)
        torch.testing.assert_close(dx,ref,atol=1e-6,rtol=1e-5)
        t,at = raw_teacher_columns(new[0],new[1],diag*d,diag*new[1])
        flags = torch.ones(2,dtype=torch.bool)
        rows = label(d,t,force,diag,None,flags,diag*d,at,hidden.mean(1))
        self.assertEqual(rows[:,-9].tolist(),[0.,1.])
        self.assertTrue(torch.isfinite(rows).all())
