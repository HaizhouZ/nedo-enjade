"""A private frozen enjade PCG system used only for loss evaluation."""
from copy import copy
import torch
from enjade.common import runtime as gpu
from training.enjade_matrix import cloth_matrix_views, apply_cloth_matrix_views


class FrozenMetric:
    fields = ('bounds','rows','unit_start','unit_size','metadata','coefficients','inverse','diagnostic','cache_control')

    def __init__(self, owner, n):
        self.owner, self.n = owner, n
        solver = self.solver = copy(owner.pcg)
        src = owner.assembly.data
        if src.bodies:
            raise ValueError('Expected pure cloth and prescribed geometry')
        dst = solver.assembly = copy(src)
        for key in (*self.fields,'rhs','solution'):
            setattr(dst,key,gpu.empty_like(getattr(src,key)))
        self.src = [torch.from_dlpack(getattr(src,k)) for k in self.fields]
        self.dst = [torch.from_dlpack(getattr(dst,k)) for k in self.fields]
        self.packet = torch.from_dlpack(owner.assembly.contact_inputs)
        solver.workspace=copy(owner.pcg.workspace)
        solver.workspace.residual=gpu.empty_like(owner.pcg.workspace.residual)
        solver.history=gpu.empty_like(owner.pcg.history)
        solver.soft_result=gpu.empty_like(owner.pcg.soft_result)
        solver._submit_solve=None
        solver.inner=100
        self.views=cloth_matrix_views(dst)
        self.rhs=torch.from_dlpack(dst.rhs).reshape(-1,3)
        self.result=torch.from_dlpack(solver.soft_result).reshape(-1,3)
        self.diag=torch.from_dlpack(dst.diagnostic)
        self.relative_error=self.rhs.new_zeros(())

    def freeze(self):
        packet=self.packet.clone()
        self.owner.pcg.initialize()
        self.owner.assembly()
        torch._foreach_copy_(self.dst,self.src)
        self.packet.copy_(packet)

    def solve(self,r):
        n=self.n
        x=torch.zeros_like(self.rhs)
        residual=r
        for _ in range(2):
            self.rhs.zero_()
            self.rhs[:n].copy_(residual)
            self.solver.history.zero_()
            self.result.zero_()
            self.solver._solve()
            x[:n].add_(self.result[:n])
            enabled=(self.diag==0).all().int().reshape(1)
            residual=r-apply_cloth_matrix_views(self.views,x,enabled)[:n]
        self.relative_error.copy_(residual.norm()/r.norm().clamp_min(1e-20))
        ok=(self.diag==0).all() & (self.relative_error<=1e-3)
        return torch.where(ok,x[:n],float('nan'))
