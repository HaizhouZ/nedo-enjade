"""enjade trial Armijo on NeDO proposals. Shares the existing cloth assembly."""
import torch
from enjade.solver.dual_state_step import TrialLineSearchAlgo

class NativeSearch:
    def __init__(self, sample):
        o = sample.owner
        assert o.linesearch is None  # avoid a second search inside advance()
        w = sample.probe.world
        co = o.contact
        self.line = TrialLineSearchAlgo(
            w.model, o.assembly.data, o.pcg.soft_result, co.mesh_contacts,
            o.integration, co.history, o.assembly.contact_inputs, o.plane.data,
            None, None, o.assembly.local, w.initial_dt,
            contact_compliance=co.compliance, contact_tangent_compliance=co.tangent_compliance,
            contact_area_weight=co.area_weight, integral=False)
        self.stats = torch.from_dlpack(self.line.stats)
        self.direction = torch.from_dlpack(self.line.direction).view(-1,3)
        self.rhs = torch.from_dlpack(o.assembly.data.rhs).view(-1,3)
        self.residual = torch.from_dlpack(o.assembly.data.residual).view(-1,3)
        assert self.line.work.shape[1] == 10 and self.direction.shape == self.rhs.shape

    def apply(self, d, bulk_ad, alpha):
        self.direction.copy_(d)
        torch.sub(self.rhs, bulk_ad, out=self.residual)
        self.line()
        alpha.copy_(self.stats[0,0])
        d.copy_(self.direction)
        bulk_ad.mul_(alpha)
