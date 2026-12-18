"""Use enjade's native trial Armijo test on a NeDO proposal. No PCG iterations."""
import torch
from training.enjade_matrix import cloth_matrix_views,apply_cloth_matrix_views

class NativeSearch:
    def __init__(self,o,probe):
        self.line=o.linesearch
        assert self.line is not None and self.line.work.shape[1]==10
        o.linesearch=None  # finish_outer must not rescale the recovered proposal
        self.o=o
        self.probe=probe
        self.stats=torch.from_dlpack(self.line.stats)
        self.direction=torch.from_dlpack(self.line.direction).view(-1,3)
        self.views=cloth_matrix_views(o.assembly.data)
        self.rhs=torch.from_dlpack(o.assembly.data.rhs).view(-1,3)
        self.residual=torch.from_dlpack(o.assembly.data.residual).view(-1,3)
        self.pkt=torch.from_dlpack(o.assembly.contact_inputs)
        self.diag=torch.from_dlpack(o.assembly.data.diagnostic)
        self.err=self.stats.new_zeros(1)
        self.steps=self.stats.new_zeros(10)
        self.alphas=self.stats.new_tensor([1, .5,.25,.125,.0625,.03125,.015625,.0078125,.00390625,0])
        assert probe.assembly_scratch and self.direction.shape==self.rhs.shape
    def __call__(self,full):
        o=self.o
        # Native work uses native local FB contact compensation. Populate the
        # corresponding scalar products with b and b-Hd for this direction.
        pkt=self.pkt.clone()
        for buf,init in self.probe.assembly_scratch:buf.copy_(init)
        o.contact.history.order_rank.fill_(-1)
        o.contact.history.control[0,3:4].fill_(1)
        for f in o.assembly.refresh:f()
        o.pcg.initialize()
        o.assembly()
        self.orig=pkt
        native=self.rhs.clone()
        self.rhs[:self.bnet.shape[0]].copy_(self.bnet)
        self.b=self.rhs.clone()
        o.pcg.history.zero_()
        o._reset_predictor(False)
        o.pcg.solve()
        self.ref=self.direction.clone()
        self.hb=apply_cloth_matrix_views(self.views,self.ref,(self.diag==0).all().int().view(1))
        self.rhs.copy_(native)
        o.pcg.history.zero_()
        o.pcg.solve()
        self.line()
        self.lsp=self.direction.clone()
        self.pa=self.stats[0,0].clone()
        self.direction.copy_(full[0])
        hd=apply_cloth_matrix_views(self.views,self.direction,(self.diag==0).all().int().view(1))
        self.residual.copy_(self.rhs-hd)
        self.line()
        alpha=self.stats[0,0]
        self.steps.add_((alpha==self.alphas).to(alpha.dtype))
        self.err.copy_(torch.maximum(self.err,(self.direction-full[0]*alpha.float()).abs().max()))
        self.accepted=self.direction.clone()
        self.ha=hd*alpha.float()
        self.pkt.copy_(pkt)
        return self.direction.clone().unsqueeze(0)
    def report(self):
        print('native alpha counts 1..1/256,0',self.steps.tolist(),'max step mismatch',self.err.item(),flush=True)
        assert self.err.item()<1e-8 and self.steps.sum().item()>0
