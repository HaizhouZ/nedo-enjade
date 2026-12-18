"""Numerical control for the mesh-only sphere. Only accumulate vertex forces in float64."""
import soc,torch
from enjade.common.fields import Field
def install(op):
    assert not op.p
    original=op.apply
    g64=torch.empty_like(op.rhs,dtype=torch.float64)
    r64=torch.empty_like(g64)
    def apply(out,d,mode):
        if mode not in (0,2):return original(out,d,mode)
        op.free.force_only()
        g64.copy_(-op.free.r)
        r64.copy_(g64)
        soc.mesh[(32,)](op.x,op.i,*op.inputs,op.B,op.old,op.keys,d,g64,r64,op.metric,op.cap,op.N,Field.fb_inverse,Field.mesh_width,mode)
        out.copy_(g64);op.rhs.copy_(r64)
    op.apply=apply
    return original
