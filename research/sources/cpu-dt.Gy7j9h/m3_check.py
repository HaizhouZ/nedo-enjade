from m3_block import *
from typing import Optional
from pathlib import Path
import ast
torch.set_num_threads(1)
def reference(file,name):
    path=Path('m3')/file
    fn=next(x for x in ast.parse(path.read_text()).body if isinstance(x,ast.FunctionDef) and x.name==name)
    scope=dict(torch=torch,math=math,Optional=Optional)
    exec(compile(ast.Module([fn],[]),str(path),'exec'),scope)
    return scope[name]
rotate=reference('rot.py','apply_rotary_qk_inference_reference')
update=reference('step.py','selective_state_update_fused_ref_v2')
heavy=reference('official.py','heavy_tail_activation')
torch.manual_seed(7)
m=M3()
x=torch.randn(12,11,96,requires_grad=True)
a=torch.zeros(11,3,1);h=torch.zeros(11,3,32,4);k=torch.zeros(11,1,3,4);v=torch.zeros(11,3,32)
ones=torch.ones(1,3,32)
ys=[];refs=[]
for t in x:
    ys.append(m(t))
    z,u,B,C,d,A,l,ang=m.inp(t).split([96,96,4,4,3,3,3,1],-1)
    d=F.softplus(d+m.dt_bias)
    C,B,a=rotate(m.cn(C)[:,None,None].expand(-1,1,3,-1),m.bn(B)[:,None,None].expand(-1,1,3,-1),a,ang[:,None].expand(-1,3,-1),d,m.C_bias,m.B_bias)
    u=u.reshape(-1,3,32)
    y,h=update(h,(-heavy(A)).clamp_max(-1e-4),B,C,ones,u,ones,z.reshape_as(u),d,k,v,l.sigmoid(),m.D,ones)
    refs.append(m.out(y.flatten(1)));k=B;v=u
out=torch.stack(ys);ref=torch.stack(refs)
up=torch.randn_like(ref)
def grads(y):
    return torch.cat([g.flatten() for g in torch.autograd.grad(y,[x,*m.parameters()],up)])
for name,p,q in [('out',out,ref),('state',m.h[1],h),('grads',grads(out),grads(ref))]:
    torch.testing.assert_close(p,q,atol=2e-5,rtol=1e-4)
    print(name,(p-q).detach().abs().max().item(),float(((p-q).norm()/q.norm()).detach()))
assert not torch.cuda.is_initialized()
