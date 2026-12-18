import torch
from training.fb.m3 import M3
from training.fb.m3_fast import fused
torch.manual_seed(123)
m=M3().cuda()
for n in (32,2048):
 def rand(*s):return torch.randn(n,3,*s,device='cuda',requires_grad=True)
 args=[rand(32),rand(32),rand(4,4),rand(4,4),rand(),rand(),rand(),rand(32,4),rand(4,4),rand(32)]
 params=[*args,m.mimo_x,m.mimo_z,m.mimo_o,m.D]
 for read in (True,False):
  truth=m.update(*args)
  out=fused(m,*args,read)
  ix=0 if read else 1
  for a,b in zip(out[ix:],truth[ix:]):torch.testing.assert_close(a,b,atol=1e-5,rtol=2e-5)
  g=[torch.randn_like(a) for a in out[ix:]]
  use=params if read else [params[i] for i in (0,2,4,5,6,10)]
  r,s=[torch.autograd.grad(z[ix:],use,g) for z in (truth,out)]
  for j,(a,b) in enumerate(zip(r,s)):torch.testing.assert_close(a,b,atol=3e-4,rtol=3e-4)
  print(n,read,max(float((a-b).norm()/a.norm()) for a,b in zip(r,s)))
