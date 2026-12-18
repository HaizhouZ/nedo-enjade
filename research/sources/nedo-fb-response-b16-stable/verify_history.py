import math
import torch
from training.nedo_fb.model import DualHead
net=DualHead()
x=torch.randn(4,4,3)
net.next_scale=torch.tensor([[-10.,-10.,-19.]]*4)[:,None,:]
h=torch.randn(4,4,10)
ok=torch.tensor([True,True,True,False])
v=torch.tensor([1.,.5,0.,.25])
usual=net.commit(h,x,x,ok,None)
ls=net.commit(h,x,x,ok,None,alpha=v)
assert torch.equal(usual[0],ls[0])
assert torch.equal(ls[2:],h[2:])
torch.testing.assert_close(ls[1,:,6:9],(net.next_scale[1]+math.log(.5)).expand(4,3))
assert torch.equal(usual[1,:,6:9],net.next_scale[1].expand(4,3))
print('PASS')
