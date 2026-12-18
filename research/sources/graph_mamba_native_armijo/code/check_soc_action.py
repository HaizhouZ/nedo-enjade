"""Exercise both contact types, pinned vertices, invalid slots and CUDA graph replay."""
from types import SimpleNamespace as Box
import torch
from soc_action import add_contact_action
torch.manual_seed(317)
torch.set_default_device('cuda')
n,N,cap=833,901,1731
ops=[]
for i in range(8):
    p=i%3
    indices=torch.randint(-1,N,(cap,4),dtype=torch.int32)
    packet=torch.randn(cap,20)
    packet[:,:4]=indices.view(torch.float32)
    rows=torch.randperm(cap,dtype=torch.int32)
    rows[13]=-1
    c=torch.rand(cap)-.1
    inputs=(torch.tensor([0,cap-43],dtype=torch.int32),rows,None,None,None,c,packet)
    plane=(None,torch.randint(0,2,(p,N),dtype=torch.int32),None,torch.rand(p,N)-.1)
    ops.append(Box(p=p,n=n,N=N,cap=cap,inputs=inputs,plane=plane,B=torch.randn(cap,12),pb=torch.randn(p*N,12)))
d=torch.randn(8,N,3)
ad=torch.zeros_like(d)
enable=torch.ones(8,1,dtype=torch.int32)
def sym(a):
    k=a[...,3:].reshape(-1,3,3).double()
    return .5*(k+k.mT)
def reference(i,o):
    v=d[i,:n].double()
    status,rows,_,_,_,c,P=o.inputs
    s=rows[:int(status[1])].long()
    s=s[(s>=0)&(c[s]>0)]
    ids=P[s,:4].contiguous().view(torch.int32).long()
    w=P[s,4:8].double()*((ids>=0)&(ids<n))
    ids=ids.clamp(0,n-1)
    y=(v[ids]*w[...,None]).sum(1)
    z=(sym(o.B[s])@y[...,None]).squeeze(-1)
    out=torch.zeros_like(d[i],dtype=torch.float64)
    out.index_add_(0,ids.flatten(),(z[:,None,:]*w[...,None]).reshape(-1,3))
    if o.p:
        active=(o.plane[1]>0)&(o.plane[3]>0)
        k=sym(o.pb).view(o.p,N,3,3)
        out[:n]+=((k*active[...,None,None]).sum(0)[:n]@v[...,None]).squeeze(-1)
    return out*enable[i]
def apply():
    ad.zero_()
    for i,o in enumerate(ops):add_contact_action(o,d[i],ad[i],enable[i])
apply()
graph=torch.cuda.CUDAGraph()
with torch.cuda.graph(graph):apply()
for j in range(3):
    d.normal_()
    for o in ops:o.B.normal_();o.pb.normal_()
    enable.fill_(1);enable[j].zero_()
    graph.replay()
    a=torch.stack([reference(i,o) for i,o in enumerate(ops)])
    rel=((a-ad).norm()/a.norm()).item()
    assert rel<1.e-6 and not ad[j].count_nonzero() and not ad[:,n:].count_nonzero()
    print('replay',j,'relative L2',rel)
