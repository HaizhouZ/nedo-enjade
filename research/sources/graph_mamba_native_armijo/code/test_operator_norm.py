import importlib.util,torch
from pathlib import Path
from graph_policy import GraphPolicy
from triton_graph import SymmetricTritonGraph
from operator_norm import value_norm
root=Path('../graph_mamba_soc_curvature')
spec=importlib.util.spec_from_file_location('reference_graph_policy',root/'code/graph_policy.py')
ref=importlib.util.module_from_spec(spec);spec.loader.exec_module(ref)
torch.manual_seed(317)
b,n=8,97
ref_net=ref.GraphPolicy('mamba-row-soc').cuda()
net=GraphPolicy('mamba-row-soc').cuda()
net.load_state_dict(ref_net.state_dict())
D=torch.rand(b,n,3,device='cuda')+.1
r,old,dx,g=[torch.randn_like(D) for _ in range(4)]
memory=[torch.randn_like(t) for t in net.empty(b,n,r)]
i=torch.arange(n,device='cuda')
edges=torch.stack((i,i.roll(1)))
edges=torch.cat((edges,edges.flip(0)),1)
graph=SymmetricTritonGraph.build(torch.cat([edges+j*n for j in range(b)],1),n*b)
def call(network):return network(r,old,dx,D,graph,memory)
def apply():
    y,h=call(net)
    v=torch.cat([p.flatten() for p in torch.autograd.grad(y,tuple(net.parameters()),g)])
    return y,h,v
apply()
cg=torch.cuda.CUDAGraph()
with torch.cuda.graph(cg):y,h,v=apply()
previous=None
for j in range(4):
    if j==1:
        scales=r.new_tensor([1/128,1/32,1/8,1/2,2,8,32,128])
        for t in [r,old,dx,*memory]:t.mul_(scales.reshape(b,*([1]*(t.ndim-1))))
    if j==2:
        for t in [r,old,dx,*memory]:t[0].zero_()
        g[1].zero_();r[2].zero_()
    if j==3:
        for t in [r,old,dx,*memory]:t.zero_()
    cg.replay()
    z,h2=call(ref_net)
    assert torch.equal(z,y) and all(torch.equal(s,t) for s,t in zip(h,h2))
    # Compute the reference one sample at a time with the archived model.
    a=(torch.cat([x.flatten(1).double() for x in [r*D.rsqrt(),*memory]],1)).norm(dim=1)
    acc=0
    for k in range(b):
        if a[k]==0:continue
        gi=torch.zeros_like(g);gi[k]=g[k]
        acc=acc+torch.cat([p.flatten() for p in torch.autograd.grad(z,tuple(ref_net.parameters()),gi,retain_graph=True)]).double()/a[k]
    if j==3:
        assert v.count_nonzero()==0 and y.count_nonzero()==0
        print('zero input PASS');continue
    err=(v-acc).norm()/acc.norm()
    assert err<2.e-5,err
    if j==1:torch.testing.assert_close(v,previous,rtol=1e-5,atol=1e-8)
    print('replay',j,'identical forward and memory, batch gradient rel.',float(err))
    previous=v.clone()
