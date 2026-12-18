"""Check scale laws, frame reset, one-hop aggregation and parameter VJPs."""
from pathlib import Path
import sys,torch
from graph_policy import GraphPolicy,Rollout
from nedo.nn.network import MeshGraph
from triton_graph import SymmetricTritonGraph

torch.manual_seed(10)
def verify(path):
    ck=torch.load(path,map_location='cpu',weights_only=True)
    model=ck['graph_model']
    net=GraphPolicy(model)
    net.load_state_dict(ck['network'])
    net=net.cuda()
    b,n=2,41
    edges=torch.arange(n,device='cuda')
    edges=torch.stack([edges,edges.roll(1)])
    edges=torch.cat([edges,edges.flip(0)],1)
    def make(e,cls=SymmetricTritonGraph):
        return cls.build(torch.cat([e,e+n],1),2*n)
    graph=make(edges)
    r=torch.randn(3,b,n,3,device='cuda')
    a=torch.rand(b,n,3,device='cuda')*10+.1
    def steps(load,a,graph):
        old=dx=torch.zeros_like(load[0])
        state=net.empty(b,n,old)
        results=[]
        for v in load:
            dx,state=net(v,old,dx,a,graph,state)
            old=v
            results.append(dx)
        return torch.stack(results)
    def compare(x,y):
        diff=((x-y).norm()/y.norm()).item()
        assert diff<5e-5,diff
        return diff
    with torch.no_grad():
        ref=steps(r,a,graph)
        assert ref.isfinite().all() and ref.norm()>0
        assert steps(r*0,a,graph).count_nonzero()==0
        gains=[compare(steps(r*c,a,graph),c*ref) for c in (1e-5,1e5)]
        units=[compare(steps(r*c,a*c,graph),ref) for c in (1e-5,1e5)]
        perm=torch.randperm(n,device='cuda')
        order=compare(steps(r[:,:,perm],a[:,perm],make(perm.argsort()[edges])),ref[:,:,perm])
        isolated=r.clone();isolated[:,1]*=111
        compare(steps(isolated,a,graph)[:,0],ref[:,0])
        mem=Rollout(net,r[0])
        idx=torch.tensor([1,0],device='cuda')
        for i in range(3):
            out,states=mem.predict(r[i,idx],a[idx],graph,idx)
            compare(out,ref[i,idx])
            mem.accept(idx,states)
        mem.reset([1])
        for t in (mem.dx,mem.r,*mem.memory):
            assert t[1].count_nonzero()==0 and t[0].count_nonzero()>0
    # Compare against explicit dense matrix multiplication. Same training VJP normalizer.
    adj=torch.zeros((2*n,2*n),device='cuda')
    adj[edges[1],edges[0]]=1;adj[n:,n:]=adj[:n,:n]
    adj=adj/adj.sum(1,keepdim=True)
    class Dense:
        def neighbor_mean(self,x):return adj@x
    seed=torch.randn_like(ref)
    grads=[]
    for g in (graph,Dense()):
        z=steps(r,a,g)
        compare(z,ref)
        grads.append(torch.cat([v.flatten() for v in torch.autograd.grad(z,tuple(net.parameters()),seed)]))
    err=compare(*grads)
    print(model,'load',max(gains),'units',max(units),'perm',order,'vjp',err)
for p in sys.argv[1:]:verify(p)
