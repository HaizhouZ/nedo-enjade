from fb import exact_step, SymmetricTritonGraph, History
from per_sample import *
from nedo.nn.network import LearnedOptimizer, MeshGraph
import sys
device = sys.argv[1]
dtype = torch.float64 if device == 'cpu' else torch.float32
torch.manual_seed(317)
net=LearnedOptimizer().to(device=device,dtype=dtype)
net.load_state_dict(torch.load('../merit_trial/train500/weights_040000.pt',map_location='cpu',weights_only=True)['network'])
B,N=8,257
class RefGraph:
    def neighbor_mean(self,x):
        x=x.view(-1,N,x.shape[-1])
        return ((x.roll(1,1)+x.roll(-1,1))*.5).flatten(0,1)
def graph(b):
    if device=='cpu':return RefGraph()
    i=torch.arange(b*N,device=device).reshape(b,N)
    e=torch.stack([i.flatten(),i.roll(1,1).flatten()])
    return SymmetricTritonGraph.build(torch.cat([e,e.flip(0)],1),b*N)
def rand():return torch.randn(B,N,3,device=device,dtype=dtype)
g=rand()
h=History(rand(),rand()*1e-4,torch.full((B,1,3),-9.,device=device,dtype=dtype))
pin=torch.zeros(N,device=device,dtype=torch.bool)
valid=torch.arange(B,device=device)!=3
seed=rand()
seed[4]=0
seed[5]*=1e24
seed[7]*=1e-20
dx,_,leaves=sample_step(net,g,h,pin,graph(B))
rows=parameter_rows(dx,leaves,seed)
target=[]
for i in range(B):
    hi=History(h.last_gradient[i:i+1],h.last_update[i:i+1],h.log_scale[i:i+1])
    d,_=exact_step(net,g[i:i+1],hi,pin,graph(1))
    torch.testing.assert_close(dx[i],d[0],atol=2e-9,rtol=2e-5)
    target.append(torch.cat([p.flatten() for p in torch.autograd.grad(d,tuple(net.parameters()),seed[i:i+1])]))
ref=torch.stack(target).double()
norm=ref.norm(dim=1)
diff=(rows.double()-ref).norm(dim=1)/norm.clamp_min(1e-100)
mean,raw,unit=reduce_rows(rows,valid)
expect=torch.where(valid[:,None],ref/norm.clamp_min(1e-100)[:,None],0.).mean(0)*B/valid.sum()
error=(mean.double()-expect).norm()/expect.norm()
print(device,'max raw VJP relative error',float(diff.max()),'mean error',float(error),'unit norms',unit.norm(dim=1).tolist())
tol=2e-5 if device=='cuda' else 1e-11
assert diff.max()<tol and error<tol
assert not reduce_rows(rows,valid & False)[0].any()
for p in net.parameters():p.grad=torch.zeros_like(p)
dx,_,leaves=sample_step(net,g,h,pin,graph(B))
stats=backward_unit(dx,leaves,seed,valid,list(net.parameters()))
flat=torch.cat([p.grad.flatten() for p in net.parameters()])/B
torch.testing.assert_close(flat,mean,rtol=tol,atol=tol*1e-3)
print('optimizer input verified',stats.tolist())
