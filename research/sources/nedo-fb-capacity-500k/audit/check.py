"""Check frozen 500k optimizer outputs against independent eager reference, including history."""
import torch,sys,csv
from pathlib import Path
from nedo.nn.network import LearnedOptimizer, MeshGraph
from nedo.state import History
from triton_graph import SymmetricTritonGraph
from training.triton_layer_norm import fuse_layer_norms
from copy import deepcopy
root=Path(__file__).resolve().parent
def model(name):
 d=root.parent/name if name!='w96d1' else root.parents[1]/'nedo-fb-physical-time-500k'
 ck=torch.load(d/'run/weights_500000.pt',map_location='cpu',weights_only=True)
 m=LearnedOptimizer(**ck['config']['network'])
 m.load_state_dict(ck['network'])
 return m.cuda()
def rel(x,y):
 return float((x-y).double().norm()/y.double().norm().clamp_min(1.e-24))
def flat(m):
 return torch.cat([p.grad.flatten() for p in m.parameters()])
def test(name):
 z=torch.load(root/name/'sample.pt',map_location='cuda',weights_only=True)
 nn=model(name).eval()
 k=z['keys'];vs=z['vecs'];n=vs.shape[2]
 assert (torch.diff(k[:,0])==1).all()
 p=z['mask'];assert not p.any()
 faces=torch.tensor(__import__('numpy').load(root/name/'geom.npz')['f'].astype('int64'),device='cuda')
 edges=torch.cat([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]])
 edges=torch.unique(torch.cat([edges,edges.flip(1)]),dim=0)
 official=MeshGraph.build(edges.T,n)
 assert torch.equal(official.neighbors,z['neighbors']) and torch.equal(official.row_ptr,z['row_ptr'])
 tri=SymmetricTritonGraph(z['neighbors'],z['row_ptr'])
 assert k[:,1].eq(1).any()
 end=int(torch.where(k[:,1]==1)[0][-1])+1
 assert torch.equal(vs[:end-1,0],vs[1:end,1]) and torch.equal(vs[:end-1,3],vs[1:end,2]) and torch.equal(k[:end-1,14:17],k[1:end,11:14])
 with torch.no_grad():
  items=[]
  for i in range(end):
   g,og,u,dx,actual=vs[i]
   h=History(og[None],u[None],k[i,11:14].view(1,1,3))
   def run(graph):return nn(gradient=g[None],history=h,pinned=p,graph=graph)
   td,th=run(tri);rd,rh=run(official)
   items.append(dict(frame=int(k[i,0])//15+1,j=int(k[i,0])%15+1,valid=int(k[i,2]),status=int(k[i,3]),rms_N=float(k[i,5]),lag_m=float(k[i,7]),dx_mm=float(k[i,8])*1e3,actual_mm=float(k[i,9])*1e3,trial_diff=float(k[i,6]),growth=float((k[i,14:17]-k[i,11:14]).exp().max()),fast_dx_rel=rel(td[0],dx),fast_scale_max=float((th.log_scale.flatten()-k[i,14:17]).abs().max()),ref_dx_rel=rel(rd[0],dx),ref_scale_max=float((rh.log_scale.flatten()-k[i,14:17]).abs().max())))
  with (root/name/'inference.csv').open('w') as f:
   w=csv.DictWriter(f,fieldnames=items[0].keys());w.writeheader();w.writerows(items)
  print(name,'inference',end,'max',{key:max(r[key] for r in items) for key in ('fast_dx_rel','fast_scale_max','ref_dx_rel','ref_scale_max','trial_diff','growth')},flush=True)
  print(name,'last',items[-1],flush=True)
 # Same graph, eight independent saved input histories and different fixed cotangents.
 nn.train()
 opt=deepcopy(nn);fuse_layer_norms(opt)
 big=MeshGraph.build(torch.cat([edges+i*n for i in range(8)]).T,8*n)
 fast=SymmetricTritonGraph(big.neighbors,big.row_ptr)
 out=[]
 for offset in (0,end//2-4,end-8):
  a=vs[offset:offset+8]
  h=History(a[:,1].contiguous(),a[:,2].contiguous(),k[offset:offset+8,11:14].contiguous().view(8,1,3))
  g=a[:,0].contiguous()
  cot=torch.randn_like(g)
  def back(net,graph):
   net.zero_grad(set_to_none=True)
   d,r=net(gradient=g,history=h,pinned=p,graph=graph)
   torch.autograd.backward(d,cot)
   return d.detach(),r.log_scale.detach(),flat(net)
  ref=back(nn,big)
  tst=back(opt,fast)
  row=dict(offset=offset,dx_rel=rel(tst[0],ref[0]),scale_abs=float((tst[1]-ref[1]).abs().max()),grad_rel=rel(tst[2],ref[2]),grad_cos=float(torch.nn.functional.cosine_similarity(tst[2].double(),ref[2].double(),dim=0)))
  print(name,'batch',row,flush=True);out.append(row)
 with (root/name/'backward.csv').open('w') as f:
  w=csv.DictWriter(f,fieldnames=out[0].keys());w.writeheader();w.writerows(out)
if __name__=='__main__':
 torch.manual_seed(317)
 for arm in sys.argv[1:]:test(arm)
