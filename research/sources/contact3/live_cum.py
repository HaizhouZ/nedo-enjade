from evaluate import *
from enjade.common.fields import Field
from training.enjade_matrix import cloth_matrix_views
from fb import solve_pair,exact_step,History
import csv
sys.path.insert(0,'../spatial_direct')
from solve import solve
import scipy.sparse as sp
def direct(views,n,b):
 rows,meta,coeff,inv=views
 bounds=rows.flatten()[:4*n].reshape(n,4)[:,:2].long()
 count=bounds[:,1]-bounds[:,0]
 row=torch.repeat_interleave(torch.arange(n,device=b.device),count)
 at=torch.arange(len(row),device=b.device)+(bounds[:,0]-count.cumsum(0)+count)[row]
 col,ref=meta[at,:2].long().T
 a=torch.arange(3,device=b.device)
 offs=torch.where((ref[:,None,None]&1)!=0,a[None,:].T+3*a,a*1+3*a[:,None])
 sym=torch.tensor([[0,1,2],[1,3,4],[2,4,5]],device=b.device)
 offs=torch.where((ref[:,None,None]&2)!=0,sym,offs)
 blocks=coeff.flatten()[(ref[:,None,None]>>2)+offs]
 use=(col>=0)&(col<n)
 row=row[use].cpu().numpy();col=col[use].cpu().numpy()
 diag=inv[:3*n,3:6].reshape(n,3,3).double().cpu().numpy()
 H=sp.bsr_matrix((blocks[use].double().cpu().numpy(),col,np.r_[0,np.bincount(row,minlength=n).cumsum()]),shape=(n*3,n*3)).tocsr()
 H+=sp.bsr_matrix((diag,np.arange(n),np.arange(n+1)),shape=H.shape).tocsr()
 r=b.double().cpu().numpy().ravel()
 x=solve((H+H.T)*.5,r.copy())
 err=np.linalg.norm(H@x-r)/np.linalg.norm(r)
 assert err<1e-6,err
 return torch.tensor(x.reshape(n,3),device=b.device,dtype=b.dtype)
@torch.no_grad()
def main():
 a=np.load('../fb_sphere/frame.npz');clip.state=a['q'],a['v'],a['y']
 probe=Probe(clip,300,p.margin,gap=p.gap,fb_width=p.fb_width,material=ShellMaterial(thickness=th,young=E,density=400.,bending_modulus=D),stiffness=p.stiffness,friction=p.friction,check_assembly=False,hybrid_dat='auto',cold_reseed=True,quadratic=True)
 o=probe.owner
 s=AcceptedSample('sphere',p,probe(720,check_contacts=False),probe)
 net=LearnedOptimizer().cuda().eval()
 net.load_state_dict(torch.load('train500/weights_250000.pt',map_location='cpu',weights_only=True)['network'])
 state=WorldBatch([s],net,1);be=state.backend;n=state.n
 views=cloth_matrix_views(o.assembly.data)
 trial=be.trials[0];pos=torch.from_dlpack(o.integration.positions).view(-1,3)
 status=torch.from_dlpack(o.integration.status)
 idx=o.integration.integers[0,Field.particle_mass].item()
 mass=torch.from_dlpack(o.integration.scalars)[0,idx:idx+n].double()
 def tangent():
  rows=torch.from_dlpack(o.contact.history.rows)[0,:status[0,1].item()].long()
  rows=rows[rows>=0]
  pkt=torch.from_dlpack(o.assembly.contact_inputs)[0,rows]
  ids=pkt[:,:4].contiguous().view(torch.int32).long();wt=pkt[:,4:8]
  hi=torch.where(wt!=0,ids,-1).amax(1)
  sel=(hi>=n)&(hi<n+2562)
  N=torch.nn.functional.normalize(torch.from_dlpack(o.contact.history.state)[0,rows[sel],4:7],dim=1)
  F=pkt[sel,8:11];T=F-(F*N).sum(1,keepdim=True)*N
  ix=ids[sel];valid=(ix>=0)&(ix<n)
  return torch.zeros_like(trial[:n]).index_add_(0,ix[valid],(wt[sel,:,None]*T[:,None])[valid])
 init=None
 with open('live720.csv','w',buffering=1) as h:
  wr=csv.writer(h);wr.writerow(['method','remove','i','angle','pre','post','tangent'])
  for method in ['direct','NeDO','BJhalf','BJ']:
   for off in [0,1]:
    probe.prepare(720);o.assemble_outer(1)
    start=trial[:n].double().clone()
    hist=net.initial_history(start.float()[None])
    rot=torch.stack([-start[:,1],start[:,0],torch.zeros_like(start[:,0])],1)
    den=(mass[:,None]*rot.square()).sum()
    for it in range(1,31):
     assert torch.equal(pos,trial)
     if status[0,2].item() or state.diag[0].any().item():print('failed',method,off,it);break
     b=be.baseline_rhs[0][:n];f=tangent()
     if it==1:
      if init is None:init=(start,b.clone(),f.clone())
      for u,v in zip([start,b,f],init):torch.testing.assert_close(u,v,atol=1.e-6,rtol=.0001)
      assert abs(b.square().mean().sqrt().item()-.0093090776354)<1.e-6
     r=b-f if off else b
     pre=b.square().mean().sqrt().item()
     if method=='direct':dx=direct(views,n,r)
     elif method=='NeDO':
      be.force[o]()
      block=be.energy_diagonals[0][:n][None].contiguous()
      grad,last=solve_pair(block,-r[None],hist.last_gradient)
      dx,hn=exact_step(net,grad,History(last,hist.last_update,hist.log_scale),state.mask,state.graph)
      hist=History(-r[None],hn.last_update,hn.log_scale);dx=dx[0]
     else:
      mat=views[3][:3*n,3:6].reshape(n,3,3).double()
      dx=torch.linalg.solve(mat,r.double().unsqueeze(-1)).squeeze(-1).float()*(.5 if method=='BJhalf' else 1.)
     delta=torch.zeros_like(trial);delta[:n]=dx
     be.load_proposal(delta[None],torch.ones(1,dtype=torch.bool,device='cuda'))
     o._reset_predictor(False);o.finish_outer();o.prepare_outer(0)
     if status[0,2].item() or state.diag[0].any().item() or not torch.isfinite(trial).all().item():print('failed',method,off,it);break
     assert torch.equal(pos,trial)
     angle=((mass[:,None]*rot*(trial[:n].double()-start)).sum()/den).item()
     post=b.square().mean().sqrt().item()
     wr.writerow([method,off,it,angle,pre,post,f.norm().item()])
     if it in (1,5,15,30):print(method,off,it,angle,post,flush=True)
if __name__=='__main__':
 with gpu.stream(gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)):main()
