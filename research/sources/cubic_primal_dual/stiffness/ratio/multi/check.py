import sys
from pathlib import Path
if sys.argv[1]=='fb':
 here=Path.cwd()
 sys.path[:]=[s for s in sys.path if Path(s).resolve()!=here]
 sys.path.insert(0,str(here.parent/'official_fb'))
from evaluate import *
import dataclasses,os,gc
from fb import RecordedRolloutSampler,Area,History
base=Path(__file__).resolve().parent
steps=int(os.getenv('STEPS','15'))
class Policy:
 def __init__(self,net):
  self.initial_scale=net.initial_scale
 def __call__(self,**kw):
  return self.d,self.h
def norm(x):return x.double().norm().clamp_min(1e-30)
def dot(a,b):return (a.double()*b).sum()
class Identity:
 def neighbor_mean(self,x):return x

def test(s,net,id):
 st=WorldBatch([s],net,1)
 n=st.n
 o=s.owner
 view=torch.from_dlpack
 h=o.contact.history
 status=view(o.integration.status)
 tr=view(o.integration.trial).view(-1,3)
 be=st.backend
 evaluate=be.evaluate_native
 def refresh(o,*,first,refresh=True):
  if refresh:o.refresh_outer(first)
  evaluate(o,first=first,refresh=False)
 be.evaluate_native=refresh
 def jac(r):
  o.pcg.initialize()
  o.assembly()
  M=view(o.assembly.data.inverse).view(-1,3,view(o.assembly.data.inverse).shape[-1])[st.idx]
  D=M[:,:,3:6]
  B=M[:,:,:3]
  err=(B.double()@D.double()-torch.eye(3,device='cuda')).abs().max()
  rel=norm(be.baseline_rhs[0][st.idx]-r)/norm(r)
  return r/D.diagonal(dim1=1,dim2=2),(B@r.unsqueeze(-1)).squeeze(-1),err,rel
 def actual():
  # Replace presolve mesh-contact forces by recovered multipliers on the trial.
  rows=view(h.rows)[0,:int(status[0,1])].long()
  rows=rows[rows>=0]
  pkt=view(o.assembly.contact_inputs)[0,rows]
  ids=pkt[:,:4].contiguous().view(torch.int32).long()
  w=pkt[:,4:8].double()
  ok=(ids>=0)&(w!=0)
  dl=view(h.state)[0,rows,:3].double()-pkt[:,8:11].double()
  a=st.rhs[0].double()
  a.index_add_(0,ids[ok],(dl[:,None,:]*w[:,:,None])[ok])
  return a[st.idx]
 def predict(r,h,g):
  return net(gradient=-r[None],history=h,pinned=st.mask,graph=g)
 pol=Policy(net)
 st.net=pol
 dump=os.getenv('SAVE_TRIAL')=='1'
 rules=os.getenv('RULES')=='1'
 buffers={}
 if rules: samples=[]
 rows=[]
 for alg in os.getenv('ALGS','nedo nohist self diag block diag4 block4 diag6 block6 match matchd').split():
  s.probe.prepare(s.check['frame'])
  st.prepare([0],[0])
  if os.getenv('FIT_PATHS'):
   from paired.replay import rollout
   initial=tr[st.idx].clone()
   if alg=='base': reference=[]
   else: assert torch.equal(initial,x0)
   x0=initial
  if dump:
   buffers[alg+'_x']=[tr[st.idx].clone()]
   buffers[alg+'_force']=[]
   buffers[alg+'_d']=[]
   if alg=='nedo':
    buffers['b']=[]
    buffers['r']=[]
  for step in range(1,steps+1):
   r=st.force()[0]
   hist=st.hist
   cold=History(torch.zeros_like(hist.last_gradient),torch.zeros_like(hist.last_update),hist.log_scale)
   d,hn=predict(r,cold if alg=='nohist' else hist,Identity() if alg=="self" else st.graph)
   d=d[0]
   vals=dict(pre=1000*norm(r)/n**.5)
   if alg not in ('self','nohist','base'):
    j,b,err,rel=jac(r)
    vals.update(inv_err=err,rhs_err=rel)
   if '/' in alg:
    d=rollout(alg,st,r,b,j,step)
   if rules:
    samples.append(torch.stack([r,d,j,b]))
   if alg=='nedo' and not rules:
    d0=predict(r,cold,st.graph)[0][0]
    ds=predict(r,hist,Identity())[0][0]
    prev=hist.last_update[0]
    vals.update(hist_change=norm(d0-d)/norm(d),hist_cos=dot(d0,d)/norm(d0)/norm(d),
      self_change=norm(ds-d)/norm(d),self_cos=dot(ds,d)/norm(ds)/norm(d),
      wrong=(d.double().square()*(r*d<=0)).sum()/norm(d)**2)
    for name,y in [('raw',r),('jac',j),('block',b)]:
     vals[name]=dot(y,d)/norm(y)/norm(d)
     vals[name+'_alpha']=dot(y,d)/norm(y)**2
    # Best rescaling per vertex (nonnegative), or global independent XYZ.
    for key,y in [('b',b),('j',j),('r',r)]:
     u=(y.double()*d)
     vals[key+'local']=(u.sum(1).clamp_min(0).square()/y.double().square().sum(1).clamp_min(1e-80)).sum()/norm(d)**2
     vals[key+'axes']=(u.sum(0).square()/y.double().square().sum(0).clamp_min(1e-80)).sum()/norm(d)**2
    # Keep per-step Gram matrix so additional oracle fits need no simulation.
    arr=[d,j,b,prev,st.graph.neighbor_mean(b),st.graph.neighbor_mean(prev),r,-hist.last_gradient[0],st.graph.neighbor_mean(j),st.graph.neighbor_mean(r),st.graph.neighbor_mean(-hist.last_gradient[0])]
    X=torch.stack(arr).double().flatten(1)
    gram=(X@X.T).cpu().tolist()
   if alg=='local':
    a=(d.double()*b).sum(1,keepdim=True).clamp_min(0)/b.double().square().sum(1,keepdim=True).clamp_min(1e-80)
    d=(a*b).float()
   if alg=='positive':
    d=torch.where(d*r>0,d,0.)
   if alg.startswith('B'):
    a,m=[float(x)/100 for x in alg[1:].split('_')]
    d=a*b+m*hist.last_update[0]
   if alg.startswith(('diag','block')):d=(j if alg.startswith('diag') else b)*{'4':.4,'6':.6}.get(alg[-1],.22)
   if alg in ('match','matchd'):
    y=j if alg=='matchd' else b
    d=y*(norm(d)/norm(y))
   pol.d=d[None]
   pol.h=History(hn.last_gradient,pol.d,hn.log_scale)
   before=tr[st.idx]
   st.step(False)
   ok=bool(st.result[0])
   row=dict(id=id,alg=alg,step=step,n=n,ok=ok,**{k:float(v) for k,v in vals.items()})
   if alg=='nedo' and not rules:row['gram']=gram
   if not ok:row.update(status=int(status[0,2]),diagnostic=st.diag[0].tolist())
   rows.append(row)
   if not ok:break
   if os.getenv('FIT_PATHS'):
    displacement=tr[st.idx]-initial
    if alg=='base':reference.append(displacement)
    row.update(xgap=float(norm(displacement-reference[step-1])),xnet=float(norm(reference[step-1])))
   post=actual()
   if dump:
    buffers[alg+'_x'].append(tr[st.idx].clone())
    buffers[alg+'_d'].append(d.clone())
    buffers[alg+'_force'].append(post.float())
    if alg=='nedo':
     buffers['b'].append(b.clone())
     buffers['r'].append(r.clone())
   row.update(post=float(1000*norm(post)/n**.5),rhs_post=float(1000*norm(st.force())/n**.5),dx=float(norm(d)),trial_err=float(norm(tr[st.idx]-before-d)/norm(d)))
  print(id,alg,step,{k:round(rows[-1].get(k,-1),7) for k in ('pre','post','jac','block','inv_err','rhs_err')},flush=True)
 if rules:
  from paired.features import feature
  G,names=feature(torch.stack(samples),st.graph)
  assert torch.isfinite(G).all()
  file=base/os.environ['FOLDER']/f'{id:02}.npy'
  np.save(file,G.cpu().numpy())
 if dump:
  file=base/os.environ['FOLDER']/f'{id:02}.npz'
  np.savez(file,**{k:torch.stack(v).cpu().numpy() for k,v in buffers.items()})
 return rows

@torch.no_grad()
def run():
 d=next(Path('../..').glob('publish.*/dataset')).resolve()
 roots=[d/x for x in (d/'recorded_roots.txt').read_text().splitlines()]
 seed=int(os.getenv('SEED','318'))
 sampler=RecordedRolloutSampler(roots,split='val',seed=seed,online_physics=True,quadratic=True)
 ref=[x for x in json.load(open('../fb_newdual/eval380/panel.json')) if x['model']=='baseline']
 print(sorted(sampler.catalog))
 net=LearnedOptimizer().cuda().eval()
 ckpt=Path(os.environ.get('MODEL_PATH','../official_fb/train/weights_500000.pt'))
 weights=torch.load(ckpt,map_location='cpu',weights_only=True)
 assert weights['config']['network']==dict(width=96,depth=1,initial_scale=.0001),weights['config']['network']
 net.load_state_dict(weights['network'],strict=True)
 print('checkpoint',ckpt)
 out=base/os.getenv('FOLDER',str(seed))
 out.mkdir(exist_ok=True)
 for i,src in enumerate(sorted(sampler.catalog)):
  sampler.area=Area()
  with sampler.area:
   batch=sampler.sample_batch(src,batch_size=3,max_attempts=32,order_seed=seed+i)
  for j,s in enumerate(batch):
   id=3*i+j
   f=out/f'{id:02}.json'
   frame=int(s.check['frame'])
   print(src,frame,s.recorded_path.name,flush=True)
   if seed==318:assert (src,frame,str(s.recorded_path))==(ref[id]['src'],ref[id]['frame'],ref[id]['path']),ref[id]['frame']
   if not f.exists():
    rows=test(s,net,id)
    f.write_text(json.dumps(dict(src=src,frame=frame,path=str(s.recorded_path),physics=dataclasses.asdict(s.physics),rows=rows),default=str))
   if id>=int(os.getenv('LAST','26')):return
  torch.cuda.synchronize()
  del s,batch
  gc.collect()
if __name__=='__main__':
 stream=torch.cuda.Stream()
 with torch.cuda.stream(stream),gpu.stream(gpu.Stream(handle=stream.cuda_stream)):run()
