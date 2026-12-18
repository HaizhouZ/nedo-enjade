from vto_fixed import *
from training.enjade_matrix import apply_cloth_matrix_views,cloth_matrix_views
from training.enjade_dual_training import NativeDualTraining
out=Path('../decrement/vto')
class ProbeCG:
 def __init__(self,state):
  self.s=state; self.be=state.backend
  self.views=[cloth_matrix_views(o.assembly.data) for o in state.owners]
  self.n=len(self.be.trials[0]);self.index=state.idx
  self.flag=torch.ones(1,dtype=torch.int32,device='cuda')
  self.b=state.force().clone()
  self.x,self.r,self.p=[torch.zeros_like(self.b) for i in range(3)]
  self.rz=self.dot(self.b,self.b);self.cut=self.rz.clone()
  self.inv=self.b.new_empty((*self.b.shape,3));self.graph=None
 def dot(self,a,b):return (a*b).sum((1,2),keepdim=True)
 def mv(self,x):
  v=x.new_zeros((3,self.n,3)).index_copy_(1,self.index,x)
  return torch.stack([apply_cloth_matrix_views(q,z,self.flag) for q,z in zip(self.views,v.unbind())]).index_select(1,self.index)
 def pre(self,x):return (self.inv*x.unsqueeze(-2)).sum(-1)
 def inner(self):
  ap=self.mv(self.p);den=self.dot(self.p,ap)
  use=(self.rz>self.cut)&(den>0)
  a=torch.where(use,self.rz/den,0.)
  self.x.add_(a*self.p);self.r.sub_(a*ap)
  z=self.pre(self.r);new=self.dot(z,self.r)
  self.p.copy_(z+torch.where(use,new/self.rz,0.)*self.p)
  self.rz.copy_(torch.where(use,new,0.))
 def score(self):
  self.b.copy_(self.s.force())
  self.inv.copy_(torch.stack([v[-1][:,:3].view(-1,3,3) for v in self.views]).index_select(1,self.index))
  ref=torch.stack(self.be.baseline_rhs).index_select(1,self.index)
  norm=lambda x:x.flatten(1).norm(dim=1).clamp_min(1e-30)
  err=norm(self.b-ref)/norm(self.b)
  self.x.zero_();self.r.copy_(self.b);self.p.copy_(self.pre(self.r))
  self.rz.copy_(self.dot(self.p,self.r));self.cut.copy_(self.rz*1.e-13)
  if self.graph is None:
   for _ in range(3):self.inner()
   self.graph=torch.cuda.CUDAGraph()
   with torch.cuda.graph(self.graph,stream=torch.cuda.current_stream()):
    for _ in range(10):self.inner()
  for times in range(6):
   for _ in range(10):self.graph.replay()
   rel=norm(self.mv(self.x)-self.b)/norm(self.b)
   if rel.max().item()<1e-4:break
   if times==2:
    self.r.copy_(self.b-self.mv(self.x));self.p.copy_(self.pre(self.r));self.rz.copy_(self.dot(self.p,self.r))
  e=.5*(self.x.double()*self.b).sum((1,2))
  return torch.stack([self.b.square().mean((1,2)).sqrt(),e,rel,err],1).tolist()
def evaluate_native(self,owner,*,first,refresh=True):
 if refresh:owner.refresh_outer(first)
 owner.pcg.initialize()
 owner.assembly.data.diagnostic.zero_()
 owner.assembly.prepare_bulk()
 for fn in owner.contact.response_calls[first]:fn()
 self.force[owner]()
 owner.assembly()
NativeDualTraining.evaluate_native=evaluate_native
@torch.no_grad()
def run():
 d=next(Path('../..').glob('publish.*/dataset')).resolve()
 roots=[d/x for x in (d/'recorded_roots.txt').read_text().splitlines()]
 sampler=RecordedRolloutSampler(roots,split='val',seed=318,online_physics=True,quadratic=True)
 assert sorted(sampler.catalog)[0]=='human_vto'
 net=LearnedOptimizer().cuda().eval()
 sampler.area=Area()
 with sampler.area:
  batch=sampler.sample_batch('human_vto',batch_size=3,max_attempts=32,order_seed=318)
  state=WorldBatch(batch,net,3)
  def serial(fn):
   for o in state.owners:fn(o)
  state.stage=serial
 ref=[r for r in json.load(open('eval400000/panel.json')) if r['model']=='frozen' and r['src']=='human_vto']
 assert [(str(s.recorded_path),int(s.check['frame'])) for s in batch]==[(r['path'],r['frame']) for r in ref]
 meta=dict(seed=318,frames=[dict(path=str(s.recorded_path),frame=int(s.check['frame']),physics=dataclasses.asdict(s.physics)) for s in batch],sha256={k:hashlib.sha256(p.read_bytes()).hexdigest() for k,p in paths.items()})
 assert json.loads(json.dumps(meta,default=str))==json.load(open('../vto_fixed/manifest.json'))
 cg=ProbeCG(state)
 for rep in range(5):
  for key in np.roll(['fb500','chain500','fb400','tail400','cubic','cubic_dual','official08','official05'],rep*3):
   dest=out/f'{rep}-{key}.json'
   if dest.exists():continue
   net.load_state_dict(torch.load(paths[key],map_location='cpu',weights_only=True)['network'])
   for s in batch:s.probe.prepare(s.check['frame'])
   state.prepare([0,1,2],[0,1,2])
   vals={0:cg.score()}
   np.testing.assert_allclose(np.array(vals[0])[:,0],[r['curve'][0] for r in ref],rtol=1e-4,atol=1e-6)
   if not rep:print('initial',key,vals[0],flush=True)
   for j in range(1,201):
    pause_if_requested(torch.cuda.synchronize)
    ok,_,post,pre=state.run([0,1,2],train=False)
    assert all(ok),(key,j,ok)
    if j%10==0 or j>100:vals[j]=cg.score()
   state.verify_trial(key)
   arr=np.array(list(vals.values()))
   print(rep,key,'worst',arr[:,:,2:].max((0,1)),'late',np.median(arr[-50:,:,:2],0).tolist(),flush=True)
   dest.write_text(json.dumps(vals,allow_nan=False))
if __name__=='__main__':
 stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
 with torch.cuda.stream(stream),gpu.stream(gpu.Stream(handle=stream.cuda_stream)):run()
