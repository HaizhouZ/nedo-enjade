from newton_vto import *
sys.path.insert(0,str(Path('../mamba_fixed').resolve()))
from policy import Policy,base
from nedo.state import History
torch.set_float32_matmul_precision('high')
out=base/'vto'
class Scored(WorldBatch):
 def step(self,train):
  be=self.backend
  before=torch.stack(be.trials).index_select(1,self.idx)
  b=self.force();old=self.hist
  diag=torch.stack(be.baseline_curvature if self.exact else be.energy_diagonals).index_select(1,self.idx)
  dx=self.policy.proposal(-b,old,self.mask,self.graph,diag,self.cg.mv if self.exact else None)
  ok=self.valid(b)&torch.isfinite(dx).flatten(1).all(1)
  full=torch.zeros_like(torch.stack(be.trials)).index_copy_(1,self.idx,torch.where(ok[:,None,None],dx,0.))
  be.load_proposal(full,ok);be.advance(self.stage)
  post=self.force();ok=ok&self.valid(post)
  old.last_gradient.copy_(-b);old.last_update.copy_(torch.stack(be.trials).index_select(1,self.idx)-before)
  self.result=torch.cat([ok.float(),ok.all().float().view(1),post.square().mean((1,2)).sqrt(),b.square().mean((1,2)).sqrt()])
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
  fb.NativeDualTraining=lambda owners,quadratic: NativeDualTraining(owners,quadratic=False,energy_diagonal=True)
  state=Scored(batch,net,3)
  def serial(fn):
   for o in state.owners:fn(o)
  state.stage=serial
 ref=[r for r in json.load(open('eval400000/panel.json')) if r['model']=='frozen' and r['src']=='human_vto']
 assert [(str(s.recorded_path),int(s.check['frame'])) for s in batch]==[(r['path'],r['frame']) for r in ref]
 meta=dict(seed=318,frames=[dict(path=str(s.recorded_path),frame=int(s.check['frame']),physics=dataclasses.asdict(s.physics)) for s in batch],sha256={k:hashlib.sha256(p.read_bytes()).hexdigest() for k,p in paths.items()})
 assert json.loads(json.dumps(meta,default=str))==json.load(open('../vto_fixed/manifest.json'))
 cg=ProbeCG(state)
 state.cg=cg
 for key in ['m3','mlp500']:
  state.policy=Policy(key,3,state.n)
  for method in ['smcg','head']:
   state.exact=method=='smcg';state.capture=None;state.warm=0
   for rep in range(5):
    dest=out/f'{key}-{method}-{rep}.json'
    if dest.exists():continue
    for s in batch:s.probe.prepare(s.check['frame'])
    state.prepare([0,1,2],[0,1,2]);state.policy.reset()
    vals={0:cg.score()}
    np.testing.assert_allclose(np.array(vals[0])[:,0],[r['curve'][0] for r in ref],rtol=1e-4,atol=1e-6)
    for j in range(1,201):
     pause_if_requested(torch.cuda.synchronize)
     ok,_,post,pre=state.run([0,1,2],train=False)
     assert all(ok),(key,j,ok)
     if j%10==0 or j>100:vals[j]=cg.score()
    state.verify_trial(key)
    arr=np.array(list(vals.values()))
    print(rep,key,method,arr[:,:,2:].max((0,1)),np.median(arr[-50:,:,:2],0).tolist(),flush=True)
    dest.write_text(json.dumps(vals,allow_nan=False))
if __name__=='__main__':
 stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
 with torch.cuda.stream(stream),gpu.stream(gpu.Stream(handle=stream.cuda_stream)):run()
