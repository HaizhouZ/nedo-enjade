from evaluate import *
from fb import Area,RecordedRolloutSampler
import hashlib,dataclasses
out=Path('../vto_fixed')
paths={'official05':Path(os.environ['O'])/'checkpoints/2026-12-05.pt','official08':Path(os.environ['O'])/'checkpoints/2026-12-08.pt','cubic':Path('../official_repro/run/weights_500000.pt'),'cubic_dual':Path('../cubic_dual/run/weights_500000.pt'),'fb500':Path('../official_fb/train/weights_500000.pt'),'chain500':Path('../fb_chain/train500/weights_500000.pt'),'fb400':Path('../official_fb/train/weights_400000.pt'),'tail400':Path('train/weights_400000.pt')}
@torch.no_grad()
def run():
 d=next(Path('../..').glob('publish.*/dataset')).resolve()
 roots=[d/x for x in (d/'recorded_roots.txt').read_text().splitlines()]
 sampler=RecordedRolloutSampler(roots,split='val',seed=318,online_physics=True)
 assert sorted(sampler.catalog)[0]=='human_vto'
 net=LearnedOptimizer().cuda().eval()
 sampler.area=Area()
 with sampler.area:
  batch=sampler.sample_batch('human_vto',batch_size=3,max_attempts=32,order_seed=318)
  state=WorldBatch(batch,net,3)
 ref=[r for r in json.load(open('eval400000/panel.json')) if r['model']=='frozen' and r['src']=='human_vto']
 assert [(str(s.recorded_path),int(s.check['frame'])) for s in batch]==[(r['path'],r['frame']) for r in ref]
 meta=dict(seed=318,frames=[dict(path=str(s.recorded_path),frame=int(s.check['frame']),physics=dataclasses.asdict(s.physics)) for s in batch],sha256={k:hashlib.sha256(p.read_bytes()).hexdigest() for k,p in paths.items()})
 mp=out/'manifest.json'; data=json.dumps(meta,default=str,indent=2)
 if mp.exists():assert mp.read_text()==data
 else:mp.write_text(data)
 for rep in range(5):
  for key in np.roll(list(paths),rep*3):
   dest=out/f'{rep}-{key}.json'
   if dest.exists():continue
   net.load_state_dict(torch.load(paths[key],map_location='cpu',weights_only=True)['network'])
   for s in batch:s.probe.prepare(s.check['frame'])
   state.prepare([0,1,2],[0,1,2])
   active=[True]*3;rs=[]
   for j in range(200):
    pause_if_requested(torch.cuda.synchronize)
    ok,_,post,pre=state.run([0,1,2],train=False)
    if not j:
     np.testing.assert_allclose(pre,[r['curve'][0] for r in ref],rtol=1e-4,atol=1e-6);rs.append(pre)
    active=[x and bool(y) and bool(np.isfinite(v)) for x,y,v in zip(active,ok,post)]
    rs.append([v if flag else None for flag,v in zip(active,post)])
   checks=torch.stack(state.bound).tolist()
   assert all(err==0 and (not valid or n==201) for (n,err,_),valid in zip(checks,active)),checks
   for x in state.bound:x.zero_()
   print(rep,key,active,np.median(np.array(rs,float)[151:],0),flush=True)
   dest.write_text(json.dumps(dict(trial_checks=checks,curves=list(zip(*rs))),allow_nan=False))
if __name__=='__main__':
 with gpu.stream(gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)):run()
